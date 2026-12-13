"""Comprehensive test suite for the zero-dependency torq-robotics Python SDK."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from torq_robotics import (
    CloudSink,
    HybridSink,
    LocalCas,
    LocalSink,
    SystemTelemetrySampler,
    capture_code_ref,
    digest_descriptor,
    digest_path,
    is_valid_digest,
    new_id,
    sample_system_metrics,
    scrub_remote_url,
    sha256_file,
    start_run,
    sync_local_runs,
)
from torq_robotics.digest import canonical_json
from torq_robotics.integrations import (
    MCAP_MAGIC,
    TorqTrainerCallback,
    classify_schema,
    inspect_lerobot_dataset,
    inspect_mcap,
)

ID_REGEX = re.compile(r"^(wsp|prj|art|run|stu|dsh|key)_[0-9A-HJKMNP-TV-Z]{26}$")


class _MockTorqServer:
    """In-process stdlib HTTP/1.1 mock implementing the Torq /v1 ingestion API."""

    def __init__(
        self,
        handler: Callable[[str, str, Any], tuple[int, Any]] | None = None,
        *,
        fail_metrics_count: int = 0,
        delay_s: float = 0.0,
    ) -> None:
        """``handler(method, path, body) -> (status, body)``, when given, answers every request."""
        self.handler = handler
        self.lock = threading.Lock()
        self.fail_metrics_remaining = fail_metrics_count
        self.delay_s = delay_s
        self.projects: list[dict[str, Any]] = []
        self.runs: dict[str, dict[str, Any]] = {}
        self.metrics: dict[str, list[dict[str, Any]]] = {}
        self.events: dict[str, list[dict[str, Any]]] = {}
        self.artifacts: dict[str, dict[str, Any]] = {}
        self.outputs: dict[str, list[dict[str, Any]]] = {}
        self.auth_headers: list[str | None] = []
        self.metrics_requests = 0

        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _read_json(self) -> Any:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                return json.loads(raw.decode("utf-8")) if raw else None

            def _send(self, code: int, body: Any = None) -> None:
                data = b"" if body is None else json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                if body is not None:
                    self.send_header("Content-Type", "application/json")
                self.end_headers()
                if data:
                    self.wfile.write(data)

            def _custom(self, method: str) -> bool:
                if parent.handler is None:
                    return False
                body = self._read_json() if method != "GET" else None
                with parent.lock:
                    code, payload = parent.handler(method, self.path.split("?", 1)[0], body)
                self._send(code, payload)
                return True

            def do_GET(self) -> None:
                if self._custom("GET"):
                    return
                with parent.lock:
                    parent.auth_headers.append(self.headers.get("Authorization"))
                    if self.path == "/v1/projects":
                        self._send(200, {"items": list(parent.projects)})
                        return
                self._send(404, {"error": "not_found"})

            def do_PUT(self) -> None:
                if self._custom("PUT"):
                    return
                body = self._read_json()
                m = re.match(r"^/v1/runs/([^/]+)/summary$", self.path)
                if m:
                    rid = m.group(1)
                    with parent.lock:
                        parent.runs[rid]["summary"] = {
                            **parent.runs[rid].get("summary", {}),
                            **body.get("summary", {}),
                        }
                        self._send(200, parent.runs[rid])
                    return
                self._send(404, {"error": "not_found"})

            def do_POST(self) -> None:
                if self._custom("POST"):
                    return
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                body = self._read_json()
                with parent.lock:
                    parent.auth_headers.append(self.headers.get("Authorization"))
                    if self.path == "/v1/projects":
                        prj = {"id": new_id("prj"), "name": body["name"]}
                        parent.projects.append(prj)
                        self._send(201, prj)
                        return
                    if self.path == "/v1/runs":
                        rid = new_id("run")
                        rec = {"id": rid, **body, "status": "running", "summary": {}}
                        parent.runs[rid] = rec
                        parent.metrics[rid] = []
                        parent.events[rid] = []
                        parent.outputs[rid] = []
                        self._send(201, rec)
                        return
                    if m := re.match(r"^/v1/runs/([^/]+)/metrics$", self.path):
                        rid = m.group(1)
                        parent.metrics_requests += 1
                        if parent.fail_metrics_remaining > 0:
                            parent.fail_metrics_remaining -= 1
                            self._send(503, {"error": "transient_unavailable"})
                            return
                        parent.metrics.setdefault(rid, []).extend(body["points"])
                        self._send(204)
                        return
                    if m := re.match(r"^/v1/runs/([^/]+)/events$", self.path):
                        rid = m.group(1)
                        parent.events.setdefault(rid, []).extend(body["events"])
                        self._send(204)
                        return
                    if m := re.match(r"^/v1/runs/([^/]+)/outputs$", self.path):
                        rid = m.group(1)
                        parent.outputs.setdefault(rid, []).append(body)
                        self._send(200, parent.runs[rid])
                        return
                    if m := re.match(r"^/v1/runs/([^/]+)/finish$", self.path):
                        rid = m.group(1)
                        parent.runs[rid]["status"] = body["status"]
                        parent.runs[rid]["summary"] = {
                            **parent.runs[rid].get("summary", {}),
                            **body.get("summary", {}),
                        }
                        parent.runs[rid]["failure"] = body.get("failure")
                        self._send(200, parent.runs[rid])
                        return
                    if self.path == "/v1/artifacts":
                        aid = new_id("art")
                        art = {"id": aid, **body}
                        parent.artifacts[aid] = art
                        self._send(201, art)
                        return
                    if m := re.match(r"^/v1/artifacts/([^/]+)/commit$", self.path):
                        aid = m.group(1)
                        parent.artifacts[aid]["manifest"] = body.get("manifest")
                        self._send(200, parent.artifacts[aid])
                        return
                self._send(404, {"error": "not_found"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self._httpd.server_address
        self.url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)

    def __enter__(self) -> _MockTorqServer:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 1. LocalSink end-to-end + CAS deduplication
# ---------------------------------------------------------------------------


def test_local_sink_end_to_end_and_cas_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORQ_SERVER_URL", raising=False)
    local_dir = tmp_path / ".torq"
    weights = tmp_path / "policy.pt"
    weights.write_bytes(b"fake-checkpoint-weights-v1")

    with start_run(
        "so101-bc",
        "train-ep1",
        mode="auto",
        local_dir=local_dir,
        params={"lr": 3e-4, "batch_size": 64},
        tags=["robotics", "act"],
        capture_code=False,
    ) as run:
        assert ID_REGEX.match(run.id) and run.id.startswith("run_")
        run.log({"train/loss": 1.25, "train/lr": 3e-4}, step=0)
        run.log({"train/loss": 0.42}, step=1)
        run.event("checkpoint saved", level="info", epoch=1)
        run.summary({"eval/success_rate": 0.91})
        art1 = run.log_artifact(weights, role="model", kind="core.file", metadata={"arch": "act"})
        art2 = run.log_artifact(weights, role="backup", kind="core.file")

    run_dir = local_dir / "runs" / run.id
    run_doc = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run_doc["status"] == "succeeded"
    assert run_doc["project"] == "so101-bc"
    assert run_doc["project_id"] == "so101-bc"
    assert run_doc["summary"] == {"eval/success_rate": 0.91}
    assert run_doc["ended_at"] is not None
    assert len(run_doc["outputs"]) == 2

    metric_lines = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(metric_lines) == 3
    assert {(m["key"], m["step"], m["value"]) for m in metric_lines} == {
        ("train/loss", 0, 1.25),
        ("train/lr", 0, 3e-4),
        ("train/loss", 1, 0.42),
    }

    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    assert len(events) == 1 and events[0]["message"] == "checkpoint saved"

    artifacts = json.loads((run_dir / "artifacts.json").read_text(encoding="utf-8"))
    assert len(artifacts) == 2
    assert art1["digest"] == art2["digest"]
    assert is_valid_digest(art1["digest"])

    # CAS sharding & deduplication
    cas = LocalCas(local_dir / "cas")
    cas_entry = cas.get(art1["digest"])
    hex_part = art1["digest"].split(":")[1]
    assert cas_entry == (local_dir / "cas" / "sha256" / hex_part[:2] / hex_part[2:4] / hex_part).resolve()
    assert (cas_entry / "policy.pt").read_bytes() == b"fake-checkpoint-weights-v1"
    ino_before = (cas_entry / "policy.pt").stat().st_ino
    cas.put(art1["digest"], weights)
    assert (cas_entry / "policy.pt").stat().st_ino == ino_before


def test_metric_validation_rejects_non_finite_and_bool(tmp_path: Path) -> None:
    with start_run("p", "val-test", mode="local", local_dir=tmp_path / ".torq", capture_code=False) as run:
        with pytest.raises(ValueError, match="finite"):
            run.log({"loss": float("nan")}, step=0)
        with pytest.raises(ValueError, match="finite"):
            run.log({"loss": float("inf")}, step=0)
        with pytest.raises(ValueError, match="numeric"):
            run.log({"ok": True}, step=0)  # type: ignore[dict-item]


# ---------------------------------------------------------------------------
# 2. CloudSink background batching + transient 503 retry (zero metric loss)
# ---------------------------------------------------------------------------


def test_cloud_sink_batching_and_transient_503_retry_zero_loss() -> None:
    with _MockTorqServer(fail_metrics_count=2) as srv:
        sink = CloudSink(
            srv.url,
            api_key="tq_secret_test_key",
            batch_size=10,
            flush_interval_s=0.05,
            max_retries=3,
        )
        with start_run("robotics", "cloud-retry", sink=sink, capture_code=False) as run:
            for step in range(35):
                run.log({"loss": round(1.0 / (step + 1), 4)}, step=step)
            run.event("started training", level="info")
            run.summary({"final_loss": 0.0286})

        assert len(srv.runs) == 1
        rid = next(iter(srv.runs))
        assert srv.runs[rid]["status"] == "succeeded"
        assert srv.runs[rid]["summary"] == {"final_loss": 0.0286}
        # All 35 metric points delivered with zero loss despite two 503 responses
        received = srv.metrics[rid]
        assert len(received) == 35
        assert [p["step"] for p in received] == list(range(35))
        assert srv.metrics_requests >= 6  # 4 batches + 2 transient 503 retries
        assert len(srv.events[rid]) == 1
        assert "Bearer tq_secret_test_key" in srv.auth_headers


def test_cloud_sink_non_blocking_log_and_requeue_on_failure() -> None:
    # Point at an unreachable port to verify non-blocking enqueue & zero silent drop on failure
    sink = CloudSink("http://127.0.0.1:1", batch_size=50, flush_interval_s=10.0, max_retries=0, max_buffer=5)
    try:
        t0 = time.monotonic()
        for i in range(4):
            sink.log_metrics("run_01J00000000000000000000001", [{"key": "k", "step": i, "value": float(i)}])
        elapsed = time.monotonic() - t0
        assert elapsed < 0.1
        with pytest.raises(Exception):
            sink.flush()
        # Points were re-queued rather than silently dropped!
        assert len(sink._metric_buf) == 4
    finally:
        sink.close()


# ---------------------------------------------------------------------------
# 3. HybridSink offline resilience
# ---------------------------------------------------------------------------


def test_hybrid_sink_offline_resilience(tmp_path: Path) -> None:
    local_dir = tmp_path / ".torq"
    ckpt = tmp_path / "model.bin"
    ckpt.write_bytes(b"weights")

    sink = HybridSink(local_dir=local_dir, server_url="http://127.0.0.1:1", max_retries=0)
    with start_run("edge-bot", "offline-run", sink=sink, capture_code=False) as run:
        run.log({"reward": 12.5}, step=0)
        run.event("running offline on jetson")
        run.summary({"reward": 12.5})
        run.log_artifact(ckpt, role="checkpoint")

    rdir = local_dir / "runs" / run.id
    assert json.loads((rdir / "run.json").read_text())["status"] == "succeeded"
    assert len((rdir / "metrics.jsonl").read_text().splitlines()) == 1
    assert len((rdir / "events.jsonl").read_text().splitlines()) == 1
    assert len(json.loads((rdir / "artifacts.json").read_text())) == 1
    # Because cloud was unreachable, run must NOT be marked synced
    assert not (rdir / ".synced.json").exists()


def test_hybrid_sink_online_writes_both_and_marks_synced(tmp_path: Path) -> None:
    local_dir = tmp_path / ".torq"
    with _MockTorqServer() as srv:
        with start_run(
            "edge-bot",
            "online-hybrid",
            mode="hybrid",
            local_dir=local_dir,
            server_url=srv.url,
            capture_code=False,
        ) as run:
            run.log({"reward": 42.0}, step=0)
            run.summary({"reward": 42.0})

        rdir = local_dir / "runs" / run.id
        assert (rdir / ".synced.json").exists()
        assert len(srv.runs) == 1
        rid = next(iter(srv.runs))
        assert srv.runs[rid]["status"] == "succeeded"
        assert len(srv.metrics[rid]) == 1


def test_auto_mode_uses_cloud_when_env_set(monkeypatch: pytest.MonkeyPatch) -> None:
    with _MockTorqServer() as srv:
        monkeypatch.setenv("TORQ_SERVER_URL", srv.url)
        with start_run("auto-proj", "auto-cloud", mode="auto", capture_code=False) as run:
            run.log({"acc": 0.99}, step=0)
        assert len(srv.runs) == 1
        rid = next(iter(srv.runs))
        assert srv.runs[rid]["status"] == "succeeded"


# ---------------------------------------------------------------------------
# 4. sync_local_runs push + idempotency
# ---------------------------------------------------------------------------


def test_sync_local_runs_push_and_idempotency(tmp_path: Path) -> None:
    local_dir = tmp_path / ".torq"
    data_dir = tmp_path / "episode_0"
    data_dir.mkdir()
    (data_dir / "meta.json").write_text('{"fps":30}', encoding="utf-8")

    with start_run("fleet", "sync-me", mode="local", local_dir=local_dir, capture_code=False) as run:
        run.log({"vel": 0.8}, step=0)
        run.log({"vel": 1.1}, step=1)
        run.event("episode complete")
        run.summary({"max_vel": 1.1})
        run.log_artifact(data_dir, role="dataset", kind="core.dataset")

    with _MockTorqServer() as srv:
        first = sync_local_runs(local_dir, srv.url, api_key="tq_sync_key")
        assert first == {"synced": [run.id], "skipped": [], "failed": []}
        assert (local_dir / "runs" / run.id / ".synced.json").exists()
        assert len(srv.runs) == 1
        rid = next(iter(srv.runs))
        assert len(srv.metrics[rid]) == 2
        assert len(srv.events[rid]) == 1
        assert len(srv.outputs[rid]) == 1
        assert srv.runs[rid]["status"] == "succeeded"

        # Second call must be completely idempotent
        second = sync_local_runs(local_dir, srv.url, api_key="tq_sync_key")
        assert second == {"synced": [], "skipped": [run.id], "failed": []}
        assert len(srv.runs) == 1


# ---------------------------------------------------------------------------
# 5. Exception safety in `with start_run(...)`
# ---------------------------------------------------------------------------


def test_context_manager_never_masks_user_exception() -> None:
    calls: list[str] = []

    class BrokenSink:
        def start_run(self, run_record: dict[str, Any]) -> str:
            calls.append("start")
            return run_record["id"]

        def log_metrics(self, run_id: str, points: list[dict[str, Any]]) -> None:
            calls.append("log")

        def log_events(self, run_id: str, events: list[dict[str, Any]]) -> None:
            return None

        def set_summary(self, run_id: str, summary: dict[str, float]) -> None:
            return None

        def attach_artifact(self, run_id: str, *, role: str, artifact: dict[str, Any], local_path: Path | None = None) -> dict[str, Any]:
            return artifact

        def flush(self) -> None:
            calls.append("flush")
            raise RuntimeError("flush exploded")

        def finish_run(self, run_id: str, *, status: str, summary: dict[str, float], ended_at: str, failure: dict[str, Any] | None = None) -> None:
            calls.append(f"finish:{status}")
            raise RuntimeError("finish exploded")

        def close(self) -> None:
            calls.append("close")
            raise RuntimeError("close exploded")

    with pytest.raises(ValueError, match="user training crash"):
        with start_run("p", "boom", sink=BrokenSink(), capture_code=False) as run:
            run.log({"loss": 1.0}, step=0)
            raise ValueError("user training crash")

    assert calls == ["start", "log", "flush", "finish:failed", "close"]


# ---------------------------------------------------------------------------
# 6. Security tests: symlink cycles, out-of-root escapes, CAS traversal, git PAT scrub
# ---------------------------------------------------------------------------


def test_security_symlink_cycle_dos_protection(tmp_path: Path) -> None:
    root = tmp_path / "cyclic_artifact"
    sub = root / "sub"
    sub.mkdir(parents=True)
    (root / "a.txt").write_text("hello", encoding="utf-8")
    (sub / "loop").symlink_to(root)

    digest, size_bytes, manifest = digest_path(root)
    assert is_valid_digest(digest)
    assert size_bytes == 5
    assert [entry[0] for entry in manifest["files"]] == ["a.txt"]


def test_security_out_of_root_symlink_rejected(tmp_path: Path) -> None:
    secret = tmp_path / "host_secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "x.txt").write_text("outside", encoding="utf-8")

    # File symlink escape
    art_file_escape = tmp_path / "art_file_escape"
    art_file_escape.mkdir()
    (art_file_escape / "leak.txt").symlink_to(secret)
    with pytest.raises(ValueError, match="escapes root"):
        digest_path(art_file_escape)

    # Directory symlink escape
    art_dir_escape = tmp_path / "art_dir_escape"
    art_dir_escape.mkdir()
    (art_dir_escape / "leak_dir").symlink_to(outside_dir)
    with pytest.raises(ValueError, match="escapes root"):
        digest_path(art_dir_escape)

    # LocalCas.put also refuses out-of-root symlinks
    cas = LocalCas(tmp_path / "cas")
    valid_digest = f"sha256:{'a' * 64}"
    with pytest.raises(ValueError, match="escapes root"):
        cas.put(valid_digest, art_file_escape)


def test_security_cas_path_traversal_and_bad_digests(tmp_path: Path) -> None:
    cas = LocalCas(tmp_path / "cas")
    sample = tmp_path / "ok.bin"
    sample.write_bytes(b"ok")

    bad_digests = [
        "sha256:../../../../etc/passwd",
        "sha256:../" + "a" * 61,
        "md5:" + "a" * 32,
        "sha256:" + "A" * 64,
        "sha256:short",
        "",
    ]
    for bad in bad_digests:
        assert not is_valid_digest(bad)
        with pytest.raises(ValueError):
            cas.exists(bad)
        with pytest.raises(ValueError):
            cas.get(bad)
        with pytest.raises(ValueError):
            cas.put(bad, sample)


def test_security_git_pat_credential_scrubbing(tmp_path: Path) -> None:
    assert (
        scrub_remote_url("https://alice:ghp_SuperSecretToken123@github.com/torq/repo.git")
        == "https://github.com/torq/repo.git"
    )
    assert (
        scrub_remote_url("https://ghp_TokenOnly@github.com/torq/repo.git")
        == "https://github.com/torq/repo.git"
    )
    assert (
        scrub_remote_url("https://oauth2:glpat-xyz@gitlab.com:8443/team/repo.git")
        == "https://gitlab.com:8443/team/repo.git"
    )
    assert scrub_remote_url("git@github.com:torq/repo.git") == "git@github.com:torq/repo.git"

    # End-to-end git repo test
    repo = tmp_path / "git_repo"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "t@example.com"}
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://bot:ghp_LEAKED@github.com/acme/robot.git"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )
    (repo / "main.py").write_text("print('v1')\n", encoding="utf-8")
    subprocess.run(["git", "add", "main.py"], cwd=repo, check=True, capture_output=True, env=env)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True, env=env)
    (repo / "main.py").write_text("print('v2')\n", encoding="utf-8")

    code_ref = capture_code_ref(repo)
    assert code_ref is not None
    assert code_ref["repo"] == "https://github.com/acme/robot.git"
    assert "ghp_LEAKED" not in (code_ref["repo"] or "")
    assert code_ref["dirty"] is True
    assert is_valid_digest(code_ref["diff_digest"])


# ---------------------------------------------------------------------------
# 7. Cross-language canonical digest golden vector + ULID monotonicity
# ---------------------------------------------------------------------------


def test_cross_language_canonical_digest_golden_vector(tmp_path: Path) -> None:
    # Matches packages/schema/tests/schema.test.ts exact canonicalManifestJson vector
    assert canonical_json({"b": 2, "a": {"d": 4, "c": 3}}) == '{"a":{"c":3,"d":4},"b":2}'
    golden_manifest = {
        "files": [
            ["a.bin", 5, "a" * 64],
            ["z.bin", 10, "b" * 64],
        ]
    }
    expected_canonical = f'{{"files":[["a.bin",5,"{"a" * 64}"],["z.bin",10,"{"b" * 64}"]]}}'
    assert canonical_json(golden_manifest) == expected_canonical

    # Verify digest_path produces identical canonical hash on real directory files
    d = tmp_path / "golden"
    d.mkdir()
    (d / "z.bin").write_bytes(b"0123456789")
    (d / "a.bin").write_bytes(b"hello")
    digest, total_size, manifest = digest_path(d)
    assert total_size == 15
    a_hex = sha256_file(d / "a.bin")
    z_hex = sha256_file(d / "z.bin")
    ts_canonical = f'{{"files":[["a.bin",5,"{a_hex}"],["z.bin",10,"{z_hex}"]]}}'
    assert digest == f"sha256:{hashlib.sha256(ts_canonical.encode('utf-8')).hexdigest()}"
    assert manifest == {"files": [["a.bin", 5, a_hex], ["z.bin", 10, z_hex]]}
    assert is_valid_digest(digest_descriptor({"uri": "s3://bucket/data", "version": 1}))


def test_ulid_format_and_monotonicity() -> None:
    ids = [new_id("run") for _ in range(50)]
    for rid in ids:
        assert ID_REGEX.match(rid)
    assert ids == sorted(ids)
    assert len(set(ids)) == 50


# ---------------------------------------------------------------------------
# 8. Telemetry
# ---------------------------------------------------------------------------


def test_telemetry_metrics_and_sampler() -> None:
    metrics = sample_system_metrics()
    if "sys/cpu_load_pct" in metrics:
        assert 0.0 <= metrics["sys/cpu_load_pct"] <= 100.0
    if "sys/rss_mb" in metrics:
        assert metrics["sys/rss_mb"] > 0.0

    collected: list[tuple[dict[str, float], int]] = []
    sampler = SystemTelemetrySampler(lambda m, s: collected.append((m, s)), interval_s=0.1)
    sampler.start()
    time.sleep(0.25)
    sampler.stop()
    assert len(collected) >= 1


# ---------------------------------------------------------------------------
# 9. Integrations: MCAP, LeRobot, HuggingFace TrainerCallback
# ---------------------------------------------------------------------------


def test_mcap_classification_and_magic_validation(tmp_path: Path) -> None:
    assert classify_schema("geometry_msgs/msg/TwistStamped") == "action"
    assert classify_schema("sensor_msgs/msg/Image") == "camera"
    assert classify_schema("sensor_msgs/msg/CompressedImage") == "camera"
    assert classify_schema("sensor_msgs/msg/JointState") == "state"
    assert classify_schema("sensor_msgs/msg/PointCloud2") == "lidar"
    assert classify_schema("sensor_msgs/msg/Imu") == "imu"
    assert classify_schema("nav_msgs/msg/Odometry") == "state"
    assert classify_schema("foxglove.CompressedImage") == "camera"
    assert classify_schema("custom/Unknown", "/front_camera/rgb") == "camera"

    bad_mcap = tmp_path / "not_mcap.mcap"
    bad_mcap.write_bytes(b"NOT_AN_MCAP_FILE")
    with pytest.raises(ValueError, match="Invalid MCAP magic"):
        inspect_mcap(bad_mcap)

    valid_mcap = tmp_path / "valid.mcap"
    valid_mcap.write_bytes(MCAP_MAGIC + b"\x00" * 16)
    meta = inspect_mcap(valid_mcap)
    assert meta["size_bytes"] == len(MCAP_MAGIC) + 16
    assert "topics" in meta and "camera_topics" in meta and "action_topics" in meta


def test_mcap_full_inspection_with_optional_reader(tmp_path: Path) -> None:
    mcap_writer = pytest.importorskip("mcap.writer", reason="optional mcap extra not installed")
    real_mcap = tmp_path / "episode.mcap"
    with real_mcap.open("wb") as fh:
        w = mcap_writer.Writer(fh)
        w.start(profile="ros2", library="torq-test")
        cam_schema = w.register_schema(name="sensor_msgs/msg/CompressedImage", encoding="cdr", data=b"")
        act_schema = w.register_schema(name="geometry_msgs/msg/TwistStamped", encoding="cdr", data=b"")
        cam_ch = w.register_channel(schema_id=cam_schema, topic="/cam/front", message_encoding="cdr")
        act_ch = w.register_channel(schema_id=act_schema, topic="/cmd_vel", message_encoding="cdr")
        for i in range(5):
            ts = (i + 1) * 100_000_000
            w.add_message(channel_id=cam_ch, log_time=ts, data=b"img", publish_time=ts)
            w.add_message(channel_id=act_ch, log_time=ts, data=b"cmd", publish_time=ts)
        w.finish()

    parsed = inspect_mcap(real_mcap)
    assert parsed["indexed"] is True
    assert parsed["message_count"] == 10
    assert parsed["camera_topics"] == ["/cam/front"]
    assert parsed["action_topics"] == ["/cmd_vel"]
    assert parsed["duration_s"] == 0.4


def test_lerobot_dataset_inspection(tmp_path: Path) -> None:
    ds = tmp_path / "so101_pick_place"
    (ds / "meta").mkdir(parents=True)
    (ds / "data").mkdir()
    info = {
        "codebase_version": "v2.1",
        "robot_type": "so101",
        "fps": 30,
        "total_episodes": 50,
        "total_frames": 15000,
        "features": {
            "observation.images.top": {"dtype": "video", "shape": [480, 640, 3]},
            "observation.images.wrist": {"dtype": "image", "shape": [240, 320, 3]},
            "action": {"dtype": "float32", "shape": [6]},
            "observation.state": {"dtype": "float32", "shape": [6]},
        },
    }
    (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    meta = inspect_lerobot_dataset(ds)
    assert meta["robot_type"] == "so101"
    assert meta["fps"] == 30
    assert meta["total_episodes"] == 50
    assert meta["total_frames"] == 15000
    assert meta["action_dim"] == 6
    assert meta["state_dim"] == 6
    assert meta["cameras"] == ["observation.images.top", "observation.images.wrist"]
    assert meta["camera_streams"][0] == {
        "key": "observation.images.top",
        "dtype": "video",
        "shape": [480, 640, 3],
    }

    # Missing data/ directory should raise FileNotFoundError
    ds_broken = tmp_path / "missing_data"
    (ds_broken / "meta").mkdir(parents=True)
    (ds_broken / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="data directory"):
        inspect_lerobot_dataset(ds_broken)


def test_hf_trainer_callback(tmp_path: Path) -> None:
    local_dir = tmp_path / ".torq"
    with start_run("llm", "hf-cb", mode="local", local_dir=local_dir, capture_code=False) as run:
        cb = TorqTrainerCallback(run)
        state = SimpleNamespace(global_step=42)
        cb.on_log(None, state, None, logs={"loss": 0.31, "lr": 1e-4, "note": "skip", "bad": float("nan")})
        cb.on_evaluate(None, state, None, metrics={"eval_loss": 0.29, "eval_flag": True})
        cb.on_train_end(None, state, None)

    run_dir = local_dir / "runs" / run.id
    run_doc = json.loads((run_dir / "run.json").read_text())
    assert run_doc["summary"] == {"eval_loss": 0.29}
    pts = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert {(p["key"], p["step"], p["value"]) for p in pts} == {
        ("loss", 42, 0.31),
        ("lr", 42, 1e-4),
        ("eval_loss", 42, 0.29),
    }


def test_python_sdk_400_does_not_stall_queue_and_validates_inputs() -> None:
    received: list[int] = []
    finished: list[dict[str, Any]] = []

    def handler(method: str, path: str, body: Any) -> tuple[int, Any]:
        if path.endswith("/metrics"):
            pts = body["points"]
            if any(p["key"] == "reject_me" for p in pts):
                return 400, {"error": {"code": "VALIDATION_ERROR", "message": "bad"}}
            received.extend(p["step"] for p in pts)
            return 202, {"ok": True}
        if path.endswith("/finish"):
            finished.append(body)
            return 200, {"ok": True}
        return 200, {"id": "run_test_400"}

    with _MockTorqServer(handler) as srv:
        sink = CloudSink(srv.url, batch_size=1, flush_interval_s=60.0, max_retries=1)
        run = start_run("py-400", "non-blocking-4xx", sink=sink, capture_code=False)
        try:
            with pytest.raises(ValueError, match="non-empty"):
                run.event("")
            with pytest.raises(ValueError, match="1..128"):
                run.log({"k" * 129: 1.0}, step=0)

            run.log({"reject_me": 1.0}, step=0)
            run.log({"valid": 2.0}, step=1)
            run.finish()
        finally:
            run.close()

    assert received == [1]
    assert len(finished) == 1
    assert finished[0]["status"] == "succeeded"


def test_python_sync_crashed_run_marked_failed_and_no_drop_over_buffer(tmp_path: Path) -> None:
    local_dir = tmp_path / ".torq"
    local = LocalSink(local_dir)
    # Create a crashed local run (never finished -> status remains "running") with 600 points
    run_id = local.start_run(
        {
            "id": "run_01CRASHED00000000000000001",
            "project": "robot",
            "project_id": "robot",
            "name": "crashed-run",
            "status": "running",
            "created_at": "2026-12-13T00:00:00Z",
        }
    )
    local.log_metrics(
        run_id,
        [{"key": "torque", "step": i, "value": float(i), "t": "2026-12-13T00:00:00Z"} for i in range(600)],
    )
    local.close()

    received_count = 0
    finish_bodies: list[dict[str, Any]] = []

    def handler(method: str, path: str, body: Any) -> tuple[int, Any]:
        nonlocal received_count
        if path.endswith("/metrics"):
            received_count += len(body["points"])
            return 202, {"ok": True}
        if path.endswith("/finish"):
            finish_bodies.append(body)
            return 200, {"ok": True}
        if path == "/v1/projects" and method == "GET":
            return 200, {"items": []}
        if path == "/v1/projects" and method == "POST":
            return 201, {"id": "prj_test", "name": body["name"]}
        if path == "/v1/runs" and method == "POST":
            return 201, {"id": "run_remote_crashed"}
        return 200, {"ok": True}

    with _MockTorqServer(handler) as srv:
        res = sync_local_runs(local_dir, srv.url)

    assert res["synced"] == [run_id]
    assert received_count == 600
    assert len(finish_bodies) == 1
    assert finish_bodies[0]["status"] == "failed"
    assert finish_bodies[0]["failure"]["kind"] == "infra_error"
