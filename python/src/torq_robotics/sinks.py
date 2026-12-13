"""Local, cloud, and hybrid run sinks plus idempotent local-to-cloud sync."""

from __future__ import annotations

import collections
import json
import logging
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from torq_robotics.cas import LocalCas

logger = logging.getLogger("torq_robotics")
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class RunSink(Protocol):
    def start_run(self, run_record: dict[str, Any]) -> str: ...
    def log_metrics(self, run_id: str, points: list[dict[str, Any]]) -> None: ...
    def log_events(self, run_id: str, events: list[dict[str, Any]]) -> None: ...
    def set_summary(self, run_id: str, summary: dict[str, float]) -> None: ...
    def attach_artifact(self, run_id: str, *, role: str, artifact: dict[str, Any], local_path: Path | None = None) -> dict[str, Any]: ...
    def finish_run(self, run_id: str, *, status: str, summary: dict[str, float], ended_at: str, failure: dict[str, Any] | None = None) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...


class LocalSink:
    """Zero-network durable sink writing ``.torq/runs/<run_id>/`` and ``.torq/cas/``."""

    def __init__(self, base_dir: str | Path = ".torq") -> None:
        self.base_dir = Path(base_dir)
        self.runs_dir = self.base_dir / "runs"
        self.cas = LocalCas(self.base_dir / "cas")
        self._lock = threading.Lock()

    def _run_dir(self, run_id: str) -> Path:
        root = self.runs_dir.resolve()
        target = (root / run_id).resolve()
        if not target.is_relative_to(root) or target == root:
            raise ValueError(f"Invalid run_id path: {run_id!r}")
        return target

    def _append_jsonl(self, run_id: str, filename: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        payload = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows)
        with self._lock:
            with (self._run_dir(run_id) / filename).open("a", encoding="utf-8") as fh:
                fh.write(payload)

    def start_run(self, run_record: dict[str, Any]) -> str:
        run_id = str(run_record["id"])
        with self._lock:
            rdir = self._run_dir(run_id)
            rdir.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(rdir / "run.json", run_record)
            _atomic_write_json(rdir / "artifacts.json", [])
        return run_id

    def log_metrics(self, run_id: str, points: list[dict[str, Any]]) -> None:
        self._append_jsonl(run_id, "metrics.jsonl", points)

    def log_events(self, run_id: str, events: list[dict[str, Any]]) -> None:
        self._append_jsonl(run_id, "events.jsonl", events)

    def set_summary(self, run_id: str, summary: dict[str, float]) -> None:
        with self._lock:
            run_file = self._run_dir(run_id) / "run.json"
            rec = json.loads(run_file.read_text(encoding="utf-8"))
            rec["summary"] = {**rec.get("summary", {}), **summary}
            _atomic_write_json(run_file, rec)

    def attach_artifact(self, run_id: str, *, role: str, artifact: dict[str, Any], local_path: Path | None = None) -> dict[str, Any]:
        record = dict(artifact)
        if local_path is not None:
            cas_path = self.cas.put(record["digest"], local_path)
            record.setdefault("cas_path", str(cas_path))
            record.setdefault("storage", {"backend": "local_cas", "uri": str(cas_path)})
        with self._lock:
            rdir = self._run_dir(run_id)
            art_file = rdir / "artifacts.json"
            existing = json.loads(art_file.read_text(encoding="utf-8")) if art_file.exists() else []
            existing.append({"role": role, **record})
            _atomic_write_json(art_file, existing)
            run_file = rdir / "run.json"
            rec = json.loads(run_file.read_text(encoding="utf-8"))
            rec["outputs"] = [*rec.get("outputs", []), {"role": role, "artifact_id": record["id"]}]
            _atomic_write_json(run_file, rec)
        return record

    def finish_run(self, run_id: str, *, status: str, summary: dict[str, float], ended_at: str, failure: dict[str, Any] | None = None) -> None:
        with self._lock:
            run_file = self._run_dir(run_id) / "run.json"
            rec = json.loads(run_file.read_text(encoding="utf-8"))
            rec["status"], rec["ended_at"] = status, ended_at
            if summary:
                rec["summary"] = {**rec.get("summary", {}), **summary}
            if failure is not None:
                rec["failure"] = failure
            _atomic_write_json(run_file, rec)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        return None


class CloudSink:
    """Non-blocking HTTP/1.1 sink with background batching, retries, and zero silent loss."""

    def __init__(
        self,
        server_url: str,
        api_key: str | None = None,
        *,
        batch_size: int = 500,
        flush_interval_s: float = 1.0,
        max_buffer: int = 50_000,
        max_retries: int = 3,
        timeout_s: float = 15.0,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.api_key = api_key
        self.batch_size = max(1, int(batch_size))
        self.flush_interval_s = max(0.05, float(flush_interval_s))
        self.max_buffer = max(1, int(max_buffer))
        self.max_retries = max(0, int(max_retries))
        self.timeout_s = float(timeout_s)

        self._buf_lock = threading.Lock()
        self._drain_lock = threading.Lock()
        self._metric_buf: collections.deque[tuple[str, dict[str, Any]]] = collections.deque()
        self._event_buf: collections.deque[tuple[str, dict[str, Any]]] = collections.deque()
        self._run_id_map: dict[str, str] = {}
        self._run_project_ids: dict[str, str] = {}
        self._project_ids: dict[str, str] = {}
        self._last_error: Exception | None = None

        self._wake = threading.Event()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._worker_loop, name="torq-cloud-sink", daemon=True)
        self._worker.start()

    def _request(self, method: str, path: str, payload: Any | None = None) -> Any:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json", "User-Agent": "torq-robotics-python/0.1.0", "Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(f"{self.server_url}{path}", data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    if resp.status == 204:
                        return None
                    raw = resp.read()
                    return json.loads(raw.decode("utf-8")) if raw else None
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in _RETRYABLE_STATUS or attempt == self.max_retries:
                    raise
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    raise
            time.sleep(min(2.0, 0.05 * (2**attempt)))
        assert last_exc is not None
        raise last_exc

    def _resolve_project_id(self, project: str) -> str:
        if project.startswith("prj_") or project in self._project_ids:
            return self._project_ids.get(project, project)
        try:
            listing = self._request("GET", "/v1/projects")
            items = listing.get("items", listing) if isinstance(listing, dict) else listing
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("name") == project and item.get("id"):
                        self._project_ids[project] = str(item["id"])
                        return self._project_ids[project]
            created = self._request("POST", "/v1/projects", {"name": project})
            if isinstance(created, dict) and created.get("id"):
                self._project_ids[project] = str(created["id"])
                return self._project_ids[project]
        except Exception:
            pass
        return project

    def _remote_id(self, run_id: str) -> str:
        return self._run_id_map.get(run_id, run_id)

    def start_run(self, run_record: dict[str, Any]) -> str:
        project_id = self._resolve_project_id(str(run_record.get("project_id") or run_record.get("project") or "default"))
        payload = {
            "project_id": project_id,
            "name": run_record["name"],
            "mode": run_record.get("mode", "tracked"),
            "params": run_record.get("params", {}),
            "tags": run_record.get("tags", []),
            "inputs": run_record.get("inputs", []),
            "code": run_record.get("code"),
            "environment": run_record.get("environment", {}),
        }
        resp = self._request("POST", "/v1/runs", payload)
        remote_id = str(resp["id"]) if isinstance(resp, dict) and resp.get("id") else str(run_record["id"])
        self._run_id_map[str(run_record["id"])] = self._run_id_map[remote_id] = remote_id
        self._run_project_ids[remote_id] = project_id
        return remote_id

    def _enqueue(self, buf: collections.deque[tuple[str, dict[str, Any]]], run_id: str, items: list[dict[str, Any]], *, wake_now: bool) -> None:
        if not items:
            return
        with self._buf_lock:
            for item in items:
                buf.append((run_id, item))
            overflow = len(buf) - self.max_buffer
            if overflow > 0:
                for _ in range(overflow):
                    buf.popleft()
                logger.warning("torq CloudSink buffer exceeded max_buffer=%d; dropped %d oldest", self.max_buffer, overflow)
            should_wake = wake_now or len(buf) >= self.batch_size
        if should_wake:
            self._wake.set()

    def log_metrics(self, run_id: str, points: list[dict[str, Any]]) -> None:
        self._enqueue(self._metric_buf, run_id, points, wake_now=False)

    def log_events(self, run_id: str, events: list[dict[str, Any]]) -> None:
        self._enqueue(self._event_buf, run_id, events, wake_now=True)

    def _drain_queue(self, buf: collections.deque[tuple[str, dict[str, Any]]], suffix: str, key: str) -> bool:
        with self._buf_lock:
            if not buf:
                return True
            target_run = buf[0][0]
            batch: list[dict[str, Any]] = []
            while buf and buf[0][0] == target_run and len(batch) < self.batch_size:
                batch.append(buf.popleft()[1])
        try:
            self._request("POST", f"/v1/runs/{self._remote_id(target_run)}/{suffix}", {key: batch})
            return True
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRYABLE_STATUS and 400 <= exc.code < 500:
                # Non-retryable 4xx client error: drop the rejected batch so subsequent valid
                # batches and finish_run are not blocked forever.
                logger.warning("torq CloudSink dropping rejected batch (%d %s, HTTP %d): %s", len(batch), key, exc.code, exc)
                return True
            self._last_error = exc
            logger.warning("torq CloudSink failed to send %d %s: %s", len(batch), key, exc)
            with self._buf_lock:
                for item in reversed(batch):
                    buf.appendleft((target_run, item))
                while len(buf) > self.max_buffer:
                    buf.popleft()
            return False
        except Exception as exc:
            self._last_error = exc
            logger.warning("torq CloudSink failed to send %d %s: %s", len(batch), key, exc)
            with self._buf_lock:
                for item in reversed(batch):
                    buf.appendleft((target_run, item))
                while len(buf) > self.max_buffer:
                    buf.popleft()
            return False

    def _drain_once(self) -> bool:
        with self._drain_lock:
            return self._drain_queue(self._metric_buf, "metrics", "points") and self._drain_queue(self._event_buf, "events", "events")

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(timeout=self.flush_interval_s)
            self._wake.clear()
            self._drain_once()

    def flush(self) -> None:
        while True:
            with self._buf_lock:
                if not self._metric_buf and not self._event_buf:
                    return
            if not self._drain_once():
                if self._last_error is not None:
                    raise self._last_error
                return

    def set_summary(self, run_id: str, summary: dict[str, float]) -> None:
        path = f"/v1/runs/{self._remote_id(run_id)}/summary"
        try:
            self._request("PUT", path, {"summary": summary})
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 405):
                self._request("POST", path, {"summary": summary})
            else:
                raise

    def attach_artifact(self, run_id: str, *, role: str, artifact: dict[str, Any], local_path: Path | None = None) -> dict[str, Any]:
        remote_id = self._remote_id(run_id)
        project_id = self._resolve_project_id(str(artifact.get("project_id") or self._run_project_ids.get(remote_id, "")))
        resp = self._request(
            "POST",
            "/v1/artifacts",
            {
                "project_id": project_id,
                "kind": artifact["kind"],
                "name": artifact["name"],
                "digest": artifact["digest"],
                "size_bytes": artifact.get("size_bytes"),
                "sensitivity": artifact.get("sensitivity", "internal"),
                "metadata": artifact.get("metadata", {}),
            },
        )
        art_id = str(resp["id"]) if isinstance(resp, dict) and resp.get("id") else str(artifact["id"])
        if artifact.get("manifest"):
            try:
                self._request("POST", f"/v1/artifacts/{art_id}/commit", {"manifest": artifact["manifest"], "size_bytes": artifact.get("size_bytes")})
            except urllib.error.HTTPError as exc:
                if exc.code not in (404, 405):
                    raise
        self._request("POST", f"/v1/runs/{remote_id}/outputs", {"role": role, "artifact_id": art_id})
        return resp if isinstance(resp, dict) else artifact

    def finish_run(self, run_id: str, *, status: str, summary: dict[str, float], ended_at: str, failure: dict[str, Any] | None = None) -> None:
        self.flush()
        self._request("POST", f"/v1/runs/{self._remote_id(run_id)}/finish", {"status": status, "summary": summary, "failure": failure})

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._worker.is_alive():
            self._worker.join(timeout=5.0)


class HybridSink:
    """Durable-first sink: writes locally first, forwards asynchronously to cloud."""

    def __init__(self, local_dir: str | Path = ".torq", server_url: str = "", api_key: str | None = None, **cloud_kwargs: Any) -> None:
        self.local = LocalSink(local_dir)
        self.cloud = CloudSink(server_url, api_key=api_key, **cloud_kwargs)
        self._cloud_ids: dict[str, str] = {}
        self._degraded: set[str] = set()

    def _try_cloud(self, run_id: str, op: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            self._degraded.add(run_id)
            logger.warning("torq HybridSink cloud %s failed (preserved locally): %s", op, exc)
            return None

    def start_run(self, run_record: dict[str, Any]) -> str:
        local_id = self.local.start_run(run_record)
        if cid := self._try_cloud(local_id, "start_run", lambda: self.cloud.start_run(run_record)):
            self._cloud_ids[local_id] = cid
        return local_id

    def log_metrics(self, run_id: str, points: list[dict[str, Any]]) -> None:
        self.local.log_metrics(run_id, points)
        if cid := self._cloud_ids.get(run_id):
            self.cloud.log_metrics(cid, points)

    def log_events(self, run_id: str, events: list[dict[str, Any]]) -> None:
        self.local.log_events(run_id, events)
        if cid := self._cloud_ids.get(run_id):
            self.cloud.log_events(cid, events)

    def set_summary(self, run_id: str, summary: dict[str, float]) -> None:
        self.local.set_summary(run_id, summary)
        if cid := self._cloud_ids.get(run_id):
            self._try_cloud(run_id, "set_summary", lambda: self.cloud.set_summary(cid, summary))

    def attach_artifact(self, run_id: str, *, role: str, artifact: dict[str, Any], local_path: Path | None = None) -> dict[str, Any]:
        local_art = self.local.attach_artifact(run_id, role=role, artifact=artifact, local_path=local_path)
        if cid := self._cloud_ids.get(run_id):
            self._try_cloud(run_id, "attach_artifact", lambda: self.cloud.attach_artifact(cid, role=role, artifact=local_art, local_path=local_path))
        return local_art

    def finish_run(self, run_id: str, *, status: str, summary: dict[str, float], ended_at: str, failure: dict[str, Any] | None = None) -> None:
        self.local.finish_run(run_id, status=status, summary=summary, ended_at=ended_at, failure=failure)
        if cid := self._cloud_ids.get(run_id):
            def _finish() -> None:
                self.cloud.finish_run(cid, status=status, summary=summary, ended_at=ended_at, failure=failure)
                if run_id not in self._degraded:
                    _atomic_write_json(self.local._run_dir(run_id) / ".synced.json", {"remote_run_id": cid, "server_url": self.cloud.server_url, "synced_at": utc_now()})
            self._try_cloud(run_id, "finish_run", _finish)

    def flush(self) -> None:
        self.local.flush()
        try:
            self.cloud.flush()
        except Exception as exc:
            logger.warning("torq HybridSink cloud flush failed: %s", exc)

    def close(self) -> None:
        self.local.close()
        self.cloud.close()


def sync_local_runs(local_dir: str | Path, server_url: str, api_key: str | None = None) -> dict[str, list[str]]:
    """Push unsynced local runs in ``<local_dir>/runs/*`` to a Torq server idempotently."""
    runs_root = Path(local_dir) / "runs"
    result: dict[str, list[str]] = {"synced": [], "skipped": [], "failed": []}
    if not runs_root.is_dir():
        return result

    cloud = CloudSink(server_url, api_key=api_key)
    try:
        for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
            run_file = run_dir / "run.json"
            if not run_file.is_file():
                continue
            sync_marker = run_dir / ".synced.json"
            if sync_marker.exists():
                result["skipped"].append(run_dir.name)
                continue
            try:
                rec = json.loads(run_file.read_text(encoding="utf-8"))
                remote_id = cloud.start_run(rec)
                # Stream & flush in bounded chunks so large runs (>50k points) never overflow max_buffer.
                for chunk_fn, rows in (
                    (cloud.log_metrics, _read_jsonl(run_dir / "metrics.jsonl")),
                    (cloud.log_events, _read_jsonl(run_dir / "events.jsonl")),
                ):
                    for i in range(0, len(rows), cloud.batch_size):
                        chunk_fn(remote_id, rows[i : i + cloud.batch_size])
                        cloud.flush()
                art_file = run_dir / "artifacts.json"
                if art_file.is_file():
                    for art in json.loads(art_file.read_text(encoding="utf-8")):
                        cloud.attach_artifact(remote_id, role=str(art.get("role", "output")), artifact=art)
                summary = rec.get("summary") or {}
                if summary:
                    cloud.set_summary(remote_id, summary)
                raw_status = rec.get("status")
                failure = rec.get("failure")
                if raw_status in ("succeeded", "failed", "cancelled"):
                    status = raw_status
                else:
                    # A local run still marked "running" crashed or was killed before finishing cleanly.
                    status = "failed"
                    if not failure:
                        failure = {
                            "kind": "infra_error",
                            "message": f"Local run had non-terminal status {raw_status!r} when synced",
                        }
                cloud.finish_run(remote_id, status=status, summary=summary, ended_at=rec.get("ended_at") or utc_now(), failure=failure)
                _atomic_write_json(sync_marker, {"remote_run_id": remote_id, "server_url": cloud.server_url, "synced_at": utc_now()})
                result["synced"].append(run_dir.name)
            except Exception as exc:
                logger.warning("Failed to sync local run %s: %s", run_dir.name, exc)
                result["failed"].append(run_dir.name)
    finally:
        cloud.close()
    return result
