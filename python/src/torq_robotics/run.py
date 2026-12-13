"""Prefixed ULID generation, git provenance capture, and Run lifecycle context manager."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from torq_robotics.digest import digest_path
from torq_robotics.sinks import CloudSink, HybridSink, LocalSink, RunSink, utc_now
from torq_robotics.telemetry import SystemTelemetrySampler

logger = logging.getLogger("torq_robotics")

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ARTIFACT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")
_GIT_TIMEOUT_S = 2.0
_MAX_DIFF_BYTES = 16 * 1024 * 1024

_ulid_lock = threading.Lock()
_last_ms = 0
_last_rand = bytearray(10)


def new_id(prefix: str = "run") -> str:
    """Generate a monotonic prefixed ULID matching TypeScript ``@torq/schema``."""
    global _last_ms
    with _ulid_lock:
        now = int(time.time() * 1000)
        if now == _last_ms:
            for i in range(9, -1, -1):
                if _last_rand[i] < 255:
                    _last_rand[i] += 1
                    break
                _last_rand[i] = 0
        else:
            _last_ms = now
            _last_rand[:] = os.urandom(10)

        t, bits = now, int.from_bytes(_last_rand, "big")
        time_chars = [""] * 10
        for i in range(9, -1, -1):
            time_chars[i], t = _CROCKFORD[t & 31], t >> 5
        rand_chars = [""] * 16
        for i in range(15, -1, -1):
            rand_chars[i], bits = _CROCKFORD[bits & 31], bits >> 5
    return f"{prefix}_{''.join(time_chars)}{''.join(rand_chars)}"


def scrub_remote_url(url: str) -> str:
    """Remove embedded user/token credentials from git remote URLs."""
    trimmed = url.strip()
    if "://" not in trimmed:
        return trimmed
    parts = urlsplit(trimmed)
    if parts.username is None and parts.password is None:
        return trimmed
    host = f"[{parts.hostname}]" if parts.hostname and ":" in parts.hostname else (parts.hostname or "")
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=_GIT_TIMEOUT_S, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _hash_git_diff(cwd: Path) -> str | None:
    """Stream-hash ``git diff HEAD`` with strict byte and wall-clock caps."""
    try:
        proc = subprocess.Popen(["git", "diff", "HEAD"], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:
        return None
    h, seen, deadline = hashlib.sha256(), 0, time.monotonic() + _GIT_TIMEOUT_S
    try:
        assert proc.stdout is not None
        while seen < _MAX_DIFF_BYTES and time.monotonic() < deadline:
            chunk = proc.stdout.read(min(65536, _MAX_DIFF_BYTES - seen))
            if not chunk:
                break
            h.update(chunk)
            seen += len(chunk)
        if seen >= _MAX_DIFF_BYTES or time.monotonic() >= deadline:
            proc.kill()
        proc.wait(timeout=1.0)
    except (OSError, subprocess.SubprocessError):
        proc.kill()
        return None
    return f"sha256:{h.hexdigest()}"


def capture_code_ref(cwd: Path | str | None = None) -> dict[str, Any] | None:
    """Capture sanitized git provenance (repo, commit, dirty, streamed diff_digest)."""
    workdir = Path(cwd) if cwd is not None else Path.cwd()
    commit = _run_git(["rev-parse", "HEAD"], workdir)
    if not commit:
        return None
    raw_remote = _run_git(["config", "--get", "remote.origin.url"], workdir)
    dirty = bool(_run_git(["status", "--porcelain"], workdir))
    return {
        "repo": scrub_remote_url(raw_remote) if raw_remote else None,
        "commit": commit,
        "dirty": dirty,
        "diff_digest": _hash_git_diff(workdir) if dirty else None,
    }


def _sanitize_artifact_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", raw.lower()).strip("._-")[:100]
    if not cleaned:
        return "artifact"
    return cleaned if _ARTIFACT_NAME_RE.match(cleaned) else f"a-{cleaned[:98]}"


def _validate_finite_metrics(metrics: dict[str, int | float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in metrics.items():
        ks = str(k)
        if not ks or len(ks) > 128:
            raise ValueError(f"Metric key must be 1..128 characters, got length {len(ks)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Metric {ks!r} must be numeric, got {type(v).__name__}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Metric {ks!r} must be finite, got {v!r}")
        out[ks] = fv
    return out


class Run:
    """Active experiment run context manager."""

    def __init__(
        self,
        *,
        sink: RunSink,
        project: str,
        name: str,
        params: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        inputs: list[dict[str, Any]] | None = None,
        capture_code: bool = True,
        telemetry: bool = False,
        telemetry_interval_s: float = 2.0,
    ) -> None:
        self._sink, self.project, self.name = sink, project, name
        self._step, self._summary, self._finished, self._closed = 0, {}, False, False
        self._telemetry: SystemTelemetrySampler | None = None

        now = utc_now()
        self.id = self._sink.start_run(
            {
                "id": new_id("run"),
                "project": project,
                "project_id": project,
                "name": name,
                "mode": "tracked",
                "status": "running",
                "params": dict(params or {}),
                "tags": list(tags or []),
                "notes": "",
                "inputs": list(inputs or []),
                "outputs": [],
                "code": capture_code_ref() if capture_code else None,
                "environment": {"python": platform.python_version(), "plugins": {}},
                "summary": {},
                "failure": None,
                "created_at": now,
                "started_at": now,
                "ended_at": None,
            }
        )
        if telemetry:
            self._telemetry = SystemTelemetrySampler(lambda sample, step: self.log(sample, step=step), interval_s=telemetry_interval_s)
            self._telemetry.start()

    def log(self, metrics: dict[str, int | float], step: int | None = None) -> None:
        clean = _validate_finite_metrics(metrics)
        if not clean:
            return
        if step is None:
            step_val, self._step = self._step, self._step + 1
        else:
            step_val = int(step)
            if step_val < 0:
                raise ValueError(f"step must be >= 0, got {step_val}")
            self._step = max(self._step, step_val + 1)
        now = utc_now()
        self._sink.log_metrics(self.id, [{"key": k, "step": step_val, "value": v, "t": now} for k, v in clean.items()])

    def event(self, message: str, level: str = "info", **data: Any) -> None:
        if level not in ("debug", "info", "warn", "error"):
            raise ValueError(f"Invalid event level: {level!r}")
        msg = str(message)
        if not msg:
            raise ValueError("Event message must be a non-empty string")
        self._sink.log_events(self.id, [{"level": level, "message": msg[:8192], "data": data, "t": utc_now()}])

    def summary(self, metrics: dict[str, int | float]) -> None:
        clean = _validate_finite_metrics(metrics)
        if not clean:
            return
        self._summary.update(clean)
        self._sink.set_summary(self.id, dict(self._summary))

    def log_artifact(
        self,
        path: str | Path,
        *,
        role: str = "output",
        kind: str = "core.file",
        name: str | None = None,
        sensitivity: str = "internal",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = Path(path)
        digest, size_bytes, manifest = digest_path(p)
        artifact = {
            "id": new_id("art"),
            "project_id": self.project,
            "kind": kind,
            "name": _sanitize_artifact_name(name or p.name),
            "digest": digest,
            "size_bytes": size_bytes,
            "sensitivity": sensitivity,
            "metadata": dict(metadata or {}),
            "manifest": manifest,
            "created_at": utc_now(),
        }
        return self._sink.attach_artifact(self.id, role=role, artifact=artifact, local_path=p)

    def flush(self) -> None:
        self._sink.flush()

    def finish(self, status: str = "succeeded", *, failure: dict[str, Any] | None = None) -> None:
        if self._finished:
            return
        self._stop_telemetry()
        self._finished = True
        self._sink.finish_run(self.id, status=status, summary=dict(self._summary), ended_at=utc_now(), failure=failure)

    def close(self) -> None:
        if self._closed:
            return
        self._stop_telemetry()
        self._closed = True
        self._sink.close()

    def _stop_telemetry(self) -> None:
        if self._telemetry is not None:
            self._telemetry.stop()
            self._telemetry = None

    def __enter__(self) -> Run:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        status, failure = "succeeded", None
        if exc_type is not None:
            is_cancel = issubclass(exc_type, KeyboardInterrupt)
            status = "cancelled" if is_cancel else "failed"
            failure = {"kind": "cancelled" if is_cancel else "unknown", "message": f"{exc_type.__name__}: {exc_val}"[:4096]}
        try:
            self._stop_telemetry()
            for label, op in (("flush", self.flush), ("finish", lambda: self.finish(status=status, failure=failure))):
                try:
                    op()
                except Exception as err:
                    logger.warning("torq %s failed on exit: %s", label, err)
        finally:
            try:
                self.close()
            except Exception as err:
                logger.warning("torq close failed on exit: %s", err)
        return False


def start_run(
    project: str,
    name: str,
    *,
    mode: str = "auto",
    local_dir: str | Path = ".torq",
    server_url: str | None = None,
    api_key: str | None = None,
    params: dict[str, Any] | None = None,
    tags: list[str] | None = None,
    inputs: list[dict[str, Any]] | None = None,
    capture_code: bool = True,
    telemetry: bool = False,
    telemetry_interval_s: float = 2.0,
    sink: RunSink | None = None,
) -> Run:
    """Start a tracked Torq run in ``local``, ``cloud``, ``hybrid``, or ``auto`` mode."""
    resolved_url = server_url or os.environ.get("TORQ_SERVER_URL")
    resolved_key = api_key or os.environ.get("TORQ_API_KEY")

    if sink is None:
        effective = ("cloud" if resolved_url else "local") if mode == "auto" else mode
        if effective == "local":
            sink = LocalSink(local_dir)
        elif effective == "cloud":
            if not resolved_url:
                raise ValueError("cloud mode requires server_url or TORQ_SERVER_URL")
            sink = CloudSink(resolved_url, api_key=resolved_key)
        elif effective == "hybrid":
            if not resolved_url:
                raise ValueError("hybrid mode requires server_url or TORQ_SERVER_URL")
            sink = HybridSink(local_dir=local_dir, server_url=resolved_url, api_key=resolved_key)
        else:
            raise ValueError(f"Unsupported run mode: {mode!r}")

    return Run(
        sink=sink,
        project=project,
        name=name,
        params=params,
        tags=tags,
        inputs=inputs,
        capture_code=capture_code,
        telemetry=telemetry,
        telemetry_interval_s=telemetry_interval_s,
    )
