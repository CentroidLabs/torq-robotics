"""Lightweight, cross-platform system & GPU telemetry sampling."""

from __future__ import annotations

import atexit
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]

_nvml_lock = threading.Lock()
_nvml_mod: Any = None
_nvml_state = "uninit"  # "uninit" | "ready" | "unavailable"


def _shutdown_nvml(mod: Any) -> None:
    try:
        mod.nvmlShutdown()
    except Exception:
        pass


def _get_nvml() -> Any:
    """Lazy-initialize ``pynvml`` at most once per process with atexit cleanup."""
    global _nvml_mod, _nvml_state
    if _nvml_state == "ready":
        return _nvml_mod
    if _nvml_state == "unavailable":
        return None
    with _nvml_lock:
        if _nvml_state == "ready":
            return _nvml_mod
        if _nvml_state == "unavailable":
            return None
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            atexit.register(_shutdown_nvml, pynvml)
            _nvml_mod = pynvml
            _nvml_state = "ready"
            return pynvml
        except Exception:
            _nvml_state = "unavailable"
            return None


def _current_rss_mb() -> float | None:
    """Return current RSS on Linux via ``/proc/self/status`` or fall back to ``ru_maxrss``."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
        except (OSError, ValueError):
            pass

    if resource is not None:
        try:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
            return round(mb, 2)
        except Exception:
            pass
    return None


def sample_system_metrics() -> dict[str, float]:
    """Capture CPU load (clamped 0-100%), process RSS MB, and optional NVML GPU stats."""
    metrics: dict[str, float] = {}

    if hasattr(os, "getloadavg"):
        try:
            load1 = os.getloadavg()[0]
            cpus = max(1, os.cpu_count() or 1)
            pct = min(100.0, max(0.0, (load1 / cpus) * 100.0))
            metrics["sys/cpu_load_pct"] = round(pct, 2)
        except OSError:
            pass

    rss_mb = _current_rss_mb()
    if rss_mb is not None:
        metrics["sys/rss_mb"] = rss_mb

    nvml = _get_nvml()
    if nvml is not None:
        try:
            for idx in range(nvml.nvmlDeviceGetCount()):
                handle = nvml.nvmlDeviceGetHandleByIndex(idx)
                util = nvml.nvmlDeviceGetUtilizationRates(handle)
                mem = nvml.nvmlDeviceGetMemoryInfo(handle)
                metrics[f"sys/gpu{idx}_util_pct"] = float(util.gpu)
                metrics[f"sys/gpu{idx}_mem_mb"] = round(mem.used / (1024.0 * 1024.0), 2)
        except Exception:
            pass

    return metrics


class SystemTelemetrySampler:
    """Daemon thread periodically emitting system telemetry metrics."""

    def __init__(
        self,
        emit: Callable[[dict[str, float], int], None],
        interval_s: float = 2.0,
    ) -> None:
        self._emit = emit
        self._interval_s = max(0.1, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._step = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="torq-telemetry", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            sample = sample_system_metrics()
            if sample:
                try:
                    self._emit(sample, self._step)
                except Exception:
                    pass
                self._step += 1
            self._stop.wait(self._interval_s)
