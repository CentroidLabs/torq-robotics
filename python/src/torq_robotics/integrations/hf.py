"""Duck-typed HuggingFace Trainer callback (zero transformers import required)."""

from __future__ import annotations

import math
from typing import Any


def _numeric_only(mapping: dict[str, Any] | None) -> dict[str, float]:
    if not mapping:
        return {}
    out: dict[str, float] = {}
    for k, v in mapping.items():
        if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[str(k)] = float(v)
    return out


class TorqTrainerCallback:
    """Drop-in ``transformers.TrainerCallback`` compatible logger for a Torq ``Run``."""

    def __init__(self, run: Any) -> None:
        self.run = run

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        metrics = _numeric_only(logs)
        if metrics:
            self.run.log(metrics, step=int(getattr(state, "global_step", 0)))

    def on_evaluate(self, args: Any, state: Any, control: Any, metrics: dict[str, Any] | None = None, **kwargs: Any) -> None:
        clean = _numeric_only(metrics)
        if clean:
            self.run.log(clean, step=int(getattr(state, "global_step", 0)))
            self.run.summary(clean)

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.run.flush()
