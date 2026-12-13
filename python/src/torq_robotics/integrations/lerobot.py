"""Single-pass LeRobot dataset metadata inspector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _feature_dim(feat: dict[str, Any] | None) -> int | None:
    if not isinstance(feat, dict):
        return None
    shape = feat.get("shape")
    if isinstance(shape, list) and shape and isinstance(shape[0], int):
        return int(shape[0])
    names = feat.get("names")
    if isinstance(names, list) and names:
        return len(names)
    return None


def inspect_lerobot_dataset(path: str | Path) -> dict[str, Any]:
    """Inspect a LeRobot dataset directory in a single pass via ``meta/info.json``."""
    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory not found: {root}")
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot metadata file: {info_path}")
    data_dir = root / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing LeRobot data directory: {data_dir}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    if not isinstance(info, dict):
        raise ValueError(f"Invalid meta/info.json structure in {root}")

    features = info.get("features") if isinstance(info.get("features"), dict) else {}
    camera_streams: list[dict[str, Any]] = []
    cameras: list[str] = []
    action_dim: int | None = None
    state_dim: int | None = None

    for key, feat in features.items():
        if not isinstance(feat, dict):
            continue
        dtype = str(feat.get("dtype", ""))
        if dtype in ("video", "image") or key.startswith("observation.images.") or key == "observation.image":
            shape = feat.get("shape") if isinstance(feat.get("shape"), list) else []
            camera_streams.append({"key": key, "dtype": dtype, "shape": shape})
            cameras.append(key)
        elif key == "action":
            action_dim = _feature_dim(feat)
        elif key == "observation.state":
            state_dim = _feature_dim(feat)

    return {
        "codebase_version": info.get("codebase_version"),
        "robot_type": info.get("robot_type"),
        "fps": info.get("fps"),
        "total_episodes": info.get("total_episodes", 0),
        "total_frames": info.get("total_frames", 0),
        "action_dim": action_dim,
        "state_dim": state_dim,
        "cameras": cameras,
        "camera_streams": camera_streams,
    }
