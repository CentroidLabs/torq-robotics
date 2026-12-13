"""MCAP robotics recording validation and metadata inspection."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("torq_robotics.mcap")

MCAP_MAGIC = b"\x89MCAP0\r\n"

_SCHEMA_MODALITIES: dict[str, str] = {
    "image": "camera",
    "compressedimage": "camera",
    "rawimage": "camera",
    "camerainfo": "camera",
    "pointcloud2": "lidar",
    "pointcloud": "lidar",
    "laserscan": "lidar",
    "twiststamped": "action",
    "twist": "action",
    "jointtrajectory": "action",
    "jointtrajectorypoint": "action",
    "ackermanndrive": "action",
    "ackermanndrivestamped": "action",
    "jointstate": "state",
    "odometry": "state",
    "posestamped": "state",
    "tfmessage": "state",
    "imu": "imu",
}


def classify_schema(schema_name: str, topic: str = "") -> str:
    """Classify a ROS 2 / Foxglove schema name (and optional topic) into a modality."""
    leaf = schema_name.strip().replace("/", ".").split(".")[-1].lower() if schema_name else ""
    if leaf in _SCHEMA_MODALITIES:
        return _SCHEMA_MODALITIES[leaf]
    low_topic = topic.lower()
    if any(tok in low_topic for tok in ("image", "camera", "cam", "rgb", "depth")):
        return "camera"
    if any(tok in low_topic for tok in ("cmd_vel", "action", "cmd", "control")):
        return "action"
    if any(tok in low_topic for tok in ("joint", "odom", "state", "pose")):
        return "state"
    if "imu" in low_topic:
        return "imu"
    if any(tok in low_topic for tok in ("lidar", "scan", "pointcloud", "velodyne")):
        return "lidar"
    return "other"


def inspect_mcap(path: str | Path) -> dict[str, Any]:
    """Validate MCAP magic bytes and extract topic/modality/rate metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"MCAP file not found: {p}")
    with p.open("rb") as fh:
        header = fh.read(len(MCAP_MAGIC))
    if header != MCAP_MAGIC:
        raise ValueError(f"Invalid MCAP magic header in {p}: expected {MCAP_MAGIC!r}")

    meta: dict[str, Any] = {
        "size_bytes": p.stat().st_size,
        "duration_s": None,
        "message_count": 0,
        "topics": [],
        "camera_topics": [],
        "action_topics": [],
        "indexed": False,
    }

    try:
        from mcap.reader import make_reader  # type: ignore[import-not-found]
    except ImportError:
        logger.debug("Optional 'mcap' package not installed; returning header-validated metadata")
        return meta

    try:
        with p.open("rb") as fh:
            reader = make_reader(fh)
            summary = reader.get_summary()
            if summary is not None and summary.statistics is not None:
                stats = summary.statistics
                dur_ns = max(0, int(stats.message_end_time) - int(stats.message_start_time))
                duration_s = round(dur_ns / 1e9, 4) if stats.message_count else 0.0
                counts = dict(stats.channel_message_counts)
                topics: list[dict[str, Any]] = []
                for ch_id, ch in summary.channels.items():
                    schema = summary.schemas.get(ch.schema_id)
                    schema_name = schema.name if schema is not None else ""
                    cnt = int(counts.get(ch_id, 0))
                    modality = classify_schema(schema_name, ch.topic)
                    hz = round(cnt / duration_s, 2) if duration_s > 0 and cnt > 0 else None
                    topics.append(
                        {
                            "topic": ch.topic,
                            "schema_name": schema_name,
                            "modality": modality,
                            "message_count": cnt,
                            "hz": hz,
                        }
                    )
                meta["indexed"] = True
                meta["duration_s"] = duration_s
                meta["message_count"] = int(stats.message_count)
                meta["topics"] = sorted(topics, key=lambda t: t["topic"])
            else:
                # Streaming / unindexed MCAP fallback: single pass over messages
                per_topic: dict[str, dict[str, Any]] = {}
                min_t: int | None = None
                max_t: int | None = None
                total = 0
                for schema, channel, message in reader.iter_messages():
                    total += 1
                    lt = int(message.log_time)
                    min_t = lt if min_t is None else min(min_t, lt)
                    max_t = lt if max_t is None else max(max_t, lt)
                    row = per_topic.get(channel.topic)
                    if row is None:
                        sname = schema.name if schema is not None else ""
                        row = {
                            "topic": channel.topic,
                            "schema_name": sname,
                            "modality": classify_schema(sname, channel.topic),
                            "message_count": 0,
                            "hz": None,
                        }
                        per_topic[channel.topic] = row
                    row["message_count"] += 1
                duration_s = round((max_t - min_t) / 1e9, 4) if min_t is not None and max_t is not None else 0.0
                for row in per_topic.values():
                    if duration_s > 0 and row["message_count"] > 0:
                        row["hz"] = round(row["message_count"] / duration_s, 2)
                meta["duration_s"] = duration_s
                meta["message_count"] = total
                meta["topics"] = sorted(per_topic.values(), key=lambda t: t["topic"])
    except Exception as exc:
        logger.warning("Failed to parse MCAP payload for %s: %s", p, exc)
        meta["parse_error"] = str(exc)

    meta["camera_topics"] = [t["topic"] for t in meta["topics"] if t["modality"] == "camera"]
    meta["action_topics"] = [t["topic"] for t in meta["topics"] if t["modality"] == "action"]
    return meta
