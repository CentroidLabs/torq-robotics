"""Optional robotics and ML framework integrations (zero mandatory deps)."""

from torq_robotics.integrations.hf import TorqTrainerCallback
from torq_robotics.integrations.lerobot import inspect_lerobot_dataset
from torq_robotics.integrations.mcap import MCAP_MAGIC, classify_schema, inspect_mcap

__all__ = [
    "MCAP_MAGIC",
    "TorqTrainerCallback",
    "classify_schema",
    "inspect_lerobot_dataset",
    "inspect_mcap",
]
