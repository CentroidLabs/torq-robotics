# `torq-robotics`

Zero-dependency Python SDK for logging robotics & AI experiments **locally**, directly to the **Torq web app**, or in **offline-first hybrid mode** — with content-addressed artifact storage, safe MCAP & LeRobot metadata inspection, HuggingFace Trainer callback support, and zero-loss async batching.

## Install

```bash
pip install torq-robotics
# Optional MCAP deep message inspection:
pip install "torq-robotics[mcap]"
```

## Quick Start

```python
import torq_robotics as torq

with torq.start_run(
    project="manipulation",
    name="act-pick-place-v1",
    mode="hybrid",          # "local" | "cloud" | "hybrid"
    local_dir=".torq",
    server_url="http://localhost:8000",
    params={"lr": 1e-4, "chunk_size": 50},
    tags=["so100", "act"],
) as run:
    for step in range(100):
        run.log({"loss": 1.0 / (step + 1), "success_rate": step / 100.0}, step=step)
    run.event("Checkpoint saved", level="info")
    run.log_artifact(
        "./episode_000.mcap",
        role="rollout",
        kind="robotics.mcap",
        name="episode-000",
    )
    run.summary({"final_success_rate": 0.92})
```

### Offline Sync

```python
from torq_robotics import sync_local_runs

report = sync_local_runs(
    ".torq",
    server_url="http://localhost:8000",
    api_key="...",
)
```

### Integrations

- **MCAP**: `from torq_robotics.integrations import inspect_mcap, classify_schema`
- **LeRobot**: `from torq_robotics.integrations import inspect_lerobot_dataset`
- **HuggingFace Trainer**: `from torq_robotics.integrations import TorqTrainerCallback`

See the [GitHub repository](https://github.com/CentroidLabs/torq-robotics) for full documentation and the companion TypeScript SDK (`@torq-robotics/sdk`).
