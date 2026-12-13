<p align="center">
  <img src="git-cover-img.svg" alt="torq-robotics" width="100%">
</p>

<p align="center">
  <a href="https://github.com/CentroidLabs/torq-robotics/actions/workflows/ci.yml"><img src="https://github.com/CentroidLabs/torq-robotics/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/node-20%2B-brightgreen" alt="Node 20+">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/CentroidLabs/torq-robotics" alt="License"></a>
</p>

---

# `torq-robotics`

Open-source MIT SDK (Python + TypeScript) for logging robotics & AI experiments **locally**, directly to the **Torq web app**, or in **offline-first hybrid mode** — with zero runtime dependencies, content-addressed artifact storage, safe MCAP & LeRobot metadata inspection, and zero-loss async batching.

## Modes

| Mode | Behavior | Ideal For |
| --- | --- | --- |
| `local` | Writes atomically to `.torq/runs/<id>/` + content-addressed `.torq/cas/`. Zero network, zero server. | Robots, air-gapped labs, laptops |
| `cloud` | Streams non-blocking batched metrics, events, and artifact metadata directly to Torq API `/v1/*` with retry & re-queue. | GPU clusters, managed training |
| `hybrid` | Writes durably to local disk first, then asynchronously replicates to Torq API (degrades gracefully offline). | Field robots & intermittent Wi-Fi |

---

## Python SDK (`torq-robotics`)

Zero runtime dependencies (`pip install torq-robotics`):

```python
import torq_robotics as torq

# Local (offline), cloud, or hybrid mode:
with torq.start_run(
    project="manipulation",
    name="act-pick-place-v1",
    mode="hybrid",          # "local" | "cloud" | "hybrid"
    local_dir=".torq",
    server_url="http://localhost:8000",
    params={"lr": 1e-4, "chunk_size": 50},
) as run:
    for step in range(100):
        run.log({"loss": 1.0 / (step + 1), "success_rate": step / 100.0}, step=step)
    run.event("Checkpoint saved", level="info")
    run.log_artifact("./episode_000.mcap", role="rollout", kind="robotics.mcap", name="episode-000")
    run.summary({"final_success_rate": 0.92})
```

Optional extras: `pip install "torq-robotics[mcap]"` for deep MCAP message inspection. Built-in integrations live in `torq_robotics.integrations` (MCAP, LeRobot, HuggingFace Trainer).

---

## TypeScript SDK (`@torq-robotics/sdk`)

Zero runtime dependencies (`npm install @torq-robotics/sdk`):

```ts
import { withRun } from '@torq-robotics/sdk';

// 1. Local mode (100% offline)
await withRun(
  {
    project: 'manipulation',
    name: 'act-pick-place-v1',
    mode: 'local',
    localDir: '.torq',
    params: { lr: 1e-4, chunk_size: 50 },
    tags: ['so100', 'act'],
    telemetry: true,
  },
  async (run) => {
    for (let step = 0; step < 100; step++) {
      run.log({ loss: 1 / (step + 1), success_rate: step / 100 }, step);
    }
    run.event('Evaluation complete', 'info', { episodes: 20 });
    await run.logArtifact('./episode_000.mcap', {
      role: 'rollout',
      kind: 'robotics.mcap',
      name: 'episode-000',
    });
    await run.summary({ final_success_rate: 0.92 });
  },
);
```

### Cloud & Hybrid Modes (TypeScript)

```ts
import { startRun, syncLocalRuns } from '@torq-robotics/sdk';

// Cloud mode
const cloudRun = await startRun({
  project: 'manipulation',
  name: 'policy-train-gpu',
  mode: 'cloud',
  serverUrl: process.env.TORQ_URL ?? 'http://localhost:8000',
  apiKey: process.env.TORQ_API_KEY,
});
cloudRun.log({ loss: 0.14 }, 1);
await cloudRun.finish({ status: 'succeeded', summary: { loss: 0.14 } });

// Offline-first hybrid mode
const robotRun = await startRun({
  project: 'field-trials',
  name: 'warehouse-nav-04',
  mode: 'hybrid',
  localDir: '.torq',
  serverUrl: 'https://torq.example.com',
  apiKey: process.env.TORQ_API_KEY,
});
robotRun.log({ 'ctrl/tracking_err_m': 0.018 }, 0);
await robotRun.finish();

// Later, sync any offline local runs to Torq:
const report = await syncLocalRuns('.torq', {
  serverUrl: 'http://localhost:8000',
  apiKey: process.env.TORQ_API_KEY,
});
```

---

## CLI

```bash
# List local runs stored under .torq/runs
torq runs --dir .torq

# Push unsynced local runs to the Torq web app (idempotent via .synced.json)
torq sync --dir .torq --url http://localhost:8000 --api-key "$TORQ_API_KEY"

# Inspect MCAP recordings, LeRobot datasets, or arbitrary artifacts + SHA-256 digest
torq inspect ./episode_000.mcap --json
torq inspect ./lerobot_dataset/ --json
```

## Repository Layout

```text
python/   torq-robotics       Zero-dependency Python SDK + MCAP/LeRobot/HF integrations
ts/       @torq-robotics/sdk  Zero-dependency TypeScript/Node SDK + `torq` CLI
```

*(The earlier v0.1.0a1 Python data-curation prototype is archived on the `legacy-v0.1` branch and `v0.1.0-legacy` tag.)*

## Security & Reliability Guarantees

- **Byte-for-byte cross-language digests**: Content-addressed manifests match across TypeScript, Python, and the Torq server.
- **Symlink & path-traversal hardening**: Rejects out-of-root symlinks, detects `(dev, ino)` symlink cycles, validates every digest against `^sha256:[0-9a-f]{64}$`, and enforces strict root containment.
- **Zero-loss buffered streaming**: Bounded in-memory queue with exponential backoff retries and re-queue on transient 429/5xx/network failures.
- **Credential scrubbing**: Automatically strips embedded credentials from git remote URLs (`https://user:token@host` -> `https://host`) before recording code provenance.

## License

MIT — see [LICENSE](./LICENSE).
