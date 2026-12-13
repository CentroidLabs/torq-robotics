# `@torq-robotics/sdk`

Zero-dependency TypeScript/Node.js SDK and `torq` CLI for logging robotics & AI experiments locally, to the Torq web app, or in offline-first hybrid mode.

## Install

```bash
npm install @torq-robotics/sdk
```

## Quick Start

```ts
import { withRun, syncLocalRuns } from '@torq-robotics/sdk';

await withRun(
  {
    project: 'manipulation',
    name: 'act-pick-place-v1',
    mode: 'local', // 'local' | 'cloud' | 'hybrid'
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

// Push unsynced local runs to a Torq server later
await syncLocalRuns('.torq', {
  serverUrl: process.env.TORQ_URL ?? 'http://localhost:8000',
  apiKey: process.env.TORQ_API_KEY,
});
```

## CLI

```bash
torq runs --dir .torq
torq sync --dir .torq --url http://localhost:8000 --api-key "$TORQ_API_KEY"
torq inspect ./episode_000.mcap --json
```

See the [repository README](https://github.com/CentroidLabs/torq-robotics) for full documentation.
