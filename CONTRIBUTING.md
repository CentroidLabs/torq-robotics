# Contributing to `torq-robotics`

Thanks for your interest in contributing to Torq Robotics! This repository holds both the Python (`python/`) and TypeScript (`ts/`) open SDKs.

## Python SDK (`python/`)

```bash
cd python
uv sync --dev
uv run ruff check src tests
uv run pytest -v
```

## TypeScript SDK (`ts/`)

```bash
cd ts
pnpm install
pnpm typecheck
pnpm build
pnpm test
```

## Guidelines

- Keep **zero runtime dependencies** in both `torq-robotics` (Python) and `@torq-robotics/sdk` (TypeScript). Optional integrations (like `mcap`) stay behind optional extras or dynamic imports.
- Preserve **byte-for-byte canonical manifest & digest parity** between Python and TypeScript.
- Ensure `ruff check`, `pytest`, `pnpm typecheck`, `pnpm build`, and `pnpm test` all pass before opening a PR.
