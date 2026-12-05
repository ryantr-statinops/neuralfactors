# Developer Guide (`docs/dev/`)

Engineering documentation, technical contracts, and operational runbooks for implementing and maintaining NeuralFactor.

---

## Navigation

| Section | Directory | Purpose |
|---|---|---|
| **Architecture** | [architecture/](architecture/README.md) | Package dependency DAG and end-to-end execution flow |
| **Contracts** | [contracts/](contracts/README.md) | Data schemas, tensor shape/device conventions, and YAML config mapping |
| **Runbooks** | [runbooks/](runbooks/README.md) | Environment setup (`uv` / Docker), leakage testing, numerical debugging, and MLflow/viz |

---

## Quick Dev Checklist

1. **Environment:** Sync dependencies with `uv sync --extra dev --extra api` (or use `docker compose run --rm dev`).
2. **Layer Boundary:** Keep `src/poc/` independent of `src/application/`; enforce via `test_architecture_boundaries.py`. See [src/README.md](../../src/README.md) and [tests/README.md](../../tests/README.md).
3. **Causality First:** Every feature and macro context variable must use backward-looking windows `[t-W, t]`. See [testing_and_leakage_guards.md](runbooks/testing_and_leakage_guards.md).
4. **Config-Driven:** Load parameters from `configs/*.yaml`; do not hardcode universe tickers, lookbacks, or cost tiers.
5. **Shape Comments:** Annotate PyTorch tensors with explicit dimensions (e.g., `# [N, K]`, `# [B, N, K]`, `# [B, M]`).
6. **Pre-Commit Checks:** Run `uv run black --check .`, `uv run ruff check .`, and `uv run pytest` before committing.

---

## Related Documentation

- **Mathematical Specs:** [docs/spec/README.md](../spec/README.md)
- **Execution & Milestones:** [docs/plan/README.md](../plan/README.md)
- **Agent Governance:** [AGENTS.md](../../AGENTS.md)
