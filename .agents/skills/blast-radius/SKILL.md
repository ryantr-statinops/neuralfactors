---
name: blast-radius
description: "Find what a change could break elsewhere before it ships, beyond the diff, and prove why it is safe by running tests or contract checks. Use for changes to shared code, configs/*.yaml, data schemas, or tensor contracts."
metadata:
  source: adapted from kimnt93/swe-skills (blast-radius)
  group: process
---

# Blast Radius

Reading a diff shows what changed; blast-radius analysis shows what else in the repository depends on it.

1. **Read the Change:** Spot subtle shifts—changed defaults in `configs/*.yaml`, renamed columns in `data/loader.py`, altered tensor shapes `# [B, N, K]` in `models/`, or modified split parameters (`purge_days`, `embargo_days`).
2. **Find the Safety Invariant:** Identify the concrete reason the change is safe (e.g., "only `technical.py` reads `momentum_12_1`", "`test_configs.py` validates this key").
3. **Trace Downstream Consumers Across the DAG (`docs/dev/architecture/module_dependency_graph.md`):**
   - `configs/*.yaml` -> `tests/test_configs.py`, `data/`, `factors/`, `models/`, `backtest/`
   - `data/` schemas & splits -> `factors/`, `data/dataset.py`, `tests/`
   - `models/` signatures & masks -> `engine/discovery.py`, `engine/ranking.py`, `train.py`
   - `engine/` outputs -> `backtest/portfolio.py`, `backtest/metrics.py`
4. **Check Causality & Leakage Impact:** Could the change introduce look-ahead bias, cross-sectional leakage across timestamps, or break `purge_days >= horizon_days`?
5. **Prove With Runnable Checks:** Run `uv run pytest`, `uv run ruff check .`, `uv run black --check .` (and any targeted contract/leakage test) and report the observed output.
