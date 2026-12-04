# ADR-0004: Optional MLflow Experiment Tracking & Matplotlib Visualization

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

NeuralFactor runs multi-fold purged walk-forward ablations (`A0`–`A4` across transaction-cost tiers) and produces stage-specific quantitative diagnostics (split timelines, FiLM $\gamma/\beta$ distributions, 2nd-order DCN interaction heatmaps, and net-of-cost tearsheets). Relying solely on console summary metrics makes regime collapse, fold instability, and turnover erosion difficult to diagnose. At the same time, [ADR-0003](0003_no_unrequested_deps.md) prohibits bloating the core runtime footprint or CI.

## Decision

1. **Optional `tracking` extra:** Add `mlflow>=2.16.0` under `[project.optional-dependencies].tracking` in `pyproject.toml` rather than core `dependencies`. Core training/backtest modules must function without MLflow installed via a `NullLogger` fallback when `tracking.enabled: false` or when `mlflow` is absent.
2. **Local SQLite + artifact store:** Default to local tracking (`sqlite:///experiments/mlflow.db` and `experiments/mlartifacts`) under the gitignored `experiments/` directory—no external cloud tracking server required.
3. **Pure `matplotlib` visualization layer:** Implement stage-level plotting in `src/neuralfactor/viz/` using `matplotlib` (already in the `dev` extra), returning `matplotlib.figure.Figure` objects that can be unit-tested independently and logged to MLflow via `mlflow.log_figure`.

## Consequences

- **Positive:** Full experiment reproducibility (`configs/*.yaml`, git hash, fold metrics, and stage figures) via a local MLflow UI without slowing core installs or CI.
- **Negative:** Users wanting the MLflow UI must install the optional extra (`uv sync --extra dev --extra tracking`) or run the `mlflow` service in `docker-compose.yml`.
