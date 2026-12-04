# MLflow Tracking & Visualization Runbook

Guide for running local experiment tracking (`configs/tracking.yaml`), launching the MLflow UI, and working with stage-level diagnostic plots (`src/neuralfactor/viz/`).

---

## 1. Installation & Fallback Behavior

- **With MLflow UI (`uv`):**
  ```bash
  uv sync --extra dev --extra tracking
  ```
- **Without MLflow (Core / CI default):**
  If `mlflow` is not installed or `tracking.enabled: false` in `configs/tracking.yaml`, `build_logger()` automatically falls back to `NullLogger` (no-op). Core training and pytest suites never require MLflow.

---

## 2. Launching the Local MLflow UI

- **Local (`uv`):**
  ```bash
  mkdir -p experiments
  uv run --extra tracking mlflow ui \
    --backend-store-uri sqlite:///experiments/mlflow.db \
    --default-artifact-root ./experiments/mlartifacts \
    --host 127.0.0.1 --port 5000
  ```
- **Docker Compose:**
  ```bash
  docker compose up mlflow
  ```
  Then open `http://localhost:5000`. All tracking files remain inside `experiments/` (gitignored).

---

## 3. Run Hierarchy & Logged Artifacts

| Level | Run Name Example | Logged Contents |
|---|---|---|
| **Parent Run** | `A3_dcn_film` | Full `configs/*.yaml` params, git SHA, OOS aggregate metrics (`net_sharpe`, `rank_ic`, `turnover`, `max_drawdown`, `breakeven_cost`), ablation equity/cost figures |
| **Nested Child Run** | `fold_00`, `fold_01`, ... | Epoch curves (`train_loss`, `val_loss`, `val_rank_ic`), FiLM $\gamma/\beta$ distributions, fold-level DCN interaction heatmaps |

---

## 4. Stage Visualization Modules (`src/neuralfactor/viz/`)

1. **`viz/data.py` (M1):** Purged walk-forward split timeline, factor missingness/z-score distributions, correlation heatmap.
2. **`viz/training.py` (M2):** Learning curves, macro context $Z_t$ series, FiLM $\gamma(Z_t)$ and $\beta(Z_t)$ regime boxplots.
3. **`viz/interactions.py` (M3):** 2nd-order DCN interaction heatmaps (overall and per-regime), rolling/cumulative OOS Rank IC, quantile spread.
4. **`viz/backtest.py` (M4):** Net-of-cost equity & drawdown curves (`A0`–`A4`), cost sensitivity & breakeven plot, portfolio weights & turnover heatmap.
