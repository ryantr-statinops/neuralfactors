# ML & Quantitative Pipeline Rules

Adapted for NeuralFactor (`src/neuralfactor/`). ML code is ordinary engineering: typed boundaries, pure feature functions, causal splits, and reproducible benchmarks.

---

## Layout Mapping

- `data/loader.py`: Load and validate raw OHLCV/macro data (`MultiIndex ["date", "ticker"]`), compute forward log-returns.
- `data/splitter.py`: `PurgedGroupTimeSeriesSplit` enforcing `purge_days >= horizon_days` + `embargo_days`.
- `data/dataset.py`: Convert aligned pandas panels into cross-sectional PyTorch tensors `(x_t, z_t, y_t, mask_t)`.
- `factors/`: Pure causal functions (`[t - W, t]`); no file I/O or wall-clock calls.
- `models/`: Pure `nn.Module` layers (`dcn.py`, `film.py`, `net.py`) and differentiable ranking losses (`losses.py`).
- `engine/`: Cross-sectional scoring (`ranking.py`) and 2nd-order gradient attribution (`discovery.py`).
- `backtest/`: Cost-penalized QP (`portfolio.py`) and net-of-cost metrics (`metrics.py`).

Notebooks (`notebooks/`) are for exploration only; reusable logic belongs in `src/neuralfactor/` with tests.

---

## Core Discipline

1. **No Leakage, No Look-Ahead:**
   - Features at timestamp $t$ use only observations `<= t` (backward-looking rolling windows `[t-W, t]`).
   - Cross-sectional z-score normalization runs strictly within each timestamp $t$.
   - Never use K-fold or random shuffling on time-series panels.
2. **Reproducibility:**
   - All hyperparameters live in `configs/*.yaml`.
   - Set deterministic seeds (`random`, `numpy`, `torch`) from `training.seed` (`42`).
3. **Evaluate Net of Costs:**
   - Always benchmark against `A0` (OLS/Ridge) and `A1` (MLP) on identical purged walk-forward folds.
   - Report OOS IC, Rank IC, Net Sharpe, Turnover, Max Drawdown, and Breakeven Cost (`docs/plan/experiment_matrix.md`).
4. **Second-Order Differentiability:**
   - Use smooth activations (`GELU` in `configs/model.yaml`) and `create_graph=True` when extracting Hessian/2nd-order interactions in `discovery.py`.
