# Milestone 4: Portfolio Engine & Full OOS Ablations (Weeks 5–6)

**Goal:** Convert cross-sectional alpha scores into net-of-cost portfolios via convex QP and complete comparative ablations (`A0`–`A4`).

---

## Tasks

- [x] **M4.1 Portfolio Optimizer (`src/poc/backtest/portfolio.py`):**
  - Implement turnover- and cost-penalized QP (`risk_aversion: 1.0`, `turnover_penalty: 0.5`, `dollar_neutral: true`, `max_position: 0.20`, `max_leverage: 1.0`).
- [x] **M4.2 Performance Metrics (`src/poc/backtest/metrics.py`):**
  - Compute net-of-cost `sharpe`, `rank_ic`, `turnover`, `max_drawdown`, and `breakeven_cost`.
- [x] **M4.3 Entrypoints (`src/application/cli/main.py`, `src/poc/evaluation/{trainer,evaluator}.py`):**
  - Wire unified `neuralfactor` CLI (`train`, `evaluate`, `predict`, `report`) reading `configs/*.yaml` with deterministic `seed: 42`.
- [ ] **M4.4 Ablation Study (`A0`–`A4` on Real Market Panel):**
  - Run full walk-forward backtests across cost tiers (`0`, `10`, `22` bps) on empirical ETF data.
  - Execute Interpretability Pruning Gate (`A3` vs `A4`).
- [x] **M4.5 Backtest Tearsheet & MLflow Ablation (`src/poc/viz/backtest.py`):**
  - Plot net-of-cost equity curves, underwater drawdowns, cost-sensitivity / breakeven curves, and portfolio weight/turnover heatmaps.
  - Log full `A0`–`A4` comparison metrics and tearsheet figures to MLflow parent runs.

---

## Go/No-Go Gate (M4)

1. QP solver strictly satisfies dollar neutrality ($|\sum w_i| \le 10^{-6}$) and position limits on every rebalance date.
2. Full ablation table (`A0`–`A4`) recorded in `docs/plan/research_log/` with net-of-cost metrics and breakeven cost.
3. Decision documented on whether residual MLP (`A4`) is retained or pruned (`A3`).
