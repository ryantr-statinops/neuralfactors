# Experiment Report: `<ID> - <Short Title>`

- **Date:** `YYYY-MM-DD`
- **Git SHA:** `<commit-hash>`
- **MLflow Run ID / Experiment:** `<run-id>` (`neuralfactor-mvp`)
- **Milestone / Variant:** e.g., `M4 / A3 (dcn_film)`
- **Configs:** `configs/dataset.yaml`, `configs/factors.yaml`, `configs/model.yaml`, `configs/backtest.yaml`, `configs/tracking.yaml` (list any overrides)

---

## 1. Setup & Leakage Verification

- [ ] Purged walk-forward split verified (`purge_days >= horizon_days`)
- [ ] Causal `[t-W, t]` checks passed (`uv run pytest`)
- [ ] Deterministic seed (`42`) used

---

## 2. Out-of-Sample Results (Net-of-Cost)

| Cost Tier | Mean OOS IC | Rank IC | Net Sharpe | Annualized Turnover | Max Drawdown | Breakeven Cost (bps) |
|---|---|---|---|---|---|---|
| `0 bps` (Gross) | | | | | | — |
| `10 bps` (ETF) | | | | | | |
| `22 bps` (Equity Stress) | | | | | | |

---

## 3. Interpretability & Ablation Verdict

- **Top 2nd-Order Interactions (`discovery.py`):** `<e.g., momentum_12_1 x realized_vol_21>`
- **Comparison vs Baseline (`A0` / `A1`):** `<summary>`
- **Decision / Next Action:** `<retain / prune MLP / adjust penalty>`
