# Experiment Report: `0001 - Synthetic Regime-Conditioned Ablation (A0-A4)`

- **Date:** `2026-12-05`
- **Git SHA:** `753d5d8` (Stage 4 runner)
- **Milestone / Variant:** `M4 / A0–A4 Synthetic Benchmark`
- **Data Scope:** Controlled synthetic 9-asset, 140-day regime-conditioned interaction benchmark (`y = 0.008 * z_0 * (x_0 * x_1) + 0.002 * x_2 + noise`). *Note: Real ETF historical files in `data/raw/` are not yet ingested; this log verifies end-to-end pipeline behavior and serves as the baseline before live ETF runs.*

---

## 1. Setup & Leakage Verification

- [x] Purged walk-forward split verified (`train_days=60, test_days=20, purge_days=5 >= horizon_days=5, embargo_days=5`)
- [x] Causal `[t-W, t]` checks passed (`uv run pytest`: 60 passed)
- [x] Deterministic seed (`42`) used

---

## 2. Out-of-Sample Results (Net-of-Cost)

| Variant | Cost Tier | Rank IC | Net Sharpe | Mean Turnover | Max Drawdown | Breakeven Cost (bps) |
|---|---|---|---|---|---|---|
| `linear_ridge` (A0) | `0 / 10 / 22 bps` | `0.1992` | `0.00` | `0.000` | `0.00%` | `0.0` |
| `mlp_baseline` (A1) | `0 bps` | `0.2236` | `3.09` | `0.089` | `-0.98%` | `46.2` |
| `mlp_baseline` (A1) | `10 bps` | `0.2236` | `2.47` | `0.089` | `-1.03%` | `46.3` |
| `mlp_baseline` (A1) | `22 bps` | `0.2236` | `1.66` | `0.088` | `-1.09%` | `45.9` |
| `dcn_only` (A2) | `0 bps` | `0.1900` | `4.21` | `0.607` | `-0.99%` | `13.0` |
| `dcn_only` (A2) | `10 bps` | `0.1900` | `0.99` | `0.606` | `-2.01%` | `13.0` |
| `dcn_only` (A2) | `22 bps` | `0.1900` | `-2.87` | `0.605` | `-5.18%` | `13.1` |
| `dcn_film` (A3) | `0 bps` | `0.3122` | `9.53` | `0.901` | `-1.70%` | `31.3` |
| `dcn_film` (A3) | `10 bps` | `0.3122` | `6.48` | `0.900` | `-1.83%` | `31.3` |
| `dcn_film` (A3) | `22 bps` | `0.3122` | `2.80` | `0.899` | `-2.33%` | `31.3` |
| `neuralfactor_full` (A4) | `0 bps` | `0.4361` | `10.88` | `0.528` | `-0.77%` | `63.4` |
| `neuralfactor_full` (A4) | `10 bps` | `0.4361` | `9.52` | `0.527` | `-1.17%` | `63.5` |
| `neuralfactor_full` (A4) | `22 bps` | `0.4361` | `7.65` | `0.526` | `-1.63%` | `63.6` |

---

## 3. Interpretability & Ablation Verdict

- **Pruning Gate (`A3` vs `A4` at `10 bps`):** `PRUNE_MLP = False` — `neuralfactor_full` (`A4`) outperformed `dcn_film` (`A3`) on both Net Sharpe (`9.52` vs `6.48`) and OOS Rank IC (`0.4361` vs `0.3122`), with higher breakeven cost (`63.5 bps` vs `31.3 bps`).
- **Note on `linear_ridge` (A0):** Raw Ridge score magnitudes were below `turnover_penalty=0.5`, causing the QP optimizer to hold zero positions (`turnover=0.0`).
- **Next Action:** Re-run the same `run_walk_forward_ablation` gate once historical ETF market panels (`SPY, QQQ, IWM, XLF, XLE, XLK, TLT, GLD, EEM`) are ingested into `data/raw/`.
