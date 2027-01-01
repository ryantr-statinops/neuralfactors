# Experiment Report: `0002` - Real-Market ETF Ablation (`A0`–`A4`, 15 Epochs)

- **Date:** `2027-01-01`
- **Git SHA:** `5da48cf` (branch `feat/m4-ablation-results`)
- **MLflow Run ID / Experiment:** `e12cb424` (`neuralfactor-mvp`)
- **Milestone / Variant:** `M4.4 / A0–A4` (`linear_ridge`, `mlp_baseline`, `dcn_only`, `dcn_film`, `neuralfactor_full`)
- **Dataset:** `data/manifest.json` (`dataset_tag: b3e24121e815`, 9 ETFs `2010-01-04` → `2026-12-14`, context `yield_spread` → `2026-12-16`)
- **Configs:** `configs/dataset.yaml`, `configs/factors.yaml`, `configs/model.yaml` (override `--epochs 15`), `configs/backtest.yaml`, `configs/tracking.yaml`

---

## 1. Setup & Leakage Verification

- [x] Purged walk-forward split verified (`27` folds; `train_days: 756`, `test_days: 126`, `purge_days: 5 >= horizon_days: 5`, `embargo_days: 10`)
- [x] Causal `[t-W, t]` checks passed (`uv run pytest`: `82 passed`)
- [x] Deterministic seed (`42`) used

---

## 2. Out-of-Sample Results (Net-of-Cost)

| Variant | Cost Tier | Rank IC | Net Sharpe | Turnover | Max Drawdown | Breakeven Cost (bps) | Total Net Return |
|---|---|---:|---:|---:|---:|---:|---:|
| `linear_ridge` (A0) | `0 / 10 / 22 bps` | `0.0132` | `0.000` | `0.0000` | `0.0%` | `0.0` | `0.000` |
| `mlp_baseline` (A1) | `0 bps` (Gross) | `0.0372` | `0.686` | `0.0787` | `-54.0%` | `62.5` | `3.274` |
| `mlp_baseline` (A1) | `10 bps` (ETF) | `0.0372` | `0.576` | `0.0785` | `-56.8%` | `62.7` | `2.276` |
| `mlp_baseline` (A1) | `22 bps` (Stress) | `0.0372` | `0.446` | `0.0783` | `-60.0%` | `63.0` | `1.384` |
| `dcn_only` (A2) | `0 bps` (Gross) | `0.0305` | `0.601` | `0.1879` | `-58.0%` | `22.7` | `2.436` |
| `dcn_only` (A2) | `10 bps` (ETF) | `0.0305` | `0.337` | `0.1877` | `-59.5%` | `22.8` | `0.817` |
| `dcn_only` (A2) | `22 bps` (Stress) | `0.0305` | `0.022` | `0.1874` | `-66.9%` | `22.8` | `-0.152` |
| `dcn_film` (A3) | `0 bps` (Gross) | `0.0246` | `-0.000` | `0.2867` | `-81.1%` | `-0.0` | `-0.210` |
| `dcn_film` (A3) | `10 bps` (ETF) | `0.0246` | `-0.388` | `0.2864` | `-89.4%` | `-0.0` | `-0.702` |
| `dcn_film` (A3) | `22 bps` (Stress) | `0.0246` | `-0.850` | `0.2863` | `-94.9%` | `0.0` | `-0.907` |
| `neuralfactor_full` (A4) | `0 bps` (Gross) | `0.0235` | `0.559` | `0.3009` | `-73.1%` | `14.5` | `2.401` |
| `neuralfactor_full` (A4) | `10 bps` (ETF) | `0.0235` | `0.175` | `0.3007` | `-76.2%` | `14.6` | `0.223` |
| `neuralfactor_full` (A4) | `22 bps` (Stress) | `0.0235` | `-0.284` | `0.3004` | `-85.3%` | `14.6` | `-0.641` |

---

## 3. Interpretability & Ablation Verdict

- **Pruning Gate (`A3` vs `A4` at `10 bps`):** `prune_mlp=True` (`dcn_film` retained over `neuralfactor_full` because `A4` did not beat `A3` on both Net Sharpe `0.175 vs -0.388` and Rank IC `0.0235 vs 0.0246`).
- **Comparison vs Baseline (`A0` / `A1`):** At `15 epochs`, `mlp_baseline` (`A1`) achieved the strongest OOS performance across all metrics (`0.576` Net Sharpe, `0.0372` Rank IC, `0.0785` turnover, `62.7 bps` breakeven at `10 bps`), whereas `dcn_film` (`A3`) and `neuralfactor_full` (`A4`) suffered from high turnover (`~0.29–0.30`) and negative/weak net Sharpe.
- **Decision / Next Action:** Keep M4.4 gate open pending a full `100`-epoch run (`configs/model.yaml`) and investigate turnover regularization / FiLM conditioning stability before final model promotion.
