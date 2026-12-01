# Ablation & Experiment Matrix

All models are evaluated on identical purged walk-forward folds (`configs/dataset.yaml`) using net-of-cost metrics (`configs/backtest.yaml`).

---

## 1. Model Ablation Ladder

| ID | Variant | Components Active | Purpose |
|---|---|---|---|
| **A0** | `linear_ridge` | OLS / Ridge on $X_{i,t}$ | Linear additive baseline |
| **A1** | `mlp_baseline` | MLP on $X_{i,t}$ (no DCN, no FiLM) | Non-linear black-box baseline |
| **A2** | `dcn_only` | FiLM disabled ($\gamma=1, \beta=0$), DCN-v2 active | Isolates explicit bilinear interaction contribution |
| **A3** | `dcn_film` | FiLM + DCN-v2 (`mlp.hidden_dims: []`) | Fully interpretable regime-conditioned cross model |
| **A4** | `neuralfactor_full` | FiLM + DCN-v2 + MLP residual (`hidden_dims: [128, 64]`) | Tests whether residual MLP adds net OOS alpha |

---

## 2. Transaction Cost Sensitivity Grid

Per `configs/backtest.yaml` and `docs/spec/05_validation_and_leakage.md`:

| Regime | One-Way Fee (bps) | Slippage (bps) | Total One-Way Cost |
|---|---|---|---|
| **Zero-Cost (Diagnostic)** | `0` | `0` | `0 bps` (gross IC / upper bound only) |
| **Liquid ETFs (MVP Default)** | `8` | `2` | `10 bps` |
| **Broad Equities (Stress)** | `20` | `2` | `22 bps` |

---

## 3. Interpretability Pruning Rule

As defined in [docs/spec/06_architecture_and_roadmap.md](../spec/06_architecture_and_roadmap.md):
- Compare **A3** (`dcn_film`, interpretable) vs **A4** (`neuralfactor_full`, with MLP residual).
- If **A4** does not beat **A3** on out-of-sample net-of-cost Sharpe and Rank IC, prune the MLP residual branch (`hidden_dims: []`) and retain **A3**.
