# Milestones (`docs/plan/milestones/`)

Each milestone defines concrete implementation tasks, required tests, and an explicit **Go/No-Go Gate** before advancing.

| Milestone | Document | Gate Focus | Current Status |
|---|---|---|---|
| **M1** | [m1_data_and_factors.md](m1_data_and_factors.md) | Zero future leakage, valid purged/embargoed splits | `Code + Synthetic Tests Done` |
| **M2** | [m2_baselines_and_film.md](m2_baselines_and_film.md) | Reproducible baselines + causal FiLM conditioning | `Code + Synthetic Tests Done` |
| **M3** | [m3_dcn_and_ranking.md](m3_dcn_and_ranking.md) | Verified DCN-v2 crosses, 2nd-order attribution, Soft-Rank loss | `Code + Synthetic Tests Done` |
| **M4** | [m4_portfolio_and_ablation.md](m4_portfolio_and_ablation.md) | Feasible QP backtest + net-of-cost OOS ablation report | `Code Done; Real-Data Ablation Pending` |
