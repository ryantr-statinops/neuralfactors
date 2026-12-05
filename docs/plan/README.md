# Planning & Execution (`docs/plan/`)

Milestone-gated implementation plan, architecture decisions, and experiment tracking for NeuralFactor.

---

## Milestone Status Dashboard

| Milestone | Scope | Target | Status | Spec / Gate |
|---|---|---|---|---|
| **M0** | Specs, tooling (`uv`, Docker, CI), scaffolding | Phase 0 | `Done` | [06_architecture_and_roadmap.md](../spec/06_architecture_and_roadmap.md) |
| **M1** | Data ingestion, Purged CV, Causal asset factors | Week 1 | `Code Complete (Empirical Pending)` | [m1_data_and_factors.md](milestones/m1_data_and_factors.md) |
| **M2** | `CrossSectionalDataset`, Baselines, Pearson IC, FiLM | Weeks 2–3 | `Code Complete (Empirical Pending)` | [m2_baselines_and_film.md](milestones/m2_baselines_and_film.md) |
| **M3** | DCN-v2 cross layers, 2nd-order attribution, Soft-Rank | Week 4 | `Code Complete (Empirical Pending)` | [m3_dcn_and_ranking.md](milestones/m3_dcn_and_ranking.md) |
| **M4** | Cost-aware QP, Backtest tearsheet, OOS Ablations | Weeks 5–6 | `Code Complete (Empirical Pending)` | [m4_portfolio_and_ablation.md](milestones/m4_portfolio_and_ablation.md) |
| **App** | Two-layer `poc`/`application` split, SDK (`AlphaEngine`), CLI, FastAPI | Post-M4 | `Done` | [ADR-0005](adr/0005_alpha_engine_and_serving.md), [ADR-0006](adr/0006_confidence_calibration_seam.md) |

---

## Directory Structure

- [roadmap.md](roadmap.md) — 6-week task dependency graph and deliverables
- [experiment_matrix.md](experiment_matrix.md) — Ablation protocol (`A0`–`A4`) and transaction cost tiers
- [milestones/](milestones/README.md) — Detailed task checklists and Go/No-Go acceptance gates
- [adr/](adr/README.md) — Architecture Decision Records
- [research_log/](research_log/README.md) — Standardized markdown experiment summaries
