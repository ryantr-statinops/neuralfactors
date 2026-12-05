# Architecture Decision Records (`docs/plan/adr/`)

Lightweight log of key architectural and methodological decisions in NeuralFactor.

| ID | Title | Status |
|---|---|---|
| [0001](0001_etf_mvp_and_pit_policy.md) | Liquid ETF MVP Universe & Point-in-Time Equity Policy | `Accepted` |
| [0002](0002_purged_walk_forward.md) | Purged & Embargoed Walk-Forward Validation | `Accepted` |
| [0003](0003_no_unrequested_deps.md) | Dependency Governance & Minimal Runtime Footprint | `Accepted` |
| [0004](0004_mlflow_tracking_and_viz.md) | Optional MLflow Experiment Tracking & Matplotlib Visualization | `Accepted` |
| [0005](0005_alpha_engine_and_serving.md) | Reusable AlphaEngine SDK & Optional API Serving Boundary | `Accepted` |
| [0006](0006_confidence_calibration_seam.md) | Confidence Calibration Ownership (`poc.artifacts` vs `application.sdk`) | `Accepted` |
| [0007](0007_expanded_ohlcv_factor_library.md) | Expanded OHLCV & Cross-Asset Factor Library for ETF PoC | `Accepted` |

---

## ADR Format

Each ADR contains:
1. **Status:** `Proposed` | `Accepted` | `Superseded`
2. **Context:** Problem or constraint being addressed.
3. **Decision:** Chosen design and rationale.
4. **Consequences:** Trade-offs and enforcement rules.
