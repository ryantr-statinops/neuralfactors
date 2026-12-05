# ADR-0006: Confidence Calibration Ownership (`poc.artifacts` vs `application.sdk`)

- **Status:** Accepted
- **Date:** 2026-12-05

## Context

Under the two-layer architecture ([ADR-0005](0005_alpha_engine_and_serving.md)), `src/poc/` must remain strictly independent of `src/application/` (enforced by AST checks in `tests/integration/test_architecture_boundaries.py`). However, `ArtifactBundle` in `src/poc/artifacts/serialization.py` persists and loads a calibrated `ConfidenceEstimator` alongside model weights and metadata. Keeping the `ConfidenceEstimator` implementation inside `src/application/sdk/` would force `poc` to import `application`, creating a forbidden reverse dependency.

## Decision

1. **Place statistical calibration in Layer 1 (`poc`):** Keep `ConfidenceEstimator` (out-of-sample Rank IC calibration via `scipy.stats.spearmanr`) in `src/poc/artifacts/confidence.py`.
2. **Thin SDK re-export in Layer 2 (`application`):** Re-export `ConfidenceEstimator` from `src/application/sdk/confidence.py` (and `src/application/sdk/__init__.py`) so downstream SDK, CLI, and API consumers retain a unified `application.sdk` import surface without coupling `poc` to `application`.

## Consequences

- **Positive:** Preserves the strict `application -> poc` DAG while keeping `ArtifactBundle` self-contained and typed.
- **Negative:** One thin re-export module exists at `src/application/sdk/confidence.py`.
