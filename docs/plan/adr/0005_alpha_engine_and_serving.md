# ADR-0005: Reusable AlphaEngine SDK & Optional API Serving Boundary

- **Status:** Accepted
- **Date:** 2026-12-05

## Context

NeuralFactor was initially scoped as an offline research pipeline (`train.py`, `evaluate.py`, `backtest.py`) producing ablation tables and tearsheets. To integrate NeuralFactor into downstream trading platforms, stock screeners, or web applications without coupling them to training loops or market data infrastructure, the project needs a stable, reusable inference product interface.

## Decision

1. **Two-Layer Package Separation (`src/poc/` vs `src/application/`):**
   - **Proof of Concept & Research Core (`src/poc/`):** Self-contained quantitative research engine (`data/`, `factors/`, `models/`, `evaluation/`, `backtest/`, `tracking/`, `viz/`, `artifacts/`) responsible for hypothesis testing, purged walk-forward validation, net-of-cost research reports, and exporting versioned artifact bundles. `poc` has zero dependency on `application`.
   - **Application Layer (`src/application/`):** Downstream product interfaces built strictly on top of `poc`:
     - `application.sdk` (`AlphaEngine.from_pretrained(...)`, `engine.predict(...)`, `ranking`, `confidence`, `signals`)
     - `application.cli` (`neuralfactor` CLI for `train`, `evaluate`, `predict`, `report`)
     - `application.api` (optional FastAPI serving `POST /v1/alpha/predict`)
2. **Cross-Sectional & Market-Agnostic Core:** `AlphaEngine` consumes standardized `(timestamp, symbol, features, context)` inputs via `data/adapters/` and outputs cross-sectional `alpha_score`, `rank`, `signal`, and calibrated `confidence`—leaving OMS/EMS execution, capital allocation, and live data ingestion to downstream systems.
3. **Optional API Dependencies:** Per [ADR-0003](0003_no_unrequested_deps.md), HTTP serving dependencies (`fastapi`, `uvicorn`, `pydantic`) will be isolated under an optional `[project.optional-dependencies].api` extra in `pyproject.toml` during Stage 5.

## Consequences

- **Positive:** Downstream systems can embed `AlphaEngine` as a pure Python library or call an HTTP service without inheriting training/research dependencies.
- **Negative:** Requires maintaining explicit serialization (`model_version`, normalizer state, config) and output contracts (`engine_output_schema.md`) alongside model development.
