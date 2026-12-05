# ADR-0005: Reusable AlphaEngine SDK & Optional API Serving Boundary

- **Status:** Accepted
- **Date:** 2026-12-05

## Context

NeuralFactor was initially scoped as an offline research pipeline (`train.py`, `evaluate.py`, `backtest.py`) producing ablation tables and tearsheets. To integrate NeuralFactor into downstream trading platforms, stock screeners, or web applications without coupling them to training loops or market data infrastructure, the project needs a stable, reusable inference product interface.

## Decision

1. **Three-Layer Product Separation:**
   - **Core Engine (`core/`, `alpha/`, `models/`, `factors/`, `data/`):** Data-agnostic cross-sectional alpha engine exposed via a Python SDK (`AlphaEngine.from_pretrained(...)`, `engine.predict(...)`).
   - **Integration Layer (`cli.py`, optional `api/`):** Unified CLI and optional FastAPI serving (`POST /v1/alpha/predict`) added only after the Core Engine passes out-of-sample validation.
   - **Research & Evaluation (`engine/`, `backtest/`, `tracking/`, `viz/`):** Validation and showcase layer proving net-of-cost alpha, not the primary product deliverable.
2. **Cross-Sectional & Market-Agnostic Core:** `AlphaEngine` consumes standardized `(timestamp, symbol, features, context)` inputs via `data/adapters/` and outputs cross-sectional `alpha_score`, `rank`, `signal`, and calibrated `confidence`—leaving OMS/EMS execution, capital allocation, and live data ingestion to downstream systems.
3. **Optional API Dependencies:** Per [ADR-0003](0003_no_unrequested_deps.md), HTTP serving dependencies (`fastapi`, `uvicorn`, `pydantic`) will be isolated under an optional `[project.optional-dependencies].api` extra in `pyproject.toml` during Stage 5.

## Consequences

- **Positive:** Downstream systems can embed `AlphaEngine` as a pure Python library or call an HTTP service without inheriting training/research dependencies.
- **Negative:** Requires maintaining explicit serialization (`model_version`, normalizer state, config) and output contracts (`engine_output_schema.md`) alongside model development.
