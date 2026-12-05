# Application Serving Flow (`src/application/`)

End-to-end inference and serving pipeline built strictly on top of serialized `poc` artifacts (`ArtifactBundle`).

```mermaid
flowchart LR
    A["poc.artifacts: weights.pt + metadata.json"] --> B["application.sdk.engine.AlphaEngine.from_pretrained()"]
    C["Raw OHLCV / Precomputed Factors"] --> D["poc.data.adapters.DataFrameAdapter"]
    D --> B
    B --> E["poc.models forward() -> alpha_score"]
    E --> F["application.sdk.ranking: rank & percentile"]
    E --> G["poc.artifacts.confidence: calibrated confidence"]
    F --> H["application.sdk.signals: LONG / SHORT / NEUTRAL"]
    G --> H
    H --> I["application.cli.main (`neuralfactor predict`)"]
    H --> J["application.api.app (`POST /v1/alpha/predict`)"]
```

---

## Component Responsibilities

1. **Artifact Loading (`application.sdk.engine.AlphaEngine`):**
   - Loads `ArtifactBundle` via `poc.artifacts.serialization.load_artifact_bundle`.
   - Sets the model to `eval()` mode on the resolved device (`cpu` or `cuda`) with `torch.no_grad()`.
2. **Input Adaptation (`poc.data.adapters.DataFrameAdapter`):**
   - Accepts either raw OHLCV market panels (computing causal factors and context on the fly) or precomputed factor/context panels.
3. **Cross-Sectional Ranking, Confidence & Signals (`application.sdk`):**
   - Ranks cross-sections per timestamp (`ranking.py`), estimates calibrated OOS confidence (`ConfidenceEstimator`), and emits discrete `LONG` / `SHORT` / `NEUTRAL` signals (`signals.py`).
4. **Delivery Channels (`application.cli` & `application.api`):**
   - **CLI:** Unified `neuralfactor` entrypoint (`train`, `evaluate`, `predict`, `report`) in `application/cli/main.py`.
   - **REST API (optional `api` extra):** FastAPI service exposing `GET /health` and `POST /v1/alpha/predict` with Pydantic validation (`application/api/schemas.py`).
