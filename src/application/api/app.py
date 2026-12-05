"""FastAPI application exposing POST /v1/alpha/predict for AlphaEngine."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from neuralfactor.api.schemas import AlphaPredictionItem, PredictRequest, PredictResponse
from neuralfactor.core.engine import AlphaEngine


def create_app(engine: AlphaEngine) -> FastAPI:
    """Build a FastAPI service backed by a loaded `AlphaEngine` instance."""
    app = FastAPI(
        title="NeuralFactor Alpha Engine API",
        version=engine.bundle.model_version,
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "model_version": engine.bundle.model_version}

    @app.post("/v1/alpha/predict", response_model=PredictResponse)
    def predict(request: PredictRequest) -> PredictResponse:
        rows = [
            {
                "date": obs.timestamp,
                "ticker": obs.symbol,
                **obs.factors,
            }
            for obs in request.observations
        ]
        factors_df = pd.DataFrame(rows)

        context_df: pd.DataFrame | None = None
        if request.context is not None:
            ctx_rows = [{"date": dt, **vals} for dt, vals in request.context.items()]
            context_df = pd.DataFrame(ctx_rows)

        try:
            batch = engine.predict(
                factors=factors_df,
                context=context_df,
                as_of=request.as_of,
                normalize=request.normalize,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        items = [AlphaPredictionItem(**rec) for rec in batch.to_dicts()]
        return PredictResponse(model_version=engine.bundle.model_version, predictions=items)

    return app


def create_app_from_artifact(artifact_path: str | Path, device: str = "auto") -> FastAPI:
    """Load an `AlphaEngine` bundle from disk and return a configured FastAPI app."""
    engine = AlphaEngine.from_pretrained(artifact_path, device=device)
    return create_app(engine)
