"""Pydantic request and response schemas for POST /v1/alpha/predict."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class FactorObservation(BaseModel):
    """Single cross-sectional asset observation at timestamp `t`."""

    symbol: str = Field(..., min_length=1)
    timestamp: str = Field(..., description="ISO-8601 date string (YYYY-MM-DD)")
    factors: dict[str, float] = Field(..., min_length=1)


class PredictRequest(BaseModel):
    """Request payload for cross-sectional alpha inference."""

    observations: list[FactorObservation] = Field(..., min_length=1)
    context: dict[str, dict[str, float]] | None = Field(
        default=None,
        description="Optional mapping {timestamp: {context_feature: value}}",
    )
    as_of: str | None = Field(default=None, description="Point-in-time cutoff date (YYYY-MM-DD)")
    normalize: bool = Field(default=True, description="Apply cross-sectional z-score normalization")


class AlphaPredictionItem(BaseModel):
    """Standardized alpha prediction item matching `engine_output_schema.md`."""

    symbol: str
    timestamp: str
    alpha_score: float
    rank: int
    percentile: float
    signal: Literal["LONG", "SHORT", "NEUTRAL"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_version: str


class PredictResponse(BaseModel):
    """Response payload containing cross-sectional alpha predictions."""

    model_version: str
    predictions: list[AlphaPredictionItem]
