"""Unit tests for /v1/alpha/predict Pydantic request/response schemas."""

import pytest
from pydantic import ValidationError

from neuralfactor.api.schemas import AlphaPredictionItem, PredictRequest, PredictResponse


@pytest.mark.quick
def test_predict_request_and_response_schema_validation():
    req = PredictRequest(
        observations=[
            {"symbol": "AAA", "timestamp": "2026-12-05", "factors": {"f1": 0.5, "f2": -0.1}},
            {"symbol": "FPT", "timestamp": "2026-12-05", "factors": {"f1": 1.2, "f2": 0.4}},
        ],
        context={"2026-12-05": {"z1": 0.2}},
        as_of="2026-12-05",
    )
    assert len(req.observations) == 2

    resp = PredictResponse(
        model_version="v1.0.0",
        predictions=[
            AlphaPredictionItem(
                symbol="FPT",
                timestamp="2026-12-05",
                alpha_score=0.82,
                rank=1,
                percentile=1.0,
                signal="LONG",
                confidence=0.76,
                model_version="v1.0.0",
            )
        ],
    )
    assert resp.predictions[0].signal == "LONG"

    with pytest.raises(ValidationError):
        AlphaPredictionItem(
            symbol="AAA",
            timestamp="2026-12-05",
            alpha_score=0.1,
            rank=1,
            percentile=1.0,
            signal="INVALID",
            confidence=0.5,
            model_version="v1.0.0",
        )
