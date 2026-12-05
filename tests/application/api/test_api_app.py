"""Integration tests for FastAPI /v1/alpha/predict endpoint."""

import pytest
from fastapi.testclient import TestClient

from neuralfactor.alpha.confidence import ConfidenceEstimator
from neuralfactor.api.app import create_app_from_artifact
from neuralfactor.core.serialization import save_artifact_bundle
from neuralfactor.models.net import NeuralFactorNet


@pytest.mark.quick
def test_api_health_and_predict_endpoint(tmp_path):
    kwargs = {
        "num_factors": 3,
        "context_dim": 2,
        "num_cross_layers": 2,
        "film_hidden_dims": [8],
        "mlp_hidden_dims": [],
        "use_film": True,
    }
    model = NeuralFactorNet(**kwargs)
    bundle_dir = save_artifact_bundle(
        output_dir=tmp_path / "api_bundle",
        model=model,
        model_type="dcn_film",
        model_kwargs=kwargs,
        factor_columns=["f1", "f2", "f3"],
        context_columns=["z1", "z2"],
        model_version="v1.0.0",
        confidence_estimator=ConfidenceEstimator(oos_reliability=0.75),
    )

    app = create_app_from_artifact(bundle_dir, device="cpu")
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "model_version": "v1.0.0"}

    payload = {
        "observations": [
            {
                "symbol": "AAA",
                "timestamp": "2026-12-05",
                "factors": {"f1": 1.0, "f2": 0.2, "f3": -0.5},
            },
            {
                "symbol": "FPT",
                "timestamp": "2026-12-05",
                "factors": {"f1": -0.4, "f2": 1.1, "f3": 0.3},
            },
            {
                "symbol": "VCB",
                "timestamp": "2026-12-05",
                "factors": {"f1": 0.2, "f2": -0.6, "f3": 0.8},
            },
        ],
        "context": {"2026-12-05": {"z1": 0.1, "z2": -0.2}},
        "as_of": "2026-12-05",
    }
    resp = client.post("/v1/alpha/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "v1.0.0"
    assert len(body["predictions"]) == 3
    for item in body["predictions"]:
        assert {"symbol", "timestamp", "alpha_score", "rank", "signal", "confidence"} <= item.keys()
        assert item["signal"] in {"LONG", "SHORT", "NEUTRAL"}
        assert 0.0 <= item["confidence"] <= 1.0
