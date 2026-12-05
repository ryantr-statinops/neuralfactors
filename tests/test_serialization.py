"""Unit tests for model artifact serialization and bundle loading."""

import pytest
import torch

from neuralfactor.alpha.confidence import ConfidenceEstimator
from neuralfactor.core.serialization import load_artifact_bundle, save_artifact_bundle
from neuralfactor.models.net import NeuralFactorNet


@pytest.mark.quick
def test_save_and_load_artifact_bundle_roundtrip(tmp_path):
    torch.manual_seed(0)
    kwargs = {
        "num_factors": 4,
        "context_dim": 2,
        "num_cross_layers": 2,
        "film_hidden_dims": [8],
        "mlp_hidden_dims": [],
        "use_film": True,
    }
    model = NeuralFactorNet(**kwargs)
    model.eval()

    est = ConfidenceEstimator(oos_reliability=0.72)
    bundle_dir = save_artifact_bundle(
        output_dir=tmp_path / "bundle_v1",
        model=model,
        model_type="dcn_film",
        model_kwargs=kwargs,
        factor_columns=["f1", "f2", "f3", "f4"],
        context_columns=["z1", "z2"],
        model_version="v1.0.0",
        confidence_estimator=est,
    )

    loaded = load_artifact_bundle(bundle_dir, device="cpu")
    assert loaded.model_version == "v1.0.0"
    assert loaded.factor_columns == ["f1", "f2", "f3", "f4"]
    assert loaded.confidence_estimator.oos_reliability == pytest.approx(0.72)

    x = torch.randn(1, 5, 4)
    z = torch.randn(1, 2)
    with torch.no_grad():
        assert torch.allclose(model(x, z=z), loaded.model(x, z=z))
