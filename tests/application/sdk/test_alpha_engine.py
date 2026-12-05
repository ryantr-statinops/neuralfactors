"""Unit tests for AlphaEngine.from_pretrained and predict SDK."""

import numpy as np
import pandas as pd
import pytest

from neuralfactor import AlphaEngine
from neuralfactor.alpha.confidence import ConfidenceEstimator
from neuralfactor.core.serialization import save_artifact_bundle
from neuralfactor.models.net import NeuralFactorNet


@pytest.mark.quick
def test_alpha_engine_from_pretrained_and_predict_contract(tmp_path):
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
        output_dir=tmp_path / "etf_v1",
        model=model,
        model_type="dcn_film",
        model_kwargs=kwargs,
        factor_columns=["f1", "f2", "f3"],
        context_columns=["z1", "z2"],
        model_version="v1.0.0",
        confidence_estimator=ConfidenceEstimator(oos_reliability=0.75),
    )

    engine = AlphaEngine.from_pretrained(bundle_dir, device="cpu")
    dates = pd.to_datetime(["2026-12-04", "2026-12-05", "2026-12-08"])
    tickers = ["AAA", "FPT", "VCB", "HPG", "MWG"]
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    rng = np.random.default_rng(123)
    factors = pd.DataFrame(
        rng.standard_normal((len(index), 3)),
        index=index,
        columns=["f1", "f2", "f3"],
    )
    context = pd.DataFrame(
        rng.standard_normal((len(dates), 2)),
        index=pd.DatetimeIndex(dates, name="date"),
        columns=["z1", "z2"],
    )

    batch = engine.predict(factors=factors, context=context, as_of="2026-12-05")
    df = batch.to_dataframe()

    assert set(df["timestamp"]) == {"2026-12-04", "2026-12-05"}
    assert len(df) == 10
    assert set(df["signal"]).issubset({"LONG", "SHORT", "NEUTRAL"})
    assert (df["confidence"] >= 0.0).all() and (df["confidence"] <= 1.0).all()
    assert (df["model_version"] == "v1.0.0").all()
    assert batch.alpha_scores.shape == (2, 5)
    assert batch.ranking.shape == (2, 5)
    assert batch.signals.shape == (2, 5)
