"""Quickstart example demonstrating the NeuralFactor Python SDK (`AlphaEngine`)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from neuralfactor import AlphaEngine
from neuralfactor.alpha.confidence import ConfidenceEstimator
from neuralfactor.core.serialization import save_artifact_bundle
from neuralfactor.models.net import NeuralFactorNet


def main() -> None:
    kwargs = {
        "num_factors": 3,
        "context_dim": 2,
        "num_cross_layers": 2,
        "film_hidden_dims": [16],
        "mlp_hidden_dims": [],
        "use_film": True,
    }
    model = NeuralFactorNet(**kwargs)

    with tempfile.TemporaryDirectory() as tmpdir:
        bundle_dir = save_artifact_bundle(
            output_dir=Path(tmpdir) / "neuralfactor-v1",
            model=model,
            model_type="dcn_film",
            model_kwargs=kwargs,
            factor_columns=["momentum_3m", "realized_vol_21", "amihud_21"],
            context_columns=["realized_vol_regime", "liquidity_stress"],
            model_version="v1.0.0",
            confidence_estimator=ConfidenceEstimator(oos_reliability=0.72),
        )

        engine = AlphaEngine.from_pretrained(bundle_dir, device="cpu")

        rng = np.random.default_rng(42)
        tickers = ["AAA", "FPT", "HPG", "MWG", "VCB"]
        factors = pd.DataFrame(
            {
                "date": ["2026-12-05"] * len(tickers),
                "ticker": tickers,
                "momentum_3m": rng.standard_normal(len(tickers)),
                "realized_vol_21": rng.standard_normal(len(tickers)),
                "amihud_21": rng.standard_normal(len(tickers)),
            }
        )
        context = pd.DataFrame(
            {
                "date": ["2026-12-05"],
                "realized_vol_regime": [0.4],
                "liquidity_stress": [-0.2],
            }
        )

        result = engine.predict(factors=factors, context=context, as_of="2026-12-05")
        print(result.to_dataframe().to_string(index=False))


if __name__ == "__main__":
    main()
