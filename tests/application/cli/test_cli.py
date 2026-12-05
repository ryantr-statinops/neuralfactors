"""Smoke tests for the unified neuralfactor CLI."""

import json

import numpy as np
import pandas as pd
import pytest

from application.cli.main import main


@pytest.mark.quick
def test_cli_train_predict_and_report_end_to_end(tmp_path):
    dates = pd.bdate_range("2023-01-02", periods=290)
    rng = np.random.default_rng(7)
    rows = []
    for ticker in ["IWM", "QQQ", "SPY", "TLT"]:
        px = 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(dates))))
        for dt, p in zip(dates, px, strict=True):
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": p,
                    "high": p,
                    "low": p,
                    "close": p,
                    "adj_close": p,
                    "volume": 1_000_000.0,
                }
            )
    market_path = tmp_path / "market.parquet"
    pd.DataFrame(rows).to_parquet(market_path, index=False)

    spread_df = pd.DataFrame(
        {
            "date": dates,
            "yield_spread": np.linspace(-0.5, 0.5, len(dates)),
        }
    )
    context_path = tmp_path / "yield_spread.parquet"
    spread_df.to_parquet(context_path, index=False)

    bundle_dir = tmp_path / "bundle"
    rc_train = main(
        [
            "train",
            "--market-data",
            str(market_path),
            "--context-data",
            str(context_path),
            "--output-dir",
            str(bundle_dir),
            "--variant",
            "dcn_film",
            "--epochs",
            "2",
        ]
    )
    assert rc_train == 0
    assert (bundle_dir / "weights.pt").exists()

    pred_out = tmp_path / "preds.json"
    rc_pred = main(
        [
            "predict",
            "--artifact-dir",
            str(bundle_dir),
            "--market-data",
            str(market_path),
            "--as-of",
            dates[-1].strftime("%Y-%m-%d"),
            "--output",
            str(pred_out),
        ]
    )
    assert rc_pred == 0
    records = json.loads(pred_out.read_text(encoding="utf-8"))
    assert len(records) > 0
    assert {"symbol", "timestamp", "alpha_score", "rank", "signal", "confidence"} <= records[
        0
    ].keys()
