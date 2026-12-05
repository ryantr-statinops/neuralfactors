"""Offline smoke and CLI parser tests for scripts/ runners."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.quick
@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/data/fetch_market_data.py",
        "scripts/data/validate_dataset.py",
        "scripts/experiments/run_m4_ablation.py",
        "scripts/experiments/export_tearsheets.py",
        "scripts/ops/serve_api.py",
    ],
)
def test_script_help_cli(rel_path: str):
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / rel_path), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0


@pytest.mark.quick
def test_validate_dataset_pipeline_and_tearsheet_export(tmp_path):
    dates = pd.bdate_range("2023-01-02", periods=280)
    rng = np.random.default_rng(11)
    rows = []
    for ticker in ["SPY", "QQQ", "TLT"]:
        closes = 100.0 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(dates))))
        opens = closes * np.exp(0.002 * rng.standard_normal(len(dates)))
        highs = np.maximum(opens, closes) * 1.005
        lows = np.minimum(opens, closes) * 0.995
        vols = 1_000_000.0 * (1.0 + np.abs(0.2 * rng.standard_normal(len(dates))))
        for dt, o, h, l_px, c, v in zip(dates, opens, highs, lows, closes, vols, strict=True):
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": o,
                    "high": h,
                    "low": l_px,
                    "close": c,
                    "adj_close": c,
                    "volume": v,
                }
            )
    market_path = tmp_path / "market.parquet"
    pd.DataFrame(rows).to_parquet(market_path, index=False)

    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/data/validate_dataset.py"),
            "--market-data",
            str(market_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "n_tickers: 3" in res.stdout
    assert "n_factors: 21" in res.stdout
    assert "n_context: 5" in res.stdout

    csv_path = tmp_path / "ablation.csv"
    pd.DataFrame(
        [
            {"variant": "linear_ridge", "cost_bps": 0.0, "sharpe": 0.5},
            {"variant": "linear_ridge", "cost_bps": 10.0, "sharpe": 0.3},
            {"variant": "dcn_film", "cost_bps": 0.0, "sharpe": 0.9},
            {"variant": "dcn_film", "cost_bps": 10.0, "sharpe": 0.7},
        ]
    ).to_csv(csv_path, index=False)

    fig_dir = tmp_path / "figs"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/experiments/export_tearsheets.py"),
            "--ablation-csv",
            str(csv_path),
            "--output-dir",
            str(fig_dir),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    assert (fig_dir / "cost_sensitivity.png").exists()
