"""Unit tests for market panel loading, calendar alignment, and forward return labels."""

import numpy as np
import pandas as pd
import pytest

from poc.data.loader import compute_forward_returns, load_market_panel, load_yield_spread


def _sample_flat_market_df() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=8)
    rows = []
    for ticker, base in [("SPY", 100.0), ("QQQ", 200.0)]:
        for i, dt in enumerate(dates):
            # Simulate QQQ missing the last 2 days (no forward-fill should happen)
            if ticker == "QQQ" and i >= 6:
                continue
            price = base * (1.01**i)
            rows.append(
                {
                    "date": dt,
                    "ticker": ticker,
                    "open": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "adj_close": price,
                    "volume": 1_000_000.0,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.quick
def test_load_market_panel_from_directory_and_filters(tmp_path):
    raw = _sample_flat_market_df()
    for ticker, group in raw.groupby("ticker"):
        group.drop(columns=["ticker"]).to_parquet(tmp_path / f"{ticker}.parquet", index=False)

    loaded = load_market_panel(
        tmp_path,
        tickers=["SPY", "QQQ"],
        start="2024-01-03",
        end="2024-01-10",
    )
    assert loaded.index.names == ["date", "ticker"]
    assert set(loaded.index.get_level_values("ticker").unique()) == {"SPY", "QQQ"}
    assert loaded.index.get_level_values("date").min() >= pd.Timestamp("2024-01-03")
    # QQQ has 5 valid days in [2024-01-03, 2024-01-10] (not forward-filled)
    assert len(loaded.xs("QQQ", level="ticker")) == 5


@pytest.mark.quick
def test_compute_forward_returns_log_and_na_tail():
    raw = _sample_flat_market_df()
    panel = load_market_panel(raw)
    labels = compute_forward_returns(panel, horizon_days=2, return_type="log")

    spy_labels = labels.xs("SPY", level="ticker")
    assert np.isclose(spy_labels.iloc[0], np.log(1.01**2))
    assert spy_labels.iloc[-2:].isna().all()


@pytest.mark.quick
def test_load_yield_spread_csv_and_parquet(tmp_path):
    csv_path = tmp_path / "T10Y2Y.csv"
    csv_path.write_text(
        "observation_date,T10Y2Y\n2024-01-03,0.25\n2024-01-01,.\n2024-01-02,-0.15\n",
        encoding="utf-8",
    )
    spread = load_yield_spread(csv_path)
    assert spread.name == "yield_spread"
    assert list(spread.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]
    assert np.allclose(spread.to_numpy(), [-0.15, 0.25])

    pq_path = tmp_path / "yield_spread.parquet"
    spread.reset_index().to_parquet(pq_path, index=False)
    loaded_pq = load_yield_spread(pq_path)
    pd.testing.assert_series_equal(spread, loaded_pq)
