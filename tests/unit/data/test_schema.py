"""Unit tests for canonical market, factor, and context schema validation."""

import pandas as pd
import pytest

from neuralfactor.data.schema import (
    DataSchemaError,
    validate_context_frame,
    validate_factor_panel,
    validate_market_panel,
)


def _make_market_panel() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03"]), ["QQQ", "SPY"]],
        names=["date", "ticker"],
    )
    return pd.DataFrame(
        {
            "open": [400.0, 470.0, 402.0, 471.0],
            "high": [405.0, 475.0, 406.0, 476.0],
            "low": [398.0, 468.0, 400.0, 469.0],
            "close": [403.0, 473.0, 404.0, 474.0],
            "adj_close": [403.0, 473.0, 404.0, 474.0],
            "volume": [1_000_000.0, 2_000_000.0, 1_100_000.0, 2_100_000.0],
        },
        index=index,
    )


@pytest.mark.quick
def test_validate_market_panel_accepts_valid_frame():
    df = _make_market_panel()
    assert validate_market_panel(df) is df


@pytest.mark.quick
def test_validate_market_panel_rejects_negative_volume():
    df = _make_market_panel()
    df.iloc[0, df.columns.get_loc("volume")] = -1.0
    with pytest.raises(DataSchemaError, match="volume"):
        validate_market_panel(df)


@pytest.mark.quick
def test_validate_market_panel_rejects_tz_aware_dates():
    df = _make_market_panel()
    dates = df.index.get_level_values("date").tz_localize("UTC")
    tickers = df.index.get_level_values("ticker")
    df.index = pd.MultiIndex.from_arrays([dates, tickers], names=["date", "ticker"])
    with pytest.raises(DataSchemaError, match="timezone-naive"):
        validate_market_panel(df)


@pytest.mark.quick
def test_validate_factor_panel_rejects_missing_columns():
    df = _make_market_panel()[["close"]]
    with pytest.raises(DataSchemaError, match="Missing required factor panel"):
        validate_factor_panel(df, factor_columns=["momentum_12_1"])


@pytest.mark.quick
def test_validate_context_frame_accepts_valid_and_rejects_unsorted():
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], name="date")
    ctx = pd.DataFrame({"realized_vol_regime": [0.1, 0.2]}, index=dates)
    assert validate_context_frame(ctx, ["realized_vol_regime"]) is ctx

    unsorted = ctx.iloc[::-1]
    with pytest.raises(DataSchemaError, match="sorted ascending"):
        validate_context_frame(unsorted)
