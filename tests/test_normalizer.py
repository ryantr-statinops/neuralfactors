"""Unit tests for cross-sectional z-score normalization and date-isolation."""

import numpy as np
import pandas as pd
import pytest

from neuralfactor.factors.normalizer import cross_sectional_zscore


@pytest.mark.quick
def test_cross_sectional_zscore_mean_zero_clipped_and_isolated():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    tickers = ["A", "B", "C", "D", "E"]
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    # Include an extreme outlier on day 1 and constant values on day 2
    df = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0, 100.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            "f2": [10.0, 20.0, 30.0, 40.0, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0],
        },
        index=index,
    )

    normed = cross_sectional_zscore(df, clip_sigma=1.5)

    # Outlier clipped to +1.5; NaN preserved
    day1 = normed.xs(dates[0], level="date")
    assert day1.loc["E", "f1"] == pytest.approx(1.5)
    assert np.isnan(day1.loc["E", "f2"])
    assert day1["f2"].mean() == pytest.approx(0.0, abs=1e-6)

    # Constant cross-section maps to 0.0 without NaN
    day2 = normed.xs(dates[1], level="date")
    assert np.allclose(day2["f1"].to_numpy(), 0.0)

    # Perturbing day 2 must not alter day 1
    df_perturbed = df.copy()
    df_perturbed.loc[dates[1], "f2"] = [1000.0, -1000.0, 0.0, 50.0, -50.0]
    normed_perturbed = cross_sectional_zscore(df_perturbed, clip_sigma=1.5)
    pd.testing.assert_frame_equal(
        normed.xs(dates[0], level="date"),
        normed_perturbed.xs(dates[0], level="date"),
    )
