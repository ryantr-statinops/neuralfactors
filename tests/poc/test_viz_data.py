"""Unit tests for data and split diagnostic visualizations."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from neuralfactor.data.splitter import PurgedGroupTimeSeriesSplit
from neuralfactor.viz.data import plot_factor_distributions, plot_purged_splits


@pytest.mark.quick
def test_plot_purged_splits_returns_figure():
    dates = pd.bdate_range("2024-01-01", periods=50)
    splitter = PurgedGroupTimeSeriesSplit(
        train_days=20, test_days=10, purge_days=5, embargo_days=5, horizon_days=5
    )
    folds = list(splitter.split_dates(dates))
    fig = plot_purged_splits(folds)
    assert isinstance(fig, Figure)
    plt.close(fig)


@pytest.mark.quick
def test_plot_factor_distributions_returns_figure():
    index = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=10), ["SPY", "QQQ", "IWM"]],
        names=["date", "ticker"],
    )
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "momentum_12_1": rng.standard_normal(len(index)),
            "realized_vol_21": rng.standard_normal(len(index)),
            "amihud_21": rng.standard_normal(len(index)),
        },
        index=index,
    )
    fig = plot_factor_distributions(df)
    assert isinstance(fig, Figure)
    plt.close(fig)
