"""Unit tests for interaction heatmap and OOS IC visualizations."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from neuralfactor.viz.interactions import plot_interaction_heatmap, plot_oos_ic_series


@pytest.mark.quick
def test_plot_interaction_heatmap_returns_figure():
    mat = np.array([[0.1, 0.4, 0.2], [0.4, 0.05, 0.3], [0.2, 0.3, 0.1]])
    fig = plot_interaction_heatmap(mat, factor_names=["mom", "vol", "liq"])
    assert isinstance(fig, Figure)
    plt.close(fig)


@pytest.mark.quick
def test_plot_oos_ic_series_returns_figure():
    dates = pd.bdate_range("2024-01-01", periods=30)
    ics = np.linspace(-0.05, 0.12, 30)
    fig = plot_oos_ic_series(dates, ics, rolling_window=5)
    assert isinstance(fig, Figure)
    plt.close(fig)
