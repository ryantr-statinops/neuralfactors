"""Unit tests for net-of-cost backtest tearsheet and cost sensitivity plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from poc.backtest.metrics import evaluate_backtest
from poc.viz.backtest import plot_backtest_tearsheet, plot_cost_sensitivity, plot_pareto_scatter


@pytest.mark.quick
def test_plot_backtest_tearsheet_and_cost_sensitivity():
    dates = pd.bdate_range("2024-01-01", periods=10)
    weights = np.tile([0.25, -0.25], (10, 1))
    returns = np.tile([0.01, -0.002], (10, 1))
    report = evaluate_backtest(weights, returns, cost_bps=10.0)

    fig1 = plot_backtest_tearsheet(dates, report)
    assert isinstance(fig1, Figure)
    plt.close(fig1)

    fig2 = plot_cost_sensitivity([0.0, 10.0, 22.0], {"A0": [1.0, 0.7, 0.3], "A3": [1.5, 1.3, 1.0]})
    assert isinstance(fig2, Figure)
    plt.close(fig2)


@pytest.mark.quick
def test_plot_pareto_scatter_returns_figure():
    df = pd.DataFrame(
        [
            {"variant": "linear_ridge", "cost_bps": 0.0, "turnover": 0.1, "sharpe": 0.5},
            {"variant": "dcn_film", "cost_bps": 10.0, "turnover": 0.2, "sharpe": 1.2},
        ]
    )
    fig = plot_pareto_scatter(df)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    plt.close(fig)
