"""Unit tests for net-of-cost backtest metrics and breakeven cost."""

import numpy as np
import pytest

from neuralfactor.backtest.metrics import evaluate_backtest


@pytest.mark.quick
def test_evaluate_backtest_computes_net_returns_and_breakeven():
    # 4 periods, 2 assets, constant weights [+0.5, -0.5] after period 0
    weights = np.array(
        [
            [0.5, -0.5],
            [0.5, -0.5],
            [0.5, -0.5],
            [0.5, -0.5],
        ]
    )
    returns = np.array(
        [
            [0.02, 0.00],  # gross = +0.01
            [0.03, 0.01],  # gross = +0.01
            [0.01, -0.01],  # gross = +0.01
            [0.02, 0.00],  # gross = +0.01
        ]
    )
    # Turnovers: [1.0, 0.0, 0.0, 0.0] -> sum=1.0, mean=0.25
    # Sum gross = 0.04 -> breakeven = 10000 * 0.04 / 1.0 = 400 bps
    report = evaluate_backtest(weights, returns, cost_bps=10.0, periods_per_year=52.0)

    assert report.turnover == pytest.approx(0.25)
    assert report.breakeven_cost_bps == pytest.approx(400.0)
    assert report.max_drawdown <= 0.0
    assert report.net_returns[0] == pytest.approx(0.01 - 0.001)
    assert report.sharpe > 0.0
