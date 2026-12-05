"""Unit tests for cost- and turnover-penalized QP portfolio optimization."""

import numpy as np
import pytest

from neuralfactor.backtest.portfolio import optimize_portfolio_weights


@pytest.mark.quick
def test_qp_optimizer_satisfies_dollar_neutrality_and_bounds():
    alpha = np.array([1.5, 0.8, 0.2, -0.3, -1.0, -1.2])
    w = optimize_portfolio_weights(
        alpha_scores=alpha,
        risk_aversion=1.0,
        turnover_penalty=0.05,
        cost_bps=10.0,
        max_leverage=1.0,
        max_position=0.20,
        dollar_neutral=True,
    )

    assert abs(float(np.sum(w))) <= 1e-6
    assert np.all(np.abs(w) <= 0.20 + 1e-6)
    assert float(np.sum(np.abs(w))) <= 1.0 + 1e-6
    # Highest alpha gets positive weight, lowest gets negative weight
    assert w[0] > 0.0
    assert w[-1] < 0.0


@pytest.mark.quick
def test_qp_optimizer_turnover_penalty_reduces_trading():
    alpha = np.array([0.6, 0.4, -0.4, -0.6])
    prev = np.array([0.2, 0.1, -0.1, -0.2])

    w_low_pen = optimize_portfolio_weights(alpha, prev_weights=prev, turnover_penalty=0.0)
    w_high_pen = optimize_portfolio_weights(alpha, prev_weights=prev, turnover_penalty=2.0)

    turn_low = float(np.sum(np.abs(w_low_pen - prev)))
    turn_high = float(np.sum(np.abs(w_high_pen - prev)))
    assert turn_high <= turn_low + 1e-6
