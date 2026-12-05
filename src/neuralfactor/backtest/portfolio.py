"""Cost- and turnover-penalized convex portfolio optimizer."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def optimize_portfolio_weights(
    alpha_scores: np.ndarray,
    cov_matrix: np.ndarray | None = None,
    prev_weights: np.ndarray | None = None,
    risk_aversion: float = 1.0,
    turnover_penalty: float = 0.5,
    cost_bps: float = 10.0,
    max_leverage: float = 1.0,
    max_position: float = 0.20,
    dollar_neutral: bool = True,
    long_only: bool = False,
) -> np.ndarray:
    """Solve for target portfolio weights maximizing cost- and risk-adjusted alpha.

    Uses split trade variables `delta_w = u - v` (`u >= 0, v >= 0`) so the L1
    transaction-cost and turnover penalty is exact and smooth for SLSQP.
    """
    alpha = np.asarray(alpha_scores, dtype=np.float64)
    if alpha.ndim != 1 or alpha.size == 0:
        raise ValueError("alpha_scores must be a non-empty 1D array.")

    n = alpha.size
    cov = (
        np.eye(n, dtype=np.float64)
        if cov_matrix is None
        else np.asarray(cov_matrix, dtype=np.float64)
    )
    if cov.shape != (n, n):
        raise ValueError(f"cov_matrix must have shape ({n}, {n}), got {cov.shape}.")

    w_prev = (
        np.zeros(n, dtype=np.float64)
        if prev_weights is None
        else np.asarray(prev_weights, dtype=np.float64)
    )
    if w_prev.shape != (n,):
        raise ValueError(f"prev_weights must have shape ({n},), got {w_prev.shape}.")

    cost_rate = cost_bps / 10_000.0
    l1_coeff = turnover_penalty + cost_rate

    def _split_to_w(uv: np.ndarray) -> np.ndarray:
        return w_prev + uv[:n] - uv[n:]

    def objective(uv: np.ndarray) -> float:
        w = _split_to_w(uv)
        utility = float(w @ alpha) - 0.5 * risk_aversion * float(w @ cov @ w)
        l1_pen = l1_coeff * float(np.sum(uv))
        return -(utility - l1_pen)

    def objective_jac(uv: np.ndarray) -> np.ndarray:
        w = _split_to_w(uv)
        grad_w = -(alpha - risk_aversion * (cov @ w))
        grad_u = grad_w + l1_coeff
        grad_v = -grad_w + l1_coeff
        return np.concatenate([grad_u, grad_v])

    constraints: list[dict] = []
    if dollar_neutral:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda uv: float(np.sum(_split_to_w(uv))),
            }
        )

    # Position bounds: lower <= w_prev + u - v <= upper
    lb_w = 0.0 if long_only else -max_position
    ub_w = max_position
    constraints.append(
        {
            "type": "ineq",
            "fun": lambda uv: ub_w - _split_to_w(uv),
        }
    )
    constraints.append(
        {
            "type": "ineq",
            "fun": lambda uv: _split_to_w(uv) - lb_w,
        }
    )
    # Gross leverage bound: sum(|w|) <= max_leverage (smooth sqrt approximation)
    constraints.append(
        {
            "type": "ineq",
            "fun": lambda uv: max_leverage - float(np.sum(np.sqrt(_split_to_w(uv) ** 2 + 1e-12))),
        }
    )

    bounds = [(0.0, 2.0 * max_leverage)] * (2 * n)
    uv0 = np.zeros(2 * n, dtype=np.float64)

    res = minimize(
        objective,
        uv0,
        jac=objective_jac,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )

    w_opt = _split_to_w(res.x)
    if dollar_neutral:
        w_opt = w_opt - np.mean(w_opt)
    w_opt = np.clip(w_opt, lb_w, ub_w)
    gross = float(np.sum(np.abs(w_opt)))
    if gross > max_leverage and gross > 0:
        w_opt = w_opt * (max_leverage / gross)
    return w_opt
