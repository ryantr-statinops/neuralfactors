"""Net-of-cost backtest performance metrics and breakeven transaction cost analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr


@dataclass(frozen=True)
class BacktestReport:
    """Summary metrics and time series from a net-of-cost portfolio simulation."""

    sharpe: float
    rank_ic: float
    turnover: float
    max_drawdown: float
    breakeven_cost_bps: float
    total_net_return: float
    net_returns: np.ndarray
    gross_returns: np.ndarray
    turnovers: np.ndarray


def compute_sharpe(returns: np.ndarray, periods_per_year: float = 52.0) -> float:
    """Compute annualized Sharpe ratio."""
    r = np.asarray(returns, dtype=np.float64)
    if r.size < 2:
        return 0.0
    std = float(np.std(r, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(r) / std * np.sqrt(periods_per_year))


def compute_max_drawdown(returns: np.ndarray) -> float:
    """Compute maximum drawdown (non-positive fraction, e.g. -0.15 for -15%)."""
    r = np.asarray(returns, dtype=np.float64)
    if r.size == 0:
        return 0.0
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.maximum(wealth, 1e-12))
    drawdowns = (wealth / peak) - 1.0
    return float(np.min(drawdowns))


def compute_turnovers(weights_history: np.ndarray) -> np.ndarray:
    """Compute per-period one-way turnover ||w_t - w_{t-1}||_1 starting from zero weights."""
    w = np.asarray(weights_history, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError("weights_history must have shape [T, N].")
    prev = np.vstack([np.zeros((1, w.shape[1]), dtype=np.float64), w[:-1]])
    return np.sum(np.abs(w - prev), axis=1)


def compute_breakeven_cost_bps(gross_returns: np.ndarray, turnovers: np.ndarray) -> float:
    """Compute one-way transaction cost (bps) at which cumulative net return equals zero."""
    total_turn = float(np.sum(turnovers))
    if total_turn <= 1e-12:
        return 0.0
    return float(10_000.0 * np.sum(gross_returns) / total_turn)


def compute_mean_rank_ic(
    scores: np.ndarray,
    realized_returns: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Compute mean cross-sectional Spearman Rank IC across timestamps."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(realized_returns, dtype=np.float64)
    m = np.ones_like(s, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    ics: list[float] = []
    for t in range(s.shape[0]):
        valid = m[t] & np.isfinite(s[t]) & np.isfinite(y[t])
        if valid.sum() < 3:
            continue
        rho, _ = spearmanr(s[t, valid], y[t, valid])
        if np.isfinite(rho):
            ics.append(float(rho))
    return float(np.mean(ics)) if ics else 0.0


def evaluate_backtest(
    weights_history: np.ndarray,
    realized_returns: np.ndarray,
    scores: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    cost_bps: float = 10.0,
    periods_per_year: float = 52.0,
) -> BacktestReport:
    """Evaluate net-of-cost strategy metrics from target weights and asset returns."""
    w = np.asarray(weights_history, dtype=np.float64)
    r = np.asarray(realized_returns, dtype=np.float64)
    if w.ndim != 2 or w.shape != r.shape:
        raise ValueError(
            "weights_history and realized_returns must have identical 2D shape [T, N]."
        )

    gross = np.sum(w * r, axis=1)
    turnovers = compute_turnovers(w)
    net = gross - (cost_bps / 10_000.0) * turnovers

    rank_ic = compute_mean_rank_ic(scores, r, mask=mask) if scores is not None else 0.0
    total_net = float(np.prod(1.0 + net) - 1.0)

    return BacktestReport(
        sharpe=compute_sharpe(net, periods_per_year=periods_per_year),
        rank_ic=rank_ic,
        turnover=float(np.mean(turnovers)),
        max_drawdown=compute_max_drawdown(net),
        breakeven_cost_bps=compute_breakeven_cost_bps(gross, turnovers),
        total_net_return=total_net,
        net_returns=net,
        gross_returns=gross,
        turnovers=turnovers,
    )
