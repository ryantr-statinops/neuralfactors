"""Net-of-cost backtest tearsheet and transaction-cost sensitivity visualizations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from poc.backtest.metrics import BacktestReport


def plot_backtest_tearsheet(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    report: BacktestReport,
) -> Figure:
    """Plot net/gross equity curves, underwater drawdown, and per-rebalance turnover."""
    dt_index = pd.DatetimeIndex(dates)
    if len(dt_index) != len(report.net_returns):
        raise ValueError("dates length must match report.net_returns.")

    gross_eq = np.cumprod(1.0 + report.gross_returns)
    net_eq = np.cumprod(1.0 + report.net_returns)
    peak = np.maximum.accumulate(np.maximum(net_eq, 1e-12))
    drawdown = (net_eq / peak) - 1.0

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(dt_index, gross_eq, label="Gross Equity", color="#7570b3", linestyle="--")
    axes[0].plot(dt_index, net_eq, label="Net Equity", color="#1b9e77", linewidth=1.8)
    axes[0].set_ylabel("Wealth ($1)")
    axes[0].set_title(
        f"Net-of-Cost Tearsheet | Sharpe={report.sharpe:.2f} | "
        f"Breakeven={report.breakeven_cost_bps:.1f} bps"
    )
    axes[0].legend(frameon=False)

    axes[1].fill_between(dt_index, drawdown, 0.0, color="#d95f02", alpha=0.45)
    axes[1].set_ylabel("Drawdown")
    axes[1].set_title(f"Underwater Drawdown (Max={report.max_drawdown:.1%})")

    axes[2].bar(dt_index, report.turnovers, color="#2b5c8f", alpha=0.8)
    axes[2].set_ylabel("Turnover")
    axes[2].set_title(f"One-Way Turnover (Mean={report.turnover:.2f})")

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_cost_sensitivity(
    cost_grid_bps: Sequence[float],
    sharpe_by_model: Mapping[str, Sequence[float]],
) -> Figure:
    """Plot net Sharpe ratio across transaction cost tiers for ablation variants."""
    if not cost_grid_bps or not sharpe_by_model:
        raise ValueError("cost_grid_bps and sharpe_by_model must be non-empty.")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, sharpes in sharpe_by_model.items():
        ax.plot(cost_grid_bps, sharpes, marker="o", label=name)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    ax.set_xlabel("One-Way Cost (bps)")
    ax.set_ylabel("Net Sharpe Ratio")
    ax.set_title("Transaction Cost Sensitivity Across Ablation Models")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_pareto_scatter(ablation_df: pd.DataFrame) -> Figure:
    """Plot Turnover vs. Net Sharpe Pareto scatter across variants and cost tiers."""
    required = {"variant", "cost_bps", "turnover", "sharpe"}
    if not required <= set(ablation_df.columns) or ablation_df.empty:
        raise ValueError("ablation_df must contain non-empty variant, cost_bps, turnover, sharpe.")

    markers = ("o", "s", "^", "D", "v")
    costs = sorted(ablation_df["cost_bps"].unique())
    variants = list(dict.fromkeys(ablation_df["variant"].tolist()))
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for v_idx, variant in enumerate(variants):
        color = cmap(v_idx % 10)
        sub = ablation_df.loc[ablation_df["variant"] == variant]
        for c_idx, cost in enumerate(costs):
            pt = sub.loc[sub["cost_bps"] == cost]
            if pt.empty:
                continue
            x = float(pt["turnover"].iloc[0])
            y = float(pt["sharpe"].iloc[0])
            label = f"{variant} ({int(round(float(cost)))} bps)"
            ax.scatter(x, y, color=color, marker=markers[c_idx % len(markers)], s=70, label=label)
            ax.annotate(
                f"{variant}@{int(round(float(cost)))}",
                (x, y),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )

    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Mean One-Way Turnover")
    ax.set_ylabel("Net Sharpe Ratio")
    ax.set_title("Turnover vs. Net Sharpe Pareto Frontier (A0-A4)")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    return fig
