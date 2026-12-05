"""Visualizations for 2nd-order factor interaction heatmaps and OOS IC charts."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def plot_interaction_heatmap(
    matrix: np.ndarray,
    factor_names: Sequence[str] | None = None,
    title: str = "2nd-Order Factor Interactions",
) -> Figure:
    """Plot a symmetric `[K, K]` second-order factor interaction heatmap."""
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("matrix must be square [K, K].")

    k = mat.shape[0]
    labels = list(factor_names) if factor_names is not None else [f"f{i}" for i in range(k)]
    if len(labels) != k:
        raise ValueError("factor_names length must match matrix dimension.")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(mat, cmap="viridis", aspect="auto")
    fig.colorbar(im, ax=ax, label="Mean |d²r̂ / (df_a df_b)|")

    ax.set_xticks(np.arange(k))
    ax.set_yticks(np.arange(k))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(title)

    fig.tight_layout()
    return fig


def plot_oos_ic_series(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    rank_ics: Sequence[float],
    rolling_window: int = 20,
) -> Figure:
    """Plot out-of-sample cross-sectional Rank IC and its rolling mean."""
    if len(dates) == 0 or len(dates) != len(rank_ics):
        raise ValueError("dates and rank_ics must be non-empty and have equal length.")

    ic_series = pd.Series(rank_ics, index=pd.DatetimeIndex(dates), dtype=float)
    rolling = ic_series.rolling(window=rolling_window, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(ic_series.index, ic_series.to_numpy(), color="#a6bddb", alpha=0.7, label="Daily Rank IC")
    ax.plot(
        rolling.index,
        rolling.to_numpy(),
        color="#2b5c8f",
        linewidth=1.8,
        label=f"{rolling_window}D Rolling Mean IC",
    )
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    ax.set_ylabel("Rank IC")
    ax.set_title("Out-of-Sample Cross-Sectional Rank IC")
    ax.legend(frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
