"""Diagnostic visualizations for purged walk-forward splits and factor panels."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from neuralfactor.data.splitter import FoldSplit


def plot_purged_splits(folds: Sequence[FoldSplit]) -> Figure:
    """Plot train, purge, test, and embargo intervals for each walk-forward fold."""
    if not folds:
        raise ValueError("folds must be non-empty.")

    fig, ax = plt.subplots(figsize=(10, max(3.0, 0.7 * len(folds) + 1.0)))
    segments = [
        ("train_dates", "Train", "#2b5c8f"),
        ("purge_dates", "Purge", "#d95f02"),
        ("test_dates", "Test", "#1b9e77"),
        ("embargo_dates", "Embargo", "#7570b3"),
    ]
    seen_labels: set[str] = set()

    for fold in folds:
        y = fold.fold_id
        for attr, label, color in segments:
            dates = getattr(fold, attr)
            if len(dates) == 0:
                continue
            start = mdates.date2num(dates[0].to_pydatetime())
            width = max(1.0, mdates.date2num(dates[-1].to_pydatetime()) - start + 1.0)
            legend_label = label if label not in seen_labels else None
            seen_labels.add(label)
            ax.barh(y, width, left=start, height=0.6, color=color, label=legend_label)

    ax.xaxis_date()
    ax.set_yticks([fold.fold_id for fold in folds])
    ax.set_yticklabels([f"Fold {fold.fold_id}" for fold in folds])
    ax.set_xlabel("Date")
    ax.set_title("Purged & Embargoed Walk-Forward Folds")
    ax.legend(loc="upper left", ncol=4, frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_factor_distributions(factor_panel: pd.DataFrame) -> Figure:
    """Plot cross-sectional factor distributions across all columns."""
    cols = list(factor_panel.columns)
    if not cols:
        raise ValueError("factor_panel must have at least one column.")

    n_cols = len(cols)
    n_rows = (n_cols + 1) // 2 if n_cols > 1 else 1
    n_plot_cols = 2 if n_cols > 1 else 1
    fig, axes = plt.subplots(n_rows, n_plot_cols, figsize=(10, 3.0 * n_rows))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for idx, col in enumerate(cols):
        ax = axes_list[idx]
        values = factor_panel[col].dropna().to_numpy()
        ax.hist(values, bins=30, color="#2b5c8f", alpha=0.85, edgecolor="white")
        ax.set_title(col)
        ax.set_ylabel("Count")

    for idx in range(n_cols, len(axes_list)):
        axes_list[idx].set_visible(False)

    fig.suptitle("Standardized Factor Distributions")
    fig.tight_layout()
    return fig
