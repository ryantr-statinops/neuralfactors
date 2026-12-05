"""Diagnostic visualizations for training curves and FiLM gamma/beta modulation."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def plot_training_curves(
    train_losses: Sequence[float],
    val_losses: Sequence[float] | None = None,
    val_ics: Sequence[float] | None = None,
) -> Figure:
    """Plot epoch-level training/validation loss and optional validation IC curves."""
    if not train_losses:
        raise ValueError("train_losses must be non-empty.")

    n_panels = 2 if val_ics is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 4))
    ax_loss = axes[0] if n_panels == 2 else axes

    epochs = np.arange(1, len(train_losses) + 1)
    ax_loss.plot(epochs, train_losses, label="Train Loss", color="#2b5c8f")
    if val_losses is not None:
        ax_loss.plot(
            np.arange(1, len(val_losses) + 1), val_losses, label="Val Loss", color="#d95f02"
        )
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Training & Validation Loss")
    ax_loss.legend(frameon=False)

    if val_ics is not None:
        ax_ic = axes[1]
        ax_ic.plot(np.arange(1, len(val_ics) + 1), val_ics, label="Val Rank IC", color="#1b9e77")
        ax_ic.axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
        ax_ic.set_xlabel("Epoch")
        ax_ic.set_ylabel("IC")
        ax_ic.set_title("Validation Information Coefficient")
        ax_ic.legend(frameon=False)

    fig.tight_layout()
    return fig


def plot_film_diagnostics(
    gamma: np.ndarray,
    beta: np.ndarray,
    factor_names: Sequence[str] | None = None,
) -> Figure:
    """Plot per-factor mean and std of FiLM scale (gamma) and shift (beta) parameters."""
    gamma_arr = np.asarray(gamma, dtype=float)
    beta_arr = np.asarray(beta, dtype=float)
    if gamma_arr.ndim != 2 or beta_arr.shape != gamma_arr.shape:
        raise ValueError("gamma and beta must have identical 2D shape [T, K].")

    n_factors = gamma_arr.shape[1]
    labels = list(factor_names) if factor_names is not None else [f"f{i}" for i in range(n_factors)]
    if len(labels) != n_factors:
        raise ValueError("factor_names length must match gamma.shape[1].")

    x_pos = np.arange(n_factors)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(
        x_pos,
        gamma_arr.mean(axis=0),
        yerr=gamma_arr.std(axis=0),
        color="#2b5c8f",
        alpha=0.85,
        capsize=3,
    )
    axes[0].axhline(1.0, color="#666666", linestyle="--", linewidth=0.8)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(labels, rotation=30, ha="right")
    axes[0].set_title("FiLM Scale (gamma)")

    axes[1].bar(
        x_pos,
        beta_arr.mean(axis=0),
        yerr=beta_arr.std(axis=0),
        color="#d95f02",
        alpha=0.85,
        capsize=3,
    )
    axes[1].axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels, rotation=30, ha="right")
    axes[1].set_title("FiLM Shift (beta)")

    fig.tight_layout()
    return fig
