"""Unit tests for training curve and FiLM diagnostic visualizations."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from neuralfactor.viz.training import plot_film_diagnostics, plot_training_curves


@pytest.mark.quick
def test_plot_training_curves_returns_figure():
    fig = plot_training_curves(
        train_losses=[-0.02, -0.05, -0.08],
        val_losses=[-0.01, -0.03, -0.04],
        val_ics=[0.01, 0.03, 0.04],
    )
    assert isinstance(fig, Figure)
    plt.close(fig)


@pytest.mark.quick
def test_plot_film_diagnostics_returns_figure():
    rng = np.random.default_rng(0)
    gamma = 1.0 + 0.1 * rng.standard_normal((20, 4))
    beta = 0.05 * rng.standard_normal((20, 4))
    fig = plot_film_diagnostics(gamma, beta, factor_names=["mom", "vol", "rev", "liq"])
    assert isinstance(fig, Figure)
    plt.close(fig)
