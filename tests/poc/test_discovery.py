"""Unit tests for second-order factor interaction discovery."""

import numpy as np
import pytest
import torch

from neuralfactor.engine.discovery import (
    compute_interaction_matrix,
    interaction_matrix_to_dataframe,
)
from neuralfactor.models.net import NeuralFactorNet


@pytest.mark.quick
def test_compute_interaction_matrix_symmetric_and_non_degenerate():
    torch.manual_seed(42)
    model = NeuralFactorNet(
        num_factors=4,
        context_dim=2,
        num_cross_layers=2,
        film_hidden_dims=(8,),
        mlp_hidden_dims=(),
        use_film=True,
    )
    x = torch.randn(3, 5, 4)
    z = torch.randn(3, 2)
    mask = torch.ones((3, 5), dtype=torch.bool)
    mask[0, -1] = False

    matrix = compute_interaction_matrix(model, x, z=z, mask=mask)
    assert matrix.shape == (4, 4)
    assert np.all(matrix >= 0.0)
    assert np.allclose(matrix, matrix.T, atol=1e-6)
    assert float(matrix.sum()) > 0.0

    df = interaction_matrix_to_dataframe(matrix, ["mom", "vol", "rev", "liq"])
    assert list(df.columns) == ["mom", "vol", "rev", "liq"]
    assert list(df.index) == ["mom", "vol", "rev", "liq"]
