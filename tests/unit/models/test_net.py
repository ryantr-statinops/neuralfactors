"""Unit tests for composite NeuralFactorNet variants A2, A3, and A4."""

import pytest
import torch

from neuralfactor.models.net import NeuralFactorNet


@pytest.mark.quick
@pytest.mark.parametrize(
    ("use_film", "mlp_hidden_dims"),
    [
        (False, ()),  # A2: dcn_only
        (True, ()),  # A3: dcn_film
        (True, (32, 16)),  # A4: neuralfactor_full
    ],
)
def test_neuralfactor_net_variants_forward_and_backward(use_film, mlp_hidden_dims):
    model = NeuralFactorNet(
        num_factors=6,
        context_dim=3,
        num_cross_layers=2,
        film_hidden_dims=(16,),
        mlp_hidden_dims=mlp_hidden_dims,
        dropout=0.1,
        use_film=use_film,
    )
    x = torch.randn(2, 9, 6, requires_grad=True)
    z = torch.randn(2, 3) if use_film else None
    mask = torch.ones((2, 9), dtype=torch.bool)
    mask[1, -1] = False

    scores, gamma, beta = model.forward_with_diagnostics(x, z=z, mask=mask)
    assert scores.shape == (2, 9)
    assert scores.dtype == torch.float32
    assert scores[1, -1].item() == 0.0
    if use_film:
        assert gamma is not None and gamma.shape == (2, 6)
        assert beta is not None and beta.shape == (2, 6)
    else:
        assert gamma is None and beta is None

    scores.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
