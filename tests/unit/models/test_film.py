"""Unit tests and gradcheck for FiLMGenerator context modulation."""

import pytest
import torch

from neuralfactor.models.film import FiLMGenerator


@pytest.mark.quick
def test_film_generator_shapes_and_identity_init():
    film = FiLMGenerator(context_dim=3, num_factors=6, hidden_dims=(16, 16))
    x = torch.randn(2, 9, 6)
    z = torch.randn(2, 3)

    x_mod, gamma, beta = film.modulate(x, z)
    assert gamma.shape == (2, 6)
    assert beta.shape == (2, 6)
    assert x_mod.shape == (2, 9, 6)
    # Near-identity initialization at step 0
    assert torch.allclose(gamma, torch.ones_like(gamma))
    assert torch.allclose(beta, torch.zeros_like(beta))
    assert torch.allclose(x_mod, x)


@pytest.mark.quick
def test_film_generator_gradcheck():
    film = FiLMGenerator(context_dim=2, num_factors=3, hidden_dims=(8,)).double()
    x = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
    z = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(lambda x_, z_: film.modulate(x_, z_)[0], (x, z))
