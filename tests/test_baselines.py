"""Unit tests for LinearRidgeBaseline (A0) and MLPBaseline (A1)."""

import pytest
import torch

from neuralfactor.models.baselines import LinearRidgeBaseline, MLPBaseline


@pytest.mark.quick
def test_linear_ridge_closed_form_recovers_signal_and_respects_mask():
    torch.manual_seed(42)
    x = torch.randn(10, 6, 3)
    true_w = torch.tensor([1.5, -0.8, 0.4])
    y = (x @ true_w) + 0.1
    mask = torch.ones((10, 6), dtype=torch.bool)
    mask[:, -1] = False
    y[:, -1] = 100.0  # Masked outlier must be ignored

    model = LinearRidgeBaseline(num_factors=3).fit_closed_form(x, y, mask=mask, l2_reg=1e-4)
    preds = model(x, mask=mask)

    assert preds.shape == (10, 6)
    assert torch.all(preds[:, -1] == 0.0)
    assert torch.allclose(preds[:, :-1], y[:, :-1], atol=1e-3)


@pytest.mark.quick
def test_mlp_baseline_forward_shape_and_gradients():
    model = MLPBaseline(num_factors=6, hidden_dims=(32, 16), dropout=0.1)
    x = torch.randn(2, 9, 6, requires_grad=True)
    mask = torch.ones((2, 9), dtype=torch.bool)
    mask[0, 0] = False

    scores = model(x, mask=mask)
    assert scores.shape == (2, 9)
    assert scores[0, 0].item() == 0.0
    scores.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
