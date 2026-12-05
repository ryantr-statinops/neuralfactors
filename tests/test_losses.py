"""Unit tests for differentiable cross-sectional ranking losses."""

import pytest
import torch

from neuralfactor.models.losses import pearson_ic, pearson_ic_loss


@pytest.mark.quick
def test_pearson_ic_loss_perfect_positive_and_negative_with_mask():
    preds = torch.tensor([[1.0, 2.0, 3.0, 999.0]], requires_grad=True)
    targets = torch.tensor([[0.01, 0.02, 0.03, -50.0]])
    mask = torch.tensor([[True, True, True, False]])

    ic = pearson_ic(preds, targets, mask=mask)
    loss = pearson_ic_loss(preds, targets, mask=mask)

    assert ic.shape == ()
    assert ic.item() == pytest.approx(1.0, abs=1e-5)
    assert loss.item() == pytest.approx(-1.0, abs=1e-5)

    loss.backward()
    assert preds.grad is not None
    # Masked-out element must receive zero gradient
    assert preds.grad[0, 3].item() == 0.0
    assert torch.isfinite(preds.grad).all()
