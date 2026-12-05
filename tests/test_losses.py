"""Unit tests for differentiable cross-sectional ranking losses."""

import pytest
import torch

from neuralfactor.models.losses import (
    pearson_ic,
    pearson_ic_loss,
    soft_rank_spearman,
    soft_rank_spearman_loss,
)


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


@pytest.mark.quick
def test_soft_rank_spearman_loss_monotonic_robust_to_outliers():
    # Non-linear monotonic transformation with an outlier in targets
    preds = torch.tensor([[1.0, 2.0, 3.0, 4.0, -10.0]], requires_grad=True)
    targets = torch.tensor([[0.01, 0.02, 0.04, 5.0, 100.0]])
    mask = torch.tensor([[True, True, True, True, False]])

    rho = soft_rank_spearman(preds, targets, mask=mask, temperature=0.05)
    loss = soft_rank_spearman_loss(preds, targets, mask=mask, temperature=0.05)

    assert rho.item() > 0.95
    assert loss.item() < -0.95

    loss.backward()
    assert preds.grad is not None
    assert preds.grad[0, 4].item() == 0.0
    assert torch.isfinite(preds.grad).all()
