"""Differentiable cross-sectional ranking loss functions."""

from __future__ import annotations

import torch


def pearson_ic(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute mean cross-sectional Pearson Information Coefficient across batch `B`.

    Args:
        preds: Predicted scores `# [B, N]`.
        targets: Forward return targets `# [B, N]`.
        mask: Optional validity mask `# [B, N]` (`True` for tradable assets).
        eps: Numerical stability floor.

    Returns:
        Scalar tensor `# []` equal to mean cross-sectional Pearson correlation.
    """
    if preds.ndim != 2 or targets.ndim != 2:
        raise ValueError("preds and targets must have shape [B, N].")

    if mask is None:
        valid = torch.ones_like(preds, dtype=torch.bool)
    else:
        valid = mask.to(dtype=torch.bool)

    weights = valid.to(dtype=preds.dtype)
    counts = weights.sum(dim=-1, keepdim=True)  # [B, 1]
    safe_counts = counts.clamp(min=1.0)

    pred_mean = (preds * weights).sum(dim=-1, keepdim=True) / safe_counts
    targ_mean = (targets * weights).sum(dim=-1, keepdim=True) / safe_counts

    dx = (preds - pred_mean) * weights  # [B, N]
    dy = (targets - targ_mean) * weights  # [B, N]

    cov = (dx * dy).sum(dim=-1)  # [B]
    var_x = (dx * dx).sum(dim=-1)
    var_y = (dy * dy).sum(dim=-1)

    denom = torch.sqrt(var_x * var_y + eps * eps).clamp(min=eps)
    corr = cov / denom  # [B]

    valid_rows = (counts.squeeze(-1) >= 2.0) & (var_y > eps)
    if not valid_rows.any():
        return preds.sum() * 0.0
    return corr[valid_rows].mean()


def pearson_ic_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Minimize negative cross-sectional Pearson IC."""
    return -pearson_ic(preds=preds, targets=targets, mask=mask, eps=eps)
