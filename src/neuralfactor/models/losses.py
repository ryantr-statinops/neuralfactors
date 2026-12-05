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


def soft_rank(
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Compute differentiable pairwise-sigmoid soft ranks along the asset dimension."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive.")
    if values.ndim != 2:
        raise ValueError("values must have shape [B, N].")

    valid = torch.ones_like(values, dtype=torch.bool) if mask is None else mask.to(dtype=torch.bool)
    pair_mask = (valid.unsqueeze(-1) & valid.unsqueeze(-2)).to(dtype=values.dtype)  # [B, N, N]
    diff = values.unsqueeze(-1) - values.unsqueeze(-2)  # [B, N, N]
    # Clamp scaled differences to avoid sigmoid saturation/NaNs on extreme outliers
    scaled = torch.clamp(diff / temperature, min=-40.0, max=40.0)
    probs = torch.sigmoid(scaled) * pair_mask
    # Subtract 0.5 for the self-comparison diagonal entry (sigmoid(0) = 0.5)
    ranks = probs.sum(dim=-1) - 0.5 * valid.to(dtype=values.dtype)
    return ranks * valid.to(dtype=values.dtype)


def _exact_ranks(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute exact 0-based cross-sectional ranks for non-differentiable targets."""
    valid = torch.ones_like(values, dtype=torch.bool) if mask is None else mask.to(dtype=torch.bool)
    # Place invalid elements at -inf so valid ranks stay contiguous from 0..n_valid-1
    sentinel = torch.finfo(values.dtype).min
    masked_vals = torch.where(valid, values, torch.full_like(values, sentinel))
    order = masked_vals.argsort(dim=-1)
    ranks = torch.zeros_like(values)
    ranks.scatter_(
        -1,
        order,
        torch.arange(values.shape[-1], dtype=values.dtype, device=values.device).expand_as(values),
    )
    # Shift by number of invalid entries so valid ranks start at 0
    n_invalid = (~valid).sum(dim=-1, keepdim=True).to(dtype=values.dtype)
    return (ranks - n_invalid) * valid.to(dtype=values.dtype)


def soft_rank_spearman(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    temperature: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute differentiable cross-sectional Soft-Rank Spearman correlation."""
    pred_ranks = soft_rank(preds, mask=mask, temperature=temperature)
    targ_ranks = _exact_ranks(targets, mask=mask)
    return pearson_ic(preds=pred_ranks, targets=targ_ranks, mask=mask, eps=eps)


def soft_rank_spearman_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    temperature: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Minimize negative differentiable Soft-Rank Spearman correlation."""
    return -soft_rank_spearman(
        preds=preds,
        targets=targets,
        mask=mask,
        temperature=temperature,
        eps=eps,
    )
