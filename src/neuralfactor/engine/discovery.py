"""Second-order factor interaction discovery via Hessian attribution."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn


def compute_interaction_matrix(
    model: nn.Module,
    x: torch.Tensor,
    z: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute mean absolute second-order cross-derivatives |d^2 r_hat / (df_a df_b)|.

    Args:
        model: Twice-differentiable scoring model accepting `(x, z, mask)`.
        x: Input factor tensor `# [B, N, K]`.
        z: Optional context tensor `# [B, M]`.
        mask: Optional validity mask `# [B, N]`.

    Returns:
        Symmetric interaction matrix of shape `[K, K]` as `float64` NumPy array.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected x shape [B, N, K], got {tuple(x.shape)}.")

    was_training = model.training
    model.eval()
    try:
        x_req = x.detach().clone().requires_grad_(True)
        scores = model(x_req, z=z, mask=mask)  # [B, N]

        if mask is not None:
            valid = mask.to(dtype=torch.bool)
            total_valid = int(valid.sum().item())
            if total_valid == 0:
                raise ValueError("Cannot compute interactions with zero valid observations.")
            target_sum = scores[valid].sum()
        else:
            valid = torch.ones_like(scores, dtype=torch.bool)
            total_valid = scores.numel()
            target_sum = scores.sum()

        first_grad = torch.autograd.grad(target_sum, x_req, create_graph=True)[0]  # [B, N, K]
        k = x_req.shape[-1]
        hessian_abs = torch.zeros((k, k), dtype=torch.float64, device=x_req.device)

        for a in range(k):
            grad_a_sum = first_grad[..., a][valid].sum()
            second_grad = torch.autograd.grad(
                grad_a_sum,
                x_req,
                retain_graph=(a < k - 1),
                allow_unused=True,
            )[0]
            if second_grad is None:
                continue
            hessian_abs[a] = (
                second_grad[valid].abs().sum(dim=0).to(dtype=torch.float64) / total_valid
            )

        matrix = hessian_abs.detach().cpu().numpy()
        return 0.5 * (matrix + matrix.T)
    finally:
        model.train(was_training)


def interaction_matrix_to_dataframe(
    matrix: np.ndarray,
    factor_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Wrap a `[K, K]` interaction matrix into a labeled pandas DataFrame."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square [K, K].")
    k = matrix.shape[0]
    labels = list(factor_names) if factor_names is not None else [f"f{i}" for i in range(k)]
    if len(labels) != k:
        raise ValueError("factor_names length must match matrix dimension.")
    return pd.DataFrame(matrix, index=labels, columns=labels)
