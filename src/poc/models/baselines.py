"""Baseline cross-sectional models (A0: linear_ridge, A1: mlp_baseline)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from neuralfactor.models.film import _make_activation


class LinearRidgeBaseline(nn.Module):
    """A0 linear additive baseline supporting gradient training or closed-form Ridge fit."""

    def __init__(self, num_factors: int) -> None:
        super().__init__()
        if num_factors < 1:
            raise ValueError("num_factors must be >= 1.")
        self.num_factors = num_factors
        self.linear = nn.Linear(num_factors, 1)

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict cross-sectional scores `# [B, N]` from asset factors `# [B, N, K]`."""
        del z  # Linear baseline ignores macro context
        scores = self.linear(x).squeeze(-1)  # [B, N]
        if mask is not None:
            scores = scores.masked_fill(~mask.to(dtype=torch.bool), 0.0)
        return scores

    @torch.no_grad()
    def fit_closed_form(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        mask: torch.Tensor | None = None,
        l2_reg: float = 1.0,
    ) -> LinearRidgeBaseline:
        """Fit Ridge regression weights `(X^T X + l2 I)^{-1} X^T y` on valid observations."""
        if x.ndim != 3 or y.ndim != 2:
            raise ValueError("Expected x of shape [B, N, K] and y of shape [B, N].")
        flat_x = x.reshape(-1, self.num_factors)
        flat_y = y.reshape(-1)
        if mask is not None:
            valid = mask.reshape(-1).to(dtype=torch.bool)
            flat_x = flat_x[valid]
            flat_y = flat_y[valid]

        n_obs = flat_x.shape[0]
        if n_obs == 0:
            raise ValueError("No valid observations available for Ridge fit.")

        ones = torch.ones((n_obs, 1), dtype=flat_x.dtype, device=flat_x.device)
        design = torch.cat([flat_x, ones], dim=-1)  # [M, K+1]
        reg = torch.eye(self.num_factors + 1, dtype=flat_x.dtype, device=flat_x.device) * l2_reg
        reg[-1, -1] = 0.0  # Do not penalize intercept

        lhs = design.T @ design + reg
        rhs = design.T @ flat_y
        beta = torch.linalg.solve(lhs, rhs)
        self.linear.weight.copy_(beta[:-1].unsqueeze(0))
        self.linear.bias.copy_(beta[-1:])
        return self


class MLPBaseline(nn.Module):
    """A1 non-linear black-box MLP baseline over asset factors X_{i,t}."""

    def __init__(
        self,
        num_factors: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        if num_factors < 1:
            raise ValueError("num_factors must be >= 1.")
        self.num_factors = num_factors

        layers: list[nn.Module] = []
        in_dim = num_factors
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(_make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict cross-sectional scores `# [B, N]` from asset factors `# [B, N, K]`."""
        del z  # MLP baseline ignores macro context
        scores = self.net(x).squeeze(-1)  # [B, N]
        if mask is not None:
            scores = scores.masked_fill(~mask.to(dtype=torch.bool), 0.0)
        return scores
