"""Explicit bilinear Deep & Cross Network (DCN-v2) layers preserving factor dimension K."""

from __future__ import annotations

import torch
from torch import nn


class CrossLayer(nn.Module):
    """Single DCN-v2 cross layer: x_{l+1} = x_0 * (W x_l + b) + x_l."""

    def __init__(self, num_factors: int, cross_rank: int | None = None) -> None:
        super().__init__()
        if num_factors < 1:
            raise ValueError("num_factors must be >= 1.")
        if cross_rank is not None and cross_rank < 1:
            raise ValueError("cross_rank must be >= 1 when provided.")

        self.num_factors = num_factors
        self.cross_rank = cross_rank

        if cross_rank is None:
            self.proj: nn.Module = nn.Linear(num_factors, num_factors, bias=True)
            nn.init.normal_(self.proj.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(self.proj.bias)
        else:
            v_proj = nn.Linear(num_factors, cross_rank, bias=False)
            u_proj = nn.Linear(cross_rank, num_factors, bias=True)
            nn.init.normal_(v_proj.weight, mean=0.0, std=1e-2)
            nn.init.normal_(u_proj.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(u_proj.bias)
            self.proj = nn.Sequential(v_proj, u_proj)

    def forward(self, x0: torch.Tensor, x_l: torch.Tensor) -> torch.Tensor:
        """Apply one bilinear cross step preserving shape `[..., K]`."""
        return x0 * self.proj(x_l) + x_l


class CrossNetwork(nn.Module):
    """Stacked DCN-v2 cross layers supporting full-rank and low-rank factorizations."""

    def __init__(
        self,
        num_factors: int,
        num_layers: int = 2,
        cross_rank: int | None = None,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1.")
        self.num_factors = num_factors
        self.num_layers = num_layers
        self.cross_rank = cross_rank
        self.layers = nn.ModuleList(
            [CrossLayer(num_factors=num_factors, cross_rank=cross_rank) for _ in range(num_layers)]
        )

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        """Compute cross-network representation `# [B, N, K]` from `# [B, N, K]`."""
        if x0.shape[-1] != self.num_factors:
            raise ValueError(f"Expected last dimension {self.num_factors}, got {x0.shape[-1]}.")
        x_l = x0
        for layer in self.layers:
            x_l = layer(x0, x_l)
        return x_l
