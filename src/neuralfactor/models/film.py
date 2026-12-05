"""Feature-wise Linear Modulation (FiLM) layer for regime-conditional factor gating."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "gelu":
        return nn.GELU()
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported smooth activation '{name}'. Use 'gelu', 'tanh', or 'silu'.")


class FiLMGenerator(nn.Module):
    """Generate per-factor scale (gamma) and shift (beta) parameters from macro context Z_t.

    Follows the model I/O contract:
    - Input `z`: `[B, M]`
    - Output `(gamma, beta)`: each `[B, K]`
    """

    def __init__(
        self,
        context_dim: int,
        num_factors: int,
        hidden_dims: Sequence[int] = (32, 32),
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        if context_dim < 1 or num_factors < 1:
            raise ValueError("context_dim and num_factors must be >= 1.")

        self.context_dim = context_dim
        self.num_factors = num_factors

        layers: list[nn.Module] = []
        in_dim = context_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(_make_activation(activation))
            in_dim = h_dim

        self.backbone = nn.Sequential(*layers) if layers else nn.Identity()
        self.head = nn.Linear(in_dim, 2 * num_factors)

        # Initialize near identity modulation (gamma ~ 1, beta ~ 0) for stable early training.
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias[:num_factors].fill_(1.0)
            self.head.bias[num_factors:].zero_()

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(gamma, beta)` of shape `[B, K]` from context `z` of shape `[B, M]`."""
        if z.ndim != 2 or z.shape[-1] != self.context_dim:
            raise ValueError(f"Expected z shape [B, {self.context_dim}], got {tuple(z.shape)}.")
        hidden = self.backbone(z)  # [B, D]
        params = self.head(hidden)  # [B, 2*K]
        gamma, beta = params.split(self.num_factors, dim=-1)
        return gamma, beta

    def modulate(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply FiLM modulation `gamma * x + beta` across `[B, N, K]` asset factors."""
        if x.ndim != 3 or x.shape[-1] != self.num_factors:
            raise ValueError(f"Expected x shape [B, N, {self.num_factors}], got {tuple(x.shape)}.")
        gamma, beta = self.forward(z)
        x_mod = gamma.unsqueeze(1) * x + beta.unsqueeze(1)  # [B, N, K]
        return x_mod, gamma, beta
