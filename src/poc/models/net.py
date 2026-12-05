"""Composite NeuralFactorNet architecture (FiLM + DCN-v2 + optional MLP residual)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from neuralfactor.models.dcn import CrossNetwork
from neuralfactor.models.film import FiLMGenerator, _make_activation


class NeuralFactorNet(nn.Module):
    """Regime-conditioned bilinear factor interaction network.

    Supports ablation variants:
    - A2 (`dcn_only`): `use_film=False`, `mlp_hidden_dims=()`
    - A3 (`dcn_film`): `use_film=True`, `mlp_hidden_dims=()`
    - A4 (`neuralfactor_full`): `use_film=True`, `mlp_hidden_dims=(128, 64)`
    """

    def __init__(
        self,
        num_factors: int,
        context_dim: int = 3,
        num_cross_layers: int = 2,
        cross_rank: int | None = None,
        film_hidden_dims: Sequence[int] = (32, 32),
        mlp_hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
        activation: str = "gelu",
        use_film: bool = True,
    ) -> None:
        super().__init__()
        if num_factors < 1:
            raise ValueError("num_factors must be >= 1.")

        self.num_factors = num_factors
        self.context_dim = context_dim
        self.use_film = use_film

        self.film: FiLMGenerator | None = None
        if use_film:
            self.film = FiLMGenerator(
                context_dim=context_dim,
                num_factors=num_factors,
                hidden_dims=film_hidden_dims,
                activation=activation,
            )

        self.cross_net = CrossNetwork(
            num_factors=num_factors,
            num_layers=num_cross_layers,
            cross_rank=cross_rank,
        )

        self.mlp: nn.Sequential | None = None
        head_in_dim = num_factors
        if mlp_hidden_dims:
            layers: list[nn.Module] = []
            in_dim = num_factors
            for h_dim in mlp_hidden_dims:
                layers.append(nn.Linear(in_dim, h_dim))
                layers.append(_make_activation(activation))
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))
                in_dim = h_dim
            self.mlp = nn.Sequential(*layers)
            head_in_dim += in_dim

        self.head = nn.Linear(head_in_dim, 1)

    def forward_with_diagnostics(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Forward pass returning `(scores [B, N], gamma [B, K] | None, beta [B, K] | None)`."""
        if x.ndim != 3 or x.shape[-1] != self.num_factors:
            raise ValueError(f"Expected x shape [B, N, {self.num_factors}], got {tuple(x.shape)}.")

        gamma: torch.Tensor | None = None
        beta: torch.Tensor | None = None
        if self.film is not None:
            if z is None:
                raise ValueError("Context tensor z [B, M] is required when use_film=True.")
            x_mod, gamma, beta = self.film.modulate(x, z)
        else:
            x_mod = x

        h_dcn = self.cross_net(x_mod)  # [B, N, K]
        if self.mlp is not None:
            h_mlp = self.mlp(x_mod)  # [B, N, D]
            combined = torch.cat([h_dcn, h_mlp], dim=-1)
        else:
            combined = h_dcn

        scores = self.head(combined).squeeze(-1)  # [B, N]
        if mask is not None:
            scores = scores.masked_fill(~mask.to(dtype=torch.bool), 0.0)
        return scores, gamma, beta

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute cross-sectional alpha scores `# [B, N]`."""
        scores, _, _ = self.forward_with_diagnostics(x, z=z, mask=mask)
        return scores
