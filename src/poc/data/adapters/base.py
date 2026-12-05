"""Base data adapter interface for converting external inputs into canonical tensors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from neuralfactor.data.schema import validate_context_frame, validate_factor_panel


@dataclass(frozen=True)
class AdaptedInputs:
    """Canonical aligned inputs ready for inference or dataset construction."""

    factor_panel: pd.DataFrame
    context_frame: pd.DataFrame | None
    dates: pd.DatetimeIndex
    tickers: list[str]
    x: torch.Tensor  # [B, N, K] float32
    z: torch.Tensor | None  # [B, M] float32
    mask: torch.Tensor  # [B, N] bool


class BaseDataAdapter(ABC):
    """Abstract adapter mapping external market/factor sources to canonical tensors."""

    @abstractmethod
    def adapt(
        self,
        factors: Any,
        context: Any | None = None,
        factor_columns: Sequence[str] | None = None,
        context_columns: Sequence[str] | None = None,
        as_of: str | pd.Timestamp | None = None,
    ) -> AdaptedInputs:
        """Normalize and validate external inputs up to `as_of` into `AdaptedInputs`."""

    @staticmethod
    def panel_to_tensors(
        factor_panel: pd.DataFrame,
        context_frame: pd.DataFrame | None = None,
        factor_columns: Sequence[str] | None = None,
        context_columns: Sequence[str] | None = None,
    ) -> AdaptedInputs:
        """Convert validated factor and context frames into padded [B, N, K] tensors."""
        validate_factor_panel(factor_panel, factor_columns=factor_columns)
        f_cols = list(factor_columns) if factor_columns is not None else list(factor_panel.columns)

        dates = pd.DatetimeIndex(factor_panel.index.get_level_values("date").unique()).sort_values()
        tickers = sorted(factor_panel.index.get_level_values("ticker").unique().tolist())

        full_index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
        aligned = factor_panel[f_cols].reindex(full_index)

        num_dates, num_assets, num_factors = len(dates), len(tickers), len(f_cols)
        values = aligned.to_numpy(dtype=np.float32).reshape(num_dates, num_assets, num_factors)

        # Valid asset at date t must have finite values across all K factor columns.
        valid_mask = np.isfinite(values).all(axis=-1)
        clean_values = np.where(valid_mask[..., None], values, 0.0).astype(np.float32)

        z_tensor: torch.Tensor | None = None
        validated_ctx: pd.DataFrame | None = None
        if context_frame is not None:
            validate_context_frame(context_frame, context_columns=context_columns)
            c_cols = (
                list(context_columns)
                if context_columns is not None
                else list(context_frame.columns)
            )
            aligned_ctx = context_frame[c_cols].reindex(dates)
            if aligned_ctx.isna().any().any():
                raise ValueError("Context frame is missing values for one or more factor dates.")
            validated_ctx = aligned_ctx
            z_tensor = torch.tensor(aligned_ctx.to_numpy(dtype=np.float32), dtype=torch.float32)

        return AdaptedInputs(
            factor_panel=factor_panel[f_cols],
            context_frame=validated_ctx,
            dates=dates,
            tickers=tickers,
            x=torch.tensor(clean_values, dtype=torch.float32),
            z=z_tensor,
            mask=torch.tensor(valid_mask, dtype=torch.bool),
        )
