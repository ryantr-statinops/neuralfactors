"""PyTorch CrossSectionalDataset yielding aligned [N, K] factor cross-sections."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from neuralfactor.data.schema import validate_context_frame, validate_factor_panel


class CrossSectionalDataset(Dataset):
    """Cross-sectional dataset where each sample corresponds to a single trading date `t`.

    With `DataLoader(dataset, batch_size=1)`, batches have shapes:
    - `x`: `[B, N, K]` (`float32`)
    - `y`: `[B, N]` (`float32`)
    - `mask`: `[B, N]` (`bool`)
    - `z`: `[B, M]` (`float32`) when `context_frame` is provided
    """

    def __init__(
        self,
        factor_panel: pd.DataFrame,
        labels: pd.Series,
        context_frame: pd.DataFrame | None = None,
        factor_columns: Sequence[str] | None = None,
        context_columns: Sequence[str] | None = None,
        min_valid_assets: int = 2,
    ) -> None:
        if min_valid_assets < 1:
            raise ValueError("min_valid_assets must be >= 1.")

        validate_factor_panel(factor_panel, factor_columns=factor_columns)
        f_cols = list(factor_columns) if factor_columns is not None else list(factor_panel.columns)

        all_dates = pd.DatetimeIndex(
            factor_panel.index.get_level_values("date").unique()
        ).sort_values()
        tickers = sorted(factor_panel.index.get_level_values("ticker").unique().tolist())

        full_index = pd.MultiIndex.from_product([all_dates, tickers], names=["date", "ticker"])
        aligned_x = factor_panel[f_cols].reindex(full_index)
        aligned_y = labels.reindex(full_index)

        n_dates, n_assets, n_factors = len(all_dates), len(tickers), len(f_cols)
        x_arr = aligned_x.to_numpy(dtype=np.float32).reshape(n_dates, n_assets, n_factors)
        y_arr = aligned_y.to_numpy(dtype=np.float32).reshape(n_dates, n_assets)

        valid_mask = np.isfinite(x_arr).all(axis=-1) & np.isfinite(y_arr)
        keep_date = valid_mask.sum(axis=-1) >= min_valid_assets

        if not keep_date.any():
            raise ValueError("No dates satisfy min_valid_assets with finite factors and labels.")

        self.dates = all_dates[keep_date]
        self.tickers = tickers
        self.factor_columns = f_cols

        kept_mask = valid_mask[keep_date]
        self.x = torch.tensor(
            np.where(kept_mask[..., None], x_arr[keep_date], 0.0), dtype=torch.float32
        )  # [T, N, K]
        self.y = torch.tensor(
            np.where(kept_mask, y_arr[keep_date], 0.0), dtype=torch.float32
        )  # [T, N]
        self.mask = torch.tensor(kept_mask, dtype=torch.bool)  # [T, N]

        self.z: torch.Tensor | None = None
        self.context_columns: list[str] = []
        if context_frame is not None:
            validate_context_frame(context_frame, context_columns=context_columns)
            c_cols = (
                list(context_columns)
                if context_columns is not None
                else list(context_frame.columns)
            )
            aligned_ctx = context_frame[c_cols].reindex(self.dates)
            if aligned_ctx.isna().any().any():
                raise ValueError("Context frame contains missing values for valid dataset dates.")
            self.context_columns = c_cols
            self.z = torch.tensor(
                aligned_ctx.to_numpy(dtype=np.float32), dtype=torch.float32
            )  # [T, M]

    def __len__(self) -> int:
        return len(self.dates)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        item: dict[str, torch.Tensor | str] = {
            "x": self.x[idx],  # [N, K]
            "y": self.y[idx],  # [N]
            "mask": self.mask[idx],  # [N]
            "date": self.dates[idx].strftime("%Y-%m-%d"),
        }
        if self.z is not None:
            item["z"] = self.z[idx]  # [M]
        return item
