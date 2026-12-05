"""Cross-sectional factor normalization strictly within each timestamp t."""

from __future__ import annotations

import numpy as np
import pandas as pd

from neuralfactor.data.schema import validate_factor_panel


def cross_sectional_zscore(
    panel: pd.DataFrame,
    clip_sigma: float | None = 3.0,
    eps: float = 1e-8,
) -> pd.DataFrame:
    """Standardize each factor column across assets present on each date `t`.

    Args:
        panel: Factor DataFrame indexed by `["date", "ticker"]`.
        clip_sigma: Symmetric z-score clipping threshold (None disables clipping).
        eps: Floor for cross-sectional standard deviation to avoid division by zero.
    """
    validate_factor_panel(panel)
    if clip_sigma is not None and clip_sigma <= 0:
        raise ValueError("clip_sigma must be positive when provided.")

    def _normalize_group(group: pd.DataFrame) -> pd.DataFrame:
        mean = group.mean(axis=0, skipna=True)
        std = group.std(axis=0, ddof=0, skipna=True)
        # Degenerate cross-sections (std <= eps or single asset) map to 0.0 where finite.
        safe_std = std.where(std > eps, np.nan)
        z = (group - mean) / safe_std
        z = z.where(~(group.notna() & safe_std.isna()), 0.0)
        if clip_sigma is not None:
            z = z.clip(lower=-clip_sigma, upper=clip_sigma)
        return z

    return panel.groupby(level="date", group_keys=False).apply(_normalize_group)
