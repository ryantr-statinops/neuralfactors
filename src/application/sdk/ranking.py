"""Cross-sectional ranking and percentile conversion for alpha scores."""

from __future__ import annotations

import numpy as np


def rank_cross_section(
    scores: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 1D `[N]` or 2D `[B, N]` alpha scores into 1-based ranks and percentiles.

    Rank `1` corresponds to the highest `alpha_score`, and percentile `1.0` corresponds
    to the top-ranked asset (`0.0` for the lowest-ranked asset, or `0.5` when only one
    valid asset is present). Masked-out positions receive `rank=0` and `percentile=nan`.
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim == 1:
        m = np.ones_like(arr, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        ranks, pcts = _rank_single_row(arr, m)
        return ranks, pcts
    if arr.ndim == 2:
        m = np.ones_like(arr, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        ranks_out = np.zeros_like(arr, dtype=np.int64)
        pcts_out = np.full_like(arr, np.nan, dtype=np.float64)
        for i in range(arr.shape[0]):
            r, p = _rank_single_row(arr[i], m[i])
            ranks_out[i] = r
            pcts_out[i] = p
        return ranks_out, pcts_out
    raise ValueError(f"Expected 1D or 2D scores, got shape {arr.shape}.")


def _rank_single_row(scores: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ranks = np.zeros(scores.shape[0], dtype=np.int64)
    pcts = np.full(scores.shape[0], np.nan, dtype=np.float64)

    valid_idx = np.flatnonzero(valid & np.isfinite(scores))
    n_valid = len(valid_idx)
    if n_valid == 0:
        return ranks, pcts

    # Descending order so rank 1 = highest alpha_score
    order = valid_idx[np.argsort(-scores[valid_idx], kind="mergesort")]
    ranks[order] = np.arange(1, n_valid + 1, dtype=np.int64)
    if n_valid == 1:
        pcts[order] = 0.5
    else:
        pcts[order] = 1.0 - (np.arange(n_valid, dtype=np.float64) / (n_valid - 1))
    return ranks, pcts
