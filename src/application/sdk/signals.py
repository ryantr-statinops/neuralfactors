"""Score-to-signal transformation converting percentiles and confidence to discrete signals."""

from __future__ import annotations

import numpy as np


def generate_signals(
    percentiles: np.ndarray,
    confidence: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    top_quantile: float = 0.2,
    bottom_quantile: float = 0.2,
    min_confidence: float = 0.0,
) -> np.ndarray:
    """Map cross-sectional percentiles `[0, 1]` into `'LONG'`, `'SHORT'`, or `'NEUTRAL'`."""
    if not (0.0 < top_quantile < 0.5) or not (0.0 < bottom_quantile < 0.5):
        raise ValueError("top_quantile and bottom_quantile must be in (0.0, 0.5).")
    if top_quantile + bottom_quantile > 1.0:
        raise ValueError("top_quantile + bottom_quantile must not exceed 1.0.")
    if not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be in [0.0, 1.0].")

    pct = np.asarray(percentiles, dtype=np.float64)
    valid = np.isfinite(pct)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    if confidence is not None:
        conf = np.asarray(confidence, dtype=np.float64)
        valid = valid & (conf >= min_confidence)

    signals = np.full(pct.shape, "NEUTRAL", dtype="<U7")
    long_mask = valid & (pct >= (1.0 - top_quantile - 1e-12))
    short_mask = valid & (pct <= (bottom_quantile + 1e-12))

    signals[long_mask] = "LONG"
    signals[short_mask] = "SHORT"
    return signals
