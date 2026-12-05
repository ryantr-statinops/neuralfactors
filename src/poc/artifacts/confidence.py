"""Calibrated out-of-sample confidence estimation separated from raw alpha scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr


@dataclass
class ConfidenceEstimator:
    """Estimate calibrated prediction confidence in `[0.0, 1.0]` from cross-sectional separation.

    Unlike raw `alpha_score`, confidence is shift-invariant across a cross-section and
    scaled by out-of-sample rank reliability (`oos_reliability`).
    """

    method: str = "rank_dispersion"
    oos_reliability: float = 0.5
    temperature: float = 1.0

    def fit(
        self,
        oos_scores: np.ndarray,
        oos_targets: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> ConfidenceEstimator:
        """Calibrate `oos_reliability` from historical out-of-sample Rank IC."""
        scores = np.asarray(oos_scores, dtype=np.float64)
        targets = np.asarray(oos_targets, dtype=np.float64)
        if scores.ndim != 2 or targets.shape != scores.shape:
            raise ValueError("oos_scores and oos_targets must have identical 2D shape [T, N].")

        m = np.ones_like(scores, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        ics: list[float] = []
        for i in range(scores.shape[0]):
            valid = m[i] & np.isfinite(scores[i]) & np.isfinite(targets[i])
            if valid.sum() < 3:
                continue
            rho, _ = spearmanr(scores[i, valid], targets[i, valid])
            if np.isfinite(rho):
                ics.append(float(rho))

        if ics:
            mean_ic = float(np.mean(ics))
            # Map mean OOS Rank IC smoothly into [0.2, 0.95] reliability factor
            self.oos_reliability = float(np.clip(0.5 + 2.0 * mean_ic, 0.2, 0.95))
        return self

    def estimate(
        self,
        scores: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return calibrated confidence in `[0.0, 1.0]` for 1D `[N]` or 2D `[B, N]` scores."""
        arr = np.asarray(scores, dtype=np.float64)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
            m = (
                np.ones_like(arr, dtype=bool)
                if mask is None
                else np.asarray(mask, dtype=bool)[None, :]
            )
        elif arr.ndim == 2:
            m = np.ones_like(arr, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        else:
            raise ValueError(f"Expected 1D or 2D scores, got shape {arr.shape}.")

        conf = np.zeros_like(arr, dtype=np.float64)
        for i in range(arr.shape[0]):
            valid = m[i] & np.isfinite(arr[i])
            if valid.sum() < 2:
                continue
            vals = arr[i, valid]
            std = float(np.std(vals))
            if std <= 1e-8:
                continue
            z_abs = np.abs(vals - float(np.mean(vals))) / std
            # Bounded separation confidence modulated by calibrated OOS reliability
            sep = 1.0 - np.exp(-z_abs / max(self.temperature, 1e-6))
            conf[i, valid] = np.clip(sep * self.oos_reliability, 0.0, 1.0)

        return conf[0] if was_1d else conf

    def to_dict(self) -> dict[str, float | str]:
        return {
            "method": self.method,
            "oos_reliability": float(self.oos_reliability),
            "temperature": float(self.temperature),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, float | str]) -> ConfidenceEstimator:
        return cls(
            method=str(payload.get("method", "rank_dispersion")),
            oos_reliability=float(payload.get("oos_reliability", 0.5)),
            temperature=float(payload.get("temperature", 1.0)),
        )
