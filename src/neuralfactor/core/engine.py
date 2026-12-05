"""Reusable AlphaEngine SDK for cross-sectional alpha, ranking, and signal inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from neuralfactor.alpha.confidence import ConfidenceEstimator
from neuralfactor.alpha.ranking import rank_cross_section
from neuralfactor.alpha.signals import generate_signals
from neuralfactor.core.serialization import ArtifactBundle, load_artifact_bundle, resolve_device
from neuralfactor.data.adapters import BaseDataAdapter, DataFrameAdapter
from neuralfactor.factors.context import compute_context_features
from neuralfactor.factors.liquidity import compute_liquidity_factors
from neuralfactor.factors.normalizer import cross_sectional_zscore
from neuralfactor.factors.technical import compute_technical_factors


@dataclass(frozen=True)
class AlphaPredictionRecord:
    """Single `(timestamp, symbol)` prediction matching `engine_output_schema.md`."""

    symbol: str
    timestamp: str
    alpha_score: float
    rank: int
    percentile: float
    signal: str
    confidence: float
    model_version: str


@dataclass(frozen=True)
class AlphaPredictionBatch:
    """Container exposing structured records and tabular views of engine predictions."""

    records: list[AlphaPredictionRecord]

    def to_dataframe(self) -> pd.DataFrame:
        """Return predictions as a pandas DataFrame."""
        if not self.records:
            return pd.DataFrame(
                columns=[
                    "symbol",
                    "timestamp",
                    "alpha_score",
                    "rank",
                    "percentile",
                    "signal",
                    "confidence",
                    "model_version",
                ]
            )
        return pd.DataFrame([asdict(r) for r in self.records])

    def to_dicts(self) -> list[dict[str, Any]]:
        """Return predictions as a list of JSON-serializable dictionaries."""
        return [asdict(r) for r in self.records]

    @property
    def alpha_scores(self) -> pd.DataFrame:
        df = self.to_dataframe()
        return df.pivot(index="timestamp", columns="symbol", values="alpha_score")

    @property
    def ranking(self) -> pd.DataFrame:
        df = self.to_dataframe()
        return df.pivot(index="timestamp", columns="symbol", values="rank")

    @property
    def signals(self) -> pd.DataFrame:
        df = self.to_dataframe()
        return df.pivot(index="timestamp", columns="symbol", values="signal")

    @property
    def confidence(self) -> pd.DataFrame:
        df = self.to_dataframe()
        return df.pivot(index="timestamp", columns="symbol", values="confidence")


class AlphaEngine:
    """High-level inference SDK wrapping model, normalization, ranking, and signals."""

    def __init__(
        self,
        bundle: ArtifactBundle,
        device: str = "auto",
        adapter: BaseDataAdapter | None = None,
    ) -> None:
        self.bundle = bundle
        self.device = resolve_device(device)
        self.bundle.model.to(self.device)
        self.bundle.model.eval()
        self.adapter = adapter if adapter is not None else DataFrameAdapter()

    @classmethod
    def from_pretrained(
        cls,
        artifact_path: str | Path,
        device: str = "auto",
        adapter: BaseDataAdapter | None = None,
    ) -> AlphaEngine:
        """Load an `AlphaEngine` from a serialized artifact directory."""
        bundle = load_artifact_bundle(artifact_path, device=device)
        return cls(bundle=bundle, device=device, adapter=adapter)

    def _build_factors_from_market_data(self, data: pd.DataFrame) -> pd.DataFrame:
        tech = compute_technical_factors(data)
        liq = compute_liquidity_factors(data)
        combined = pd.concat([tech, liq], axis=1)
        missing = [c for c in self.bundle.factor_columns if c not in combined.columns]
        if missing:
            raise ValueError(
                f"Market data pipeline cannot synthesize required factor columns {missing}; "
                "pass `factors=` explicitly."
            )
        return combined[self.bundle.factor_columns]

    @torch.no_grad()
    def predict(
        self,
        data: pd.DataFrame | None = None,
        factors: pd.DataFrame | None = None,
        context: pd.DataFrame | None = None,
        as_of: str | pd.Timestamp | None = None,
        normalize: bool = True,
    ) -> AlphaPredictionBatch:
        """Run cross-sectional inference and return `AlphaPredictionBatch`."""
        if factors is None and data is None:
            raise ValueError("Provide either `factors` or raw OHLCV `data`.")

        factor_df = factors if factors is not None else self._build_factors_from_market_data(data)
        ctx_df = context
        if ctx_df is None and self.bundle.context_columns and data is not None:
            ctx_df = compute_context_features(data)
            valid_ctx_dates = ctx_df.dropna().index
            ctx_df = ctx_df.loc[valid_ctx_dates]
            if isinstance(factor_df.index, pd.MultiIndex) and "date" in factor_df.index.names:
                factor_df = factor_df.loc[
                    factor_df.index.get_level_values("date").isin(valid_ctx_dates)
                ]

        adapted = self.adapter.adapt(
            factors=factor_df,
            context=ctx_df,
            factor_columns=self.bundle.factor_columns,
            context_columns=self.bundle.context_columns or None,
            as_of=as_of,
        )

        if normalize and self.bundle.normalizer_config.get("method") == "cross_sectional_zscore":
            clip_sigma = self.bundle.normalizer_config.get("clip_sigma", 3.0)
            norm_panel = cross_sectional_zscore(
                adapted.factor_panel,
                clip_sigma=float(clip_sigma) if clip_sigma is not None else None,
            )
            adapted = self.adapter.adapt(
                factors=norm_panel,
                context=adapted.context_frame,
                factor_columns=self.bundle.factor_columns,
                context_columns=self.bundle.context_columns or None,
                as_of=as_of,
            )

        x = adapted.x.to(self.device)
        z = adapted.z.to(self.device) if adapted.z is not None else None
        mask = adapted.mask.to(self.device)

        scores_t = self.bundle.model(x, z=z, mask=mask)  # [B, N]
        scores_np = scores_t.detach().cpu().numpy()
        mask_np = adapted.mask.detach().cpu().numpy()

        ranks, pcts = rank_cross_section(scores_np, mask=mask_np)
        conf_est: ConfidenceEstimator = self.bundle.confidence_estimator
        conf = conf_est.estimate(scores_np, mask=mask_np)

        sig_cfg = self.bundle.signal_config
        sigs = generate_signals(
            percentiles=pcts,
            confidence=conf,
            mask=mask_np,
            top_quantile=float(sig_cfg.get("top_quantile", 0.2)),
            bottom_quantile=float(sig_cfg.get("bottom_quantile", 0.2)),
            min_confidence=float(sig_cfg.get("min_confidence", 0.0)),
        )

        records: list[AlphaPredictionRecord] = []
        for b_idx, dt in enumerate(adapted.dates):
            ts_str = dt.strftime("%Y-%m-%d")
            for n_idx, symbol in enumerate(adapted.tickers):
                if not mask_np[b_idx, n_idx]:
                    continue
                records.append(
                    AlphaPredictionRecord(
                        symbol=symbol,
                        timestamp=ts_str,
                        alpha_score=float(scores_np[b_idx, n_idx]),
                        rank=int(ranks[b_idx, n_idx]),
                        percentile=float(pcts[b_idx, n_idx]),
                        signal=str(sigs[b_idx, n_idx]),
                        confidence=float(conf[b_idx, n_idx]),
                        model_version=self.bundle.model_version,
                    )
                )

        return AlphaPredictionBatch(records=records)
