"""Validate market OHLCV coverage, causal factor warmup, and cross-sectional readiness."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import yaml

from poc.data.dataset import CrossSectionalDataset
from poc.data.loader import compute_forward_returns, load_market_panel, load_yield_spread
from poc.factors.normalizer import cross_sectional_zscore
from poc.factors.registry import compute_context_panel, compute_factor_panel


def validate_dataset_pipeline(
    market_data: str | Path,
    dataset_config: str | Path = "configs/dataset.yaml",
    factors_config: str | Path = "configs/factors.yaml",
    context_data: str | Path | None = None,
    corr_threshold: float = 0.90,
) -> dict[str, object]:
    """Run data, factor, and CrossSectionalDataset readiness checks."""
    with open(dataset_config, encoding="utf-8") as fh:
        ds_cfg = yaml.safe_load(fh) or {}
    with open(factors_config, encoding="utf-8") as fh:
        fac_cfg = yaml.safe_load(fh) or {}

    uni = ds_cfg.get("universe", {})
    lbl = ds_cfg.get("labels", {})
    norm_cfg = fac_cfg.get("normalization", {})
    price_field = str(uni.get("price_field", "adj_close"))

    panel = load_market_panel(
        market_data,
        tickers=uni.get("tickers"),
        start=uni.get("start"),
        end=uni.get("end"),
    )
    asset_cols = list((fac_cfg.get("asset_factors") or {}).keys()) or None
    context_cols = list((fac_cfg.get("context_factors") or {}).keys()) or None

    raw_factors = compute_factor_panel(panel, factor_columns=asset_cols, price_field=price_field)
    norm_factors = cross_sectional_zscore(
        raw_factors, clip_sigma=float(norm_cfg.get("clip_sigma", 3.0))
    )
    labels = compute_forward_returns(
        panel,
        horizon_days=int(lbl.get("horizon_days", 5)),
        price_field=price_field,
        return_type=str(lbl.get("return_type", "log")),
    )

    yield_spread = load_yield_spread(context_data) if context_data else None
    context = compute_context_panel(
        panel,
        context_columns=context_cols,
        price_field=price_field,
        yield_spread=yield_spread,
    )

    dataset = CrossSectionalDataset(
        factor_panel=norm_factors,
        labels=labels,
        context_frame=context,
    )

    corr_matrix = norm_factors.corr().abs()
    high_corr_pairs: list[tuple[str, str, float]] = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_matrix.iloc[i, j])
            if val >= corr_threshold:
                high_corr_pairs.append((cols[i], cols[j], round(val, 4)))

    return {
        "n_rows": len(panel),
        "n_tickers": len(dataset.tickers),
        "tickers": dataset.tickers,
        "valid_dates": len(dataset),
        "date_start": str(dataset.dates.min().date()),
        "date_end": str(dataset.dates.max().date()),
        "n_factors": len(dataset.factor_columns),
        "n_context": len(dataset.context_columns),
        "high_corr_pairs": high_corr_pairs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for dataset and factor readiness validation."""
    parser = argparse.ArgumentParser(description="Validate NeuralFactor dataset & factor panel.")
    parser.add_argument("--market-data", default="data/raw", help="Path to OHLCV file or dir.")
    parser.add_argument("--context-data", default=None, help="Optional yield spread parquet/csv.")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--factors-config", default="configs/factors.yaml")
    parser.add_argument("--corr-threshold", type=float, default=0.90)
    args = parser.parse_args(argv)

    report = validate_dataset_pipeline(
        market_data=args.market_data,
        dataset_config=args.dataset_config,
        factors_config=args.factors_config,
        context_data=args.context_data,
        corr_threshold=args.corr_threshold,
    )
    for key, val in report.items():
        print(f"{key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
