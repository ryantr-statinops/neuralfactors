"""Unified command-line interface for NeuralFactor (`train`, `predict`, `evaluate`, `report`)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from application.sdk.confidence import ConfidenceEstimator
from application.sdk.engine import AlphaEngine
from poc.artifacts.serialization import save_artifact_bundle
from poc.data.dataset import CrossSectionalDataset
from poc.data.loader import compute_forward_returns, load_market_panel, load_yield_spread
from poc.data.splitter import PurgedGroupTimeSeriesSplit
from poc.evaluation.evaluator import predict_dataset, run_walk_forward_ablation
from poc.evaluation.trainer import build_variant_model, train_model
from poc.factors.normalizer import cross_sectional_zscore
from poc.factors.registry import compute_context_panel, compute_factor_panel


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _prepare_features_from_market(
    market_path: str | Path,
    dataset_cfg: dict[str, Any],
    factors_cfg: dict[str, Any],
    context_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    uni = dataset_cfg.get("universe", {})
    lbl = dataset_cfg.get("labels", {})
    norm_cfg = factors_cfg.get("normalization", {})

    panel = load_market_panel(
        market_path,
        tickers=uni.get("tickers"),
        start=uni.get("start"),
        end=uni.get("end"),
    )
    price_field = uni.get("price_field", "adj_close")
    asset_cols = list((factors_cfg.get("asset_factors") or {}).keys()) or None
    context_cols = list((factors_cfg.get("context_factors") or {}).keys()) or None

    raw_factors = compute_factor_panel(panel, factor_columns=asset_cols, price_field=price_field)
    factor_panel = cross_sectional_zscore(raw_factors, clip_sigma=norm_cfg.get("clip_sigma", 3.0))
    labels = compute_forward_returns(
        panel,
        horizon_days=int(lbl.get("horizon_days", 5)),
        price_field=price_field,
        return_type=str(lbl.get("return_type", "log")),
    )
    yield_spread = None
    if context_path is not None:
        yield_spread = load_yield_spread(context_path)
    else:
        default_ctx = Path(dataset_cfg.get("paths", {}).get("context", "data/context")) / (
            "yield_spread.parquet"
        )
        if default_ctx.exists():
            yield_spread = load_yield_spread(default_ctx)

    context = compute_context_panel(
        panel,
        context_columns=context_cols,
        price_field=price_field,
        yield_spread=yield_spread,
    )
    return factor_panel, labels, context


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for `neuralfactor` CLI."""
    parser = argparse.ArgumentParser(
        prog="neuralfactor",
        description="NeuralFactor: Nonlinear Alpha Intelligence Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train a model and save an AlphaEngine bundle.")
    p_train.add_argument("--market-data", required=True, help="Path to OHLCV parquet/csv or dir.")
    p_train.add_argument("--context-data", default=None, help="Optional yield spread parquet/csv.")
    p_train.add_argument("--output-dir", required=True, help="Directory for saved artifact bundle.")
    p_train.add_argument("--variant", default="dcn_film", help="Model variant (A0-A4).")
    p_train.add_argument("--model-version", default="v1.0.0", help="Artifact version tag.")
    p_train.add_argument("--dataset-config", default="configs/dataset.yaml")
    p_train.add_argument("--factors-config", default="configs/factors.yaml")
    p_train.add_argument("--model-config", default="configs/model.yaml")
    p_train.add_argument("--epochs", type=int, default=None)

    # predict
    p_pred = sub.add_parser("predict", help="Run AlphaEngine inference on market/factor data.")
    p_pred.add_argument("--artifact-dir", required=True, help="Path to saved AlphaEngine bundle.")
    p_pred.add_argument("--market-data", required=True, help="Path to OHLCV parquet/csv or dir.")
    p_pred.add_argument("--as-of", default=None, help="Optional YYYY-MM-DD point-in-time cutoff.")
    p_pred.add_argument("--output", default=None, help="Optional JSON output path.")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run purged walk-forward ablation across A0-A4.")
    p_eval.add_argument("--market-data", required=True, help="Path to OHLCV parquet/csv or dir.")
    p_eval.add_argument("--context-data", default=None, help="Optional yield spread parquet/csv.")
    p_eval.add_argument("--dataset-config", default="configs/dataset.yaml")
    p_eval.add_argument("--factors-config", default="configs/factors.yaml")
    p_eval.add_argument("--model-config", default="configs/model.yaml")
    p_eval.add_argument("--backtest-config", default="configs/backtest.yaml")
    p_eval.add_argument("--epochs", type=int, default=15)
    p_eval.add_argument("--output", default=None, help="Optional CSV output path.")

    # report
    p_rep = sub.add_parser("report", help="Print or export a markdown summary of an ablation CSV.")
    p_rep.add_argument("--ablation-csv", required=True, help="Path to ablation results CSV.")
    p_rep.add_argument("--output", default=None, help="Optional Markdown report path.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        ds_cfg = _load_yaml(args.dataset_config)
        fac_cfg = _load_yaml(args.factors_config)
        mod_cfg = _load_yaml(args.model_config)
        tr_cfg = mod_cfg.get("training", {})
        loss_cfg = mod_cfg.get("loss", {})
        alpha_cfg = mod_cfg.get("alpha", {})

        factor_panel, labels, context = _prepare_features_from_market(
            args.market_data, ds_cfg, fac_cfg, context_path=args.context_data
        )
        dataset = CrossSectionalDataset(
            factor_panel=factor_panel,
            labels=labels,
            context_frame=context,
        )
        model, kwargs = build_variant_model(
            variant=args.variant,
            num_factors=len(dataset.factor_columns),
            context_dim=len(dataset.context_columns),
            model_cfg=mod_cfg.get("model"),
        )
        res = train_model(
            model=model,
            model_type=args.variant,
            model_kwargs=kwargs,
            train_dataset=dataset,
            loss_name=str(loss_cfg.get("name", "soft_rank_spearman")),
            temperature=float(loss_cfg.get("temperature", 0.1)),
            epochs=int(args.epochs or tr_cfg.get("epochs", 50)),
            batch_size=int(tr_cfg.get("batch_size", 8)),
            lr=float(tr_cfg.get("learning_rate", 1e-3)),
            weight_decay=float(tr_cfg.get("weight_decay", 5e-4)),
            seed=int(tr_cfg.get("seed", 42)),
            device=str(tr_cfg.get("device", "auto")),
        )
        scores, targets, mask_np = predict_dataset(
            res.model, dataset, device=next(res.model.parameters()).device
        )
        conf_est = ConfidenceEstimator(
            method=str(alpha_cfg.get("confidence", {}).get("method", "rank_dispersion"))
        ).fit(scores, targets, mask=mask_np)
        save_artifact_bundle(
            output_dir=args.output_dir,
            model=res.model,
            model_type=res.model_type,
            model_kwargs=res.model_kwargs,
            factor_columns=dataset.factor_columns,
            context_columns=dataset.context_columns,
            model_version=args.model_version,
            normalizer_config=fac_cfg.get("normalization"),
            signal_config=alpha_cfg.get("signals"),
            confidence_estimator=conf_est,
        )
        return 0

    if args.command == "predict":
        engine = AlphaEngine.from_pretrained(args.artifact_dir)
        market_df = load_market_panel(args.market_data)
        batch = engine.predict(data=market_df, as_of=args.as_of)
        payload = json.dumps(batch.to_dicts(), indent=2)
        if args.output:
            Path(args.output).write_text(payload, encoding="utf-8")
        else:
            print(payload)
        return 0

    if args.command == "evaluate":
        ds_cfg = _load_yaml(args.dataset_config)
        fac_cfg = _load_yaml(args.factors_config)
        mod_cfg = _load_yaml(args.model_config)
        bt_cfg = _load_yaml(args.backtest_config)

        factor_panel, labels, context = _prepare_features_from_market(
            args.market_data, ds_cfg, fac_cfg, context_path=args.context_data
        )
        sp_cfg = ds_cfg.get("splits", {})
        splitter = PurgedGroupTimeSeriesSplit(
            train_days=int(sp_cfg.get("train_days", 756)),
            test_days=int(sp_cfg.get("test_days", 126)),
            purge_days=int(sp_cfg.get("purge_days", 5)),
            embargo_days=int(sp_cfg.get("embargo_days", 10)),
            horizon_days=int(ds_cfg.get("labels", {}).get("horizon_days", 5)),
        )
        summary = run_walk_forward_ablation(
            factor_panel=factor_panel,
            labels=labels,
            context_frame=context,
            splitter=splitter,
            model_cfg=mod_cfg.get("model"),
            backtest_cfg=bt_cfg,
            epochs=args.epochs,
        )
        if args.output:
            summary.results_table.to_csv(args.output, index=False)
        else:
            print(summary.results_table.to_string(index=False))
        return 0

    if args.command == "report":
        df = pd.read_csv(args.ablation_csv)
        md = (
            df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)
        )
        if args.output:
            Path(args.output).write_text(md + "\n", encoding="utf-8")
        else:
            print(md)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
