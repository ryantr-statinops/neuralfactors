"""Export Stage 1 data diagnostics and M4 cost-sensitivity tearsheet figures."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from application.cli.main import _prepare_features_from_market
from poc.data.splitter import PurgedGroupTimeSeriesSplit
from poc.tracking.mlflow_logger import create_logger, log_ablation_metrics
from poc.viz.backtest import plot_cost_sensitivity, plot_pareto_scatter
from poc.viz.data import plot_factor_distributions, plot_purged_splits


def main(argv: Sequence[str] | None = None) -> int:
    """Generate PNG tearsheets from ablation CSV and optional market data."""
    parser = argparse.ArgumentParser(description="Export NeuralFactor diagnostic figures.")
    parser.add_argument("--ablation-csv", default="experiments/m4_ablation.csv")
    parser.add_argument("--market-data", default=None, help="Optional OHLCV path for data plots.")
    parser.add_argument("--context-data", default=None)
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--factors-config", default="configs/factors.yaml")
    parser.add_argument("--output-dir", default="experiments/figures")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--tracking-config", default="configs/tracking.yaml")
    parser.add_argument("--run-name", default="m4_tearsheets")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_figures: list[Path] = []

    df = pd.read_csv(args.ablation_csv)
    if {"variant", "cost_bps", "sharpe"} <= set(df.columns):
        pivoted = df.pivot(index="cost_bps", columns="variant", values="sharpe").sort_index()
        cost_grid = [float(c) for c in pivoted.index]
        sharpe_by_model = {str(col): pivoted[col].tolist() for col in pivoted.columns}
        fig = plot_cost_sensitivity(cost_grid, sharpe_by_model)
        cost_fig_path = out_dir / "cost_sensitivity.png"
        fig.savefig(cost_fig_path, dpi=args.dpi)
        plt.close(fig)
        saved_figures.append(cost_fig_path)

    if {"variant", "cost_bps", "turnover", "sharpe"} <= set(df.columns) and not df.empty:
        fig_pareto = plot_pareto_scatter(df)
        pareto_fig_path = out_dir / "pareto_scatter.png"
        fig_pareto.savefig(pareto_fig_path, dpi=args.dpi)
        plt.close(fig_pareto)
        saved_figures.append(pareto_fig_path)

    if args.market_data is not None:
        with open(args.dataset_config, encoding="utf-8") as fh:
            ds_cfg = yaml.safe_load(fh) or {}
        with open(args.factors_config, encoding="utf-8") as fh:
            fac_cfg = yaml.safe_load(fh) or {}

        factor_panel, _, _ = _prepare_features_from_market(
            args.market_data,
            ds_cfg,
            fac_cfg,
            context_path=args.context_data,
        )
        fig_dist = plot_factor_distributions(factor_panel)
        dist_fig_path = out_dir / "factor_distributions.png"
        fig_dist.savefig(dist_fig_path, dpi=args.dpi)
        plt.close(fig_dist)
        saved_figures.append(dist_fig_path)

        sp_cfg = ds_cfg.get("splits", {})
        splitter = PurgedGroupTimeSeriesSplit(
            train_days=int(sp_cfg.get("train_days", 756)),
            test_days=int(sp_cfg.get("test_days", 126)),
            purge_days=int(sp_cfg.get("purge_days", 5)),
            embargo_days=int(sp_cfg.get("embargo_days", 10)),
            horizon_days=int(ds_cfg.get("labels", {}).get("horizon_days", 5)),
        )
        dates = pd.DatetimeIndex(factor_panel.index.get_level_values("date").unique()).sort_values()
        folds = list(splitter.split_dates(dates))
        if folds:
            fig_splits = plot_purged_splits(folds)
            splits_fig_path = out_dir / "purged_splits.png"
            fig_splits.savefig(splits_fig_path, dpi=args.dpi)
            plt.close(fig_splits)
            saved_figures.append(splits_fig_path)

    if args.log_mlflow:
        with open(args.tracking_config, encoding="utf-8") as fh:
            tr_cfg = yaml.safe_load(fh) or {}
        exp_logger = create_logger(tr_cfg.get("tracking", tr_cfg))
        with exp_logger.start_run(run_name=args.run_name):
            log_ablation_metrics(exp_logger, df)
            for fig_path in saved_figures:
                exp_logger.log_artifact(fig_path)

    print(f"Exported figures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
