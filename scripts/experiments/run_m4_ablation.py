"""Run the M4.4 purged walk-forward ablation (A0-A4 across 0/10/22 bps) with MLflow logging."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import yaml

from application.cli.main import _prepare_features_from_market
from poc.data.splitter import PurgedGroupTimeSeriesSplit
from poc.evaluation.evaluator import run_walk_forward_ablation
from poc.tracking.mlflow_logger import create_logger
from poc.viz.backtest import plot_cost_sensitivity, plot_pareto_scatter


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def main(argv: Sequence[str] | None = None) -> int:
    """Execute full A0-A4 walk-forward ablation and save CSV + pruning verdict."""
    parser = argparse.ArgumentParser(description="Run M4.4 walk-forward ablation study.")
    parser.add_argument("--market-data", default="data/raw")
    parser.add_argument("--context-data", default=None)
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--factors-config", default="configs/factors.yaml")
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--backtest-config", default="configs/backtest.yaml")
    parser.add_argument("--tracking-config", default="configs/tracking.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", default="experiments")
    args = parser.parse_args(argv)

    ds_cfg = _load_yaml(args.dataset_config)
    fac_cfg = _load_yaml(args.factors_config)
    mod_cfg = _load_yaml(args.model_config)
    bt_cfg = _load_yaml(args.backtest_config)
    tr_cfg = _load_yaml(args.tracking_config)

    factor_panel, labels, context = _prepare_features_from_market(
        args.market_data,
        ds_cfg,
        fac_cfg,
        context_path=args.context_data,
    )
    sp_cfg = ds_cfg.get("splits", {})
    splitter = PurgedGroupTimeSeriesSplit(
        train_days=int(sp_cfg.get("train_days", 756)),
        test_days=int(sp_cfg.get("test_days", 126)),
        purge_days=int(sp_cfg.get("purge_days", 5)),
        embargo_days=int(sp_cfg.get("embargo_days", 10)),
        horizon_days=int(ds_cfg.get("labels", {}).get("horizon_days", 5)),
    )

    epochs = int(args.epochs or mod_cfg.get("training", {}).get("epochs", 100))
    seed = int(mod_cfg.get("training", {}).get("seed", 42))

    exp_logger = create_logger(tr_cfg.get("tracking", tr_cfg))
    with exp_logger.start_run(run_name="m4_real_market_ablation"):
        exp_logger.log_params({"epochs": epochs, "seed": seed})
        summary = run_walk_forward_ablation(
            factor_panel=factor_panel,
            labels=labels,
            context_frame=context,
            splitter=splitter,
            model_cfg=mod_cfg.get("model"),
            backtest_cfg=bt_cfg,
            cost_tiers_bps=(0.0, 10.0, 22.0),
            epochs=epochs,
            seed=seed,
            exp_logger=exp_logger,
        )

        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "m4_ablation.csv"
        verdict_path = out_dir / "m4_verdict.txt"

        summary.results_table.to_csv(csv_path, index=False)
        verdict_text = (
            f"recommended_model: {summary.recommended_model}\n"
            f"prune_mlp: {summary.prune_mlp}\n"
            f"pruning_reason: {summary.pruning_reason}\n"
        )
        verdict_path.write_text(verdict_text, encoding="utf-8")
        exp_logger.log_artifact(csv_path)
        exp_logger.log_artifact(verdict_path)

        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        df = summary.results_table
        if {"variant", "cost_bps", "sharpe"} <= set(df.columns) and not df.empty:
            pivoted = df.pivot(index="cost_bps", columns="variant", values="sharpe").sort_index()
            fig_cost = plot_cost_sensitivity(
                [float(c) for c in pivoted.index],
                {str(col): pivoted[col].tolist() for col in pivoted.columns},
            )
            cost_path = fig_dir / "cost_sensitivity.png"
            fig_cost.savefig(cost_path, dpi=150)
            plt.close(fig_cost)
            exp_logger.log_artifact(cost_path)

            fig_pareto = plot_pareto_scatter(df)
            pareto_path = fig_dir / "pareto_scatter.png"
            fig_pareto.savefig(pareto_path, dpi=150)
            plt.close(fig_pareto)
            exp_logger.log_artifact(pareto_path)

    print(summary.results_table.to_string(index=False))
    print(f"\nVerdict -> {summary.recommended_model} (prune_mlp={summary.prune_mlp})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
