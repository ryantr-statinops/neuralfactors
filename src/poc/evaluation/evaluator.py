"""Walk-forward OOS evaluation, QP backtesting, and A0-A4 ablation runner."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from poc.backtest.metrics import compute_mean_rank_ic, evaluate_backtest
from poc.backtest.portfolio import optimize_portfolio_weights
from poc.data.dataset import CrossSectionalDataset
from poc.data.splitter import PurgedGroupTimeSeriesSplit
from poc.evaluation.trainer import ABLATION_VARIANTS, build_variant_model, train_model
from poc.tracking.mlflow_logger import BaseExperimentLogger


@dataclass(frozen=True)
class AblationSummary:
    """Comparative net-of-cost metrics across ablation variants and pruning verdict."""

    results_table: pd.DataFrame
    prune_mlp: bool
    recommended_model: str
    pruning_reason: str


@torch.no_grad()
def predict_dataset(
    model: torch.nn.Module,
    dataset: CrossSectionalDataset,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a `CrossSectionalDataset`, returning `(scores, targets, mask)`."""
    model.eval()
    x = dataset.x.to(device)
    z = dataset.z.to(device) if dataset.z is not None else None
    mask = dataset.mask.to(device)
    scores = model(x, z=z, mask=mask).detach().cpu().numpy()
    targets = dataset.y.detach().cpu().numpy()
    mask_np = dataset.mask.detach().cpu().numpy()
    return scores, targets, mask_np


def simulate_qp_backtest(
    scores: np.ndarray,
    realized_returns: np.ndarray,
    mask: np.ndarray,
    cost_bps: float = 10.0,
    risk_aversion: float = 1.0,
    turnover_penalty: float = 0.5,
    max_leverage: float = 1.0,
    max_position: float = 0.20,
    dollar_neutral: bool = True,
    long_only: bool = False,
    periods_per_year: float = 252.0,
):
    """Run sequential QP optimization and return `BacktestReport`."""
    t_steps, n_assets = scores.shape
    weights = np.zeros((t_steps, n_assets), dtype=np.float64)
    prev_w = np.zeros(n_assets, dtype=np.float64)

    for t in range(t_steps):
        valid = mask[t]
        if valid.sum() < 2:
            weights[t] = 0.0
            continue
        w_valid = optimize_portfolio_weights(
            alpha_scores=scores[t, valid],
            prev_weights=prev_w[valid],
            risk_aversion=risk_aversion,
            turnover_penalty=turnover_penalty,
            cost_bps=cost_bps,
            max_leverage=max_leverage,
            max_position=max_position,
            dollar_neutral=dollar_neutral,
            long_only=long_only,
        )
        w_full = np.zeros(n_assets, dtype=np.float64)
        w_full[valid] = w_valid
        weights[t] = w_full
        prev_w = w_full

    clean_returns = np.where(mask, realized_returns, 0.0)
    return evaluate_backtest(
        weights_history=weights,
        realized_returns=clean_returns,
        scores=scores,
        mask=mask,
        cost_bps=cost_bps,
        periods_per_year=periods_per_year,
    )


def run_walk_forward_ablation(
    factor_panel: pd.DataFrame,
    labels: pd.Series,
    context_frame: pd.DataFrame,
    variants: Sequence[str] = ABLATION_VARIANTS,
    splitter: PurgedGroupTimeSeriesSplit | None = None,
    model_cfg: Mapping[str, Any] | None = None,
    backtest_cfg: Mapping[str, Any] | None = None,
    cost_tiers_bps: Sequence[float] = (0.0, 10.0, 22.0),
    default_cost_bps: float = 10.0,
    epochs: int = 15,
    seed: int = 42,
    exp_logger: BaseExperimentLogger | None = None,
) -> AblationSummary:
    """Run purged walk-forward ablation across `variants` and evaluate pruning gate."""
    sp = splitter or PurgedGroupTimeSeriesSplit()
    bt_cfg = dict(backtest_cfg or {})
    opt_cfg = dict(bt_cfg.get("optimizer", {}))

    factor_cols = list(factor_panel.columns)
    context_cols = list(context_frame.columns)
    dates = pd.DatetimeIndex(factor_panel.index.get_level_values("date").unique()).sort_values()
    folds = list(sp.split_dates(dates))
    if not folds:
        raise ValueError("No walk-forward folds generated for the provided date range.")

    rows: list[dict[str, Any]] = []
    for variant in variants:
        oos_scores_list: list[np.ndarray] = []
        oos_targets_list: list[np.ndarray] = []
        oos_masks_list: list[np.ndarray] = []

        run_ctx = (
            exp_logger.start_run(run_name=variant, nested=True)
            if exp_logger is not None
            else nullcontext()
        )
        with run_ctx:
            if exp_logger is not None:
                exp_logger.log_params({"variant": variant, "epochs": epochs})

            for fold in folds:
                train_mask = factor_panel.index.get_level_values("date").isin(fold.train_dates)
                test_mask = factor_panel.index.get_level_values("date").isin(fold.test_dates)

                train_ds = CrossSectionalDataset(
                    factor_panel=factor_panel.loc[train_mask],
                    labels=labels.loc[train_mask],
                    context_frame=context_frame.loc[context_frame.index.isin(fold.train_dates)],
                    factor_columns=factor_cols,
                    context_columns=context_cols,
                )
                test_ds = CrossSectionalDataset(
                    factor_panel=factor_panel.loc[test_mask],
                    labels=labels.loc[test_mask],
                    context_frame=context_frame.loc[context_frame.index.isin(fold.test_dates)],
                    factor_columns=factor_cols,
                    context_columns=context_cols,
                )

                model, kwargs = build_variant_model(
                    variant=variant,
                    num_factors=len(factor_cols),
                    context_dim=len(context_cols),
                    model_cfg=model_cfg,
                )
                trained = train_model(
                    model=model,
                    model_type=variant,
                    model_kwargs=kwargs,
                    train_dataset=train_ds,
                    epochs=epochs,
                    seed=seed + fold.fold_id,
                    device="cpu",
                )
                scores, targets, mask_np = predict_dataset(
                    trained.model, test_ds, device=torch.device("cpu")
                )
                oos_scores_list.append(scores)
                oos_targets_list.append(targets)
                oos_masks_list.append(mask_np)
                if exp_logger is not None:
                    fold_ic = compute_mean_rank_ic(scores, targets, mask_np)
                    exp_logger.log_metrics(
                        {"oos_fold_rank_ic": fold_ic},
                        step=fold.fold_id,
                    )

            all_scores = np.vstack(oos_scores_list)
            all_targets = np.vstack(oos_targets_list)
            all_masks = np.vstack(oos_masks_list)

            for cost_bps in cost_tiers_bps:
                report = simulate_qp_backtest(
                    scores=all_scores,
                    realized_returns=all_targets,
                    mask=all_masks,
                    cost_bps=float(cost_bps),
                    risk_aversion=float(opt_cfg.get("risk_aversion", 1.0)),
                    turnover_penalty=float(opt_cfg.get("turnover_penalty", 0.5)),
                    max_leverage=float(opt_cfg.get("max_leverage", 1.0)),
                    max_position=float(opt_cfg.get("max_position", 0.20)),
                    dollar_neutral=bool(opt_cfg.get("dollar_neutral", True)),
                    long_only=bool(opt_cfg.get("long_only", False)),
                )
                row = {
                    "variant": variant,
                    "cost_bps": float(cost_bps),
                    "sharpe": report.sharpe,
                    "rank_ic": report.rank_ic,
                    "turnover": report.turnover,
                    "max_drawdown": report.max_drawdown,
                    "breakeven_cost_bps": report.breakeven_cost_bps,
                    "total_net_return": report.total_net_return,
                }
                rows.append(row)
                if exp_logger is not None:
                    exp_logger.log_metrics(
                        {
                            "sharpe": report.sharpe,
                            "rank_ic": report.rank_ic,
                            "turnover": report.turnover,
                            "max_drawdown": report.max_drawdown,
                            "breakeven_cost_bps": report.breakeven_cost_bps,
                            "total_net_return": report.total_net_return,
                        },
                        step=int(round(float(cost_bps))),
                    )
                    if float(cost_bps) == float(default_cost_bps):
                        exp_logger.log_metrics(
                            {
                                "net_sharpe_default": report.sharpe,
                                "turnover_default": report.turnover,
                                "rank_ic_default": report.rank_ic,
                                "max_drawdown_default": report.max_drawdown,
                            }
                        )
            print(f"[ablation] finished {variant} ({len(folds)} folds)", flush=True)

    table = pd.DataFrame(rows)
    prune_mlp, rec, reason = _evaluate_pruning_gate(table, default_cost_bps=default_cost_bps)
    return AblationSummary(
        results_table=table,
        prune_mlp=prune_mlp,
        recommended_model=rec,
        pruning_reason=reason,
    )


def _evaluate_pruning_gate(
    table: pd.DataFrame,
    default_cost_bps: float = 10.0,
) -> tuple[bool, str, str]:
    sub = table.loc[table["cost_bps"] == default_cost_bps].set_index("variant")
    if "dcn_film" not in sub.index or "neuralfactor_full" not in sub.index:
        return False, str(sub["sharpe"].idxmax()), "A3/A4 pair not both evaluated."

    a3 = sub.loc["dcn_film"]
    a4 = sub.loc["neuralfactor_full"]
    beats_a3 = (a4["sharpe"] > a3["sharpe"]) and (a4["rank_ic"] > a3["rank_ic"])
    if beats_a3:
        return (
            False,
            "neuralfactor_full",
            f"Retain A4: Sharpe ({a4['sharpe']:.3f} vs {a3['sharpe']:.3f}) and "
            f"Rank IC ({a4['rank_ic']:.4f} vs {a3['rank_ic']:.4f}) improve at {default_cost_bps} bps.",
        )
    return (
        True,
        "dcn_film",
        f"Prune MLP residual (keep A3): A4 did not beat A3 on both net Sharpe "
        f"({a4['sharpe']:.3f} vs {a3['sharpe']:.3f}) and Rank IC "
        f"({a4['rank_ic']:.4f} vs {a3['rank_ic']:.4f}) at {default_cost_bps} bps.",
    )
