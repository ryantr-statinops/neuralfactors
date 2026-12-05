"""Smoke tests for A0-A4 training, walk-forward evaluation, and pruning gate."""

import numpy as np
import pandas as pd
import pytest

from neuralfactor.data.splitter import PurgedGroupTimeSeriesSplit
from neuralfactor.engine.evaluator import run_walk_forward_ablation


@pytest.mark.quick
def test_walk_forward_ablation_smoke_a0_to_a4():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=50)
    tickers = ["SPY", "QQQ", "IWM", "XLF", "XLK"]
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])

    x = rng.standard_normal((len(index), 4))
    # Embed non-linear interaction signal: f0 * f1
    y = 0.01 * (x[:, 0] * x[:, 1]) + 0.002 * rng.standard_normal(len(index))

    factor_panel = pd.DataFrame(x, index=index, columns=["f0", "f1", "f2", "f3"]).sort_index()
    labels = pd.Series(y, index=index, name="fwd_return_5d").sort_index()
    context = pd.DataFrame(
        rng.standard_normal((len(dates), 2)),
        index=pd.DatetimeIndex(dates, name="date"),
        columns=["z0", "z1"],
    )

    splitter = PurgedGroupTimeSeriesSplit(
        train_days=25, test_days=10, purge_days=5, embargo_days=2, horizon_days=5
    )
    summary = run_walk_forward_ablation(
        factor_panel=factor_panel,
        labels=labels,
        context_frame=context,
        splitter=splitter,
        cost_tiers_bps=(0.0, 10.0),
        default_cost_bps=10.0,
        epochs=3,
        seed=42,
    )

    assert len(summary.results_table) == 5 * 2
    assert summary.results_table["sharpe"].notna().all()
    assert summary.recommended_model in {"dcn_film", "neuralfactor_full"}
    assert isinstance(summary.prune_mlp, bool)
