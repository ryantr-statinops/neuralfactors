"""Unit tests for PurgedGroupTimeSeriesSplit and leakage guards."""

import pandas as pd
import pytest

from neuralfactor.data.splitter import PurgedGroupTimeSeriesSplit


@pytest.mark.quick
def test_splitter_rejects_purge_smaller_than_horizon():
    with pytest.raises(ValueError, match="purge_days"):
        PurgedGroupTimeSeriesSplit(
            train_days=20,
            test_days=5,
            purge_days=4,
            embargo_days=2,
            horizon_days=5,
        )


@pytest.mark.quick
def test_splitter_enforces_purge_gap_and_embargo_dates():
    dates = pd.bdate_range("2024-01-01", periods=60)
    splitter = PurgedGroupTimeSeriesSplit(
        train_days=20,
        test_days=10,
        purge_days=5,
        embargo_days=4,
        horizon_days=5,
    )
    folds = list(splitter.split_dates(dates))
    assert len(folds) == 3

    for fold in folds:
        # Strict temporal order: train < purge < test < embargo
        assert fold.train_dates.max() < fold.test_dates.min()
        assert len(fold.purge_dates) == 5
        assert fold.train_indices[-1] + 5 + 1 == fold.test_indices[0]
        if len(fold.embargo_dates) > 0:
            assert fold.test_dates.max() < fold.embargo_dates.min()


@pytest.mark.quick
def test_splitter_panel_keeps_cross_sections_grouped():
    dates = pd.bdate_range("2024-01-01", periods=40)
    index = pd.MultiIndex.from_product([dates, ["QQQ", "SPY"]], names=["date", "ticker"])
    panel = pd.DataFrame({"close": range(len(index))}, index=index)

    splitter = PurgedGroupTimeSeriesSplit(
        train_days=20,
        test_days=10,
        purge_days=5,
        embargo_days=5,
        horizon_days=5,
    )
    splits = list(splitter.split(panel))
    assert len(splits) == 1

    train_idx, test_idx = splits[0]
    train_dates = set(panel.iloc[train_idx].index.get_level_values("date"))
    test_dates = set(panel.iloc[test_idx].index.get_level_values("date"))
    assert train_dates.isdisjoint(test_dates)
    assert len(train_idx) == 20 * 2
    assert len(test_idx) == 10 * 2
