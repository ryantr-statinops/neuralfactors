"""Purged and embargoed walk-forward time-series splitter."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FoldSplit:
    """Index positions and date boundaries for a single purged walk-forward fold."""

    fold_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    train_dates: pd.DatetimeIndex
    purge_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    embargo_dates: pd.DatetimeIndex


class PurgedGroupTimeSeriesSplit:
    """Walk-forward splitter that purges overlapping label horizons and applies post-test embargo.

    Operates over unique sorted trading dates so all cross-sectional assets on date `t`
    remain grouped in the same split.
    """

    def __init__(
        self,
        train_days: int = 756,
        test_days: int = 126,
        purge_days: int = 5,
        embargo_days: int = 10,
        horizon_days: int = 5,
        step_days: int | None = None,
        expanding: bool = False,
    ) -> None:
        if train_days < 1 or test_days < 1:
            raise ValueError("train_days and test_days must be >= 1.")
        if purge_days < 0 or embargo_days < 0:
            raise ValueError("purge_days and embargo_days must be >= 0.")
        if purge_days < horizon_days:
            raise ValueError(
                f"purge_days ({purge_days}) must be >= horizon_days ({horizon_days}) "
                "to prevent forward-label leakage."
            )
        if step_days is not None and step_days < 1:
            raise ValueError("step_days must be >= 1.")

        self.train_days = train_days
        self.test_days = test_days
        self.purge_days = purge_days
        self.embargo_days = embargo_days
        self.horizon_days = horizon_days
        self.step_days = step_days if step_days is not None else test_days
        self.expanding = expanding

    def split_dates(self, dates: pd.DatetimeIndex | pd.Series) -> Iterator[FoldSplit]:
        """Yield `FoldSplit` objects over unique sorted trading dates."""
        unique_dates = pd.DatetimeIndex(pd.unique(pd.to_datetime(dates))).sort_values()
        n_dates = len(unique_dates)

        test_start = self.train_days + self.purge_days
        fold_id = 0

        while test_start + self.test_days <= n_dates:
            train_end = test_start - self.purge_days  # exclusive
            train_start = 0 if self.expanding else max(0, train_end - self.train_days)
            test_end = test_start + self.test_days  # exclusive
            embargo_end = min(n_dates, test_end + self.embargo_days)

            yield FoldSplit(
                fold_id=fold_id,
                train_indices=np.arange(train_start, train_end, dtype=np.int64),
                test_indices=np.arange(test_start, test_end, dtype=np.int64),
                train_dates=unique_dates[train_start:train_end],
                purge_dates=unique_dates[train_end:test_start],
                test_dates=unique_dates[test_start:test_end],
                embargo_dates=unique_dates[test_end:embargo_end],
            )
            fold_id += 1
            test_start += self.step_days

    def split(self, panel: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield `(train_row_idx, test_row_idx)` integer positions for a MultiIndex panel."""
        if not isinstance(panel.index, pd.MultiIndex) or "date" not in panel.index.names:
            raise ValueError("Panel must have a MultiIndex containing level 'date'.")

        panel_dates = pd.DatetimeIndex(panel.index.get_level_values("date"))
        for fold in self.split_dates(panel_dates):
            train_mask = panel_dates.isin(fold.train_dates)
            test_mask = panel_dates.isin(fold.test_dates)
            yield np.flatnonzero(train_mask), np.flatnonzero(test_mask)
