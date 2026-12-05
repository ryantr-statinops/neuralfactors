"""Unit tests for CrossSectionalDataset and PyTorch DataLoader batching."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from neuralfactor.data.dataset import CrossSectionalDataset


@pytest.mark.quick
def test_cross_sectional_dataset_shapes_mask_and_loader():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    tickers = ["IWM", "QQQ", "SPY"]
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])

    factors = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 1.1, np.nan, 3.1, np.nan, np.nan, 1.0],
            "f2": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        },
        index=index,
    )
    labels = pd.Series([0.01, 0.02, -0.01, 0.03, 0.01, -0.02, 0.01, 0.02, 0.03], index=index)
    context = pd.DataFrame({"vol": [0.1, 0.2, 0.3]}, index=pd.DatetimeIndex(dates, name="date"))

    # Day 3 has only 1 valid asset (SPY), so it should be dropped when min_valid_assets=2.
    ds = CrossSectionalDataset(
        factor_panel=factors,
        labels=labels,
        context_frame=context,
        min_valid_assets=2,
    )
    assert len(ds) == 2
    assert ds.tickers == ["IWM", "QQQ", "SPY"]

    loader = DataLoader(ds, batch_size=1, shuffle=False)
    batches = list(loader)
    assert len(batches) == 2

    b1 = batches[1]
    assert b1["x"].shape == (1, 3, 2)
    assert b1["y"].shape == (1, 3)
    assert b1["mask"].shape == (1, 3)
    assert b1["z"].shape == (1, 1)
    assert b1["x"].dtype == torch.float32
    assert b1["mask"].dtype == torch.bool
    assert b1["mask"].tolist() == [[True, False, True]]
    assert b1["x"][0, 1].tolist() == [0.0, 0.0]
    assert b1["y"][0, 1].item() == 0.0
