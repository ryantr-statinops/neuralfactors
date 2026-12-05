"""Unit tests for BaseDataAdapter and DataFrameAdapter."""

import pandas as pd
import pytest
import torch

from neuralfactor.data.adapters import DataFrameAdapter


@pytest.mark.quick
def test_dataframe_adapter_handles_flat_inputs_and_missing_assets():
    factors = pd.DataFrame(
        {
            "date": ["2024-01-03", "2024-01-02", "2024-01-02", "2024-01-03"],
            "ticker": ["SPY", "SPY", "QQQ", "QQQ"],
            "f1": [1.2, 1.0, 2.0, float("nan")],
            "f2": [0.5, 0.4, 0.8, 0.9],
        }
    )
    context = pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "vol_regime": [-0.5, 0.2],
        }
    )

    adapted = DataFrameAdapter().adapt(
        factors=factors,
        context=context,
        factor_columns=["f1", "f2"],
        context_columns=["vol_regime"],
    )

    assert adapted.tickers == ["QQQ", "SPY"]
    assert adapted.x.shape == (2, 2, 2)
    assert adapted.x.dtype == torch.float32
    assert adapted.z is not None and adapted.z.shape == (2, 1)
    assert adapted.mask.dtype == torch.bool
    # On 2024-01-03, QQQ (index 0) has NaN in f1 so its mask must be False and value zeroed.
    assert adapted.mask.tolist() == [[True, True], [False, True]]
    assert adapted.x[1, 0, 0].item() == 0.0


@pytest.mark.quick
def test_dataframe_adapter_enforces_as_of_cutoff():
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), ["QQQ", "SPY"]],
        names=["date", "ticker"],
    )
    factors = pd.DataFrame({"f1": range(6)}, index=index, dtype=float)
    adapted = DataFrameAdapter().adapt(factors=factors, as_of="2024-01-03")
    assert len(adapted.dates) == 2
    assert adapted.dates.max() == pd.Timestamp("2024-01-03")
