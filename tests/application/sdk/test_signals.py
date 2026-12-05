"""Unit tests for discrete LONG/SHORT/NEUTRAL signal generation."""

import numpy as np
import pytest

from neuralfactor.alpha.signals import generate_signals


@pytest.mark.quick
def test_generate_signals_respects_quantiles_confidence_and_mask():
    pcts = np.array([[1.0, 0.75, 0.5, 0.25, 0.0, 1.0]])
    conf = np.array([[0.8, 0.8, 0.8, 0.8, 0.2, 0.9]])
    mask = np.array([[True, True, True, True, True, False]])

    # min_confidence=0.5 suppresses index 4 (SHORT candidate); mask=False suppresses index 5
    sigs = generate_signals(
        percentiles=pcts,
        confidence=conf,
        mask=mask,
        top_quantile=0.2,
        bottom_quantile=0.2,
        min_confidence=0.5,
    )
    assert sigs.tolist() == [["LONG", "NEUTRAL", "NEUTRAL", "NEUTRAL", "NEUTRAL", "NEUTRAL"]]
