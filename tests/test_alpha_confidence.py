"""Unit tests for calibrated OOS confidence estimation."""

import numpy as np
import pytest

from neuralfactor.alpha.confidence import ConfidenceEstimator


@pytest.mark.quick
def test_confidence_estimator_bounded_shift_invariant_and_calibrated():
    rng = np.random.default_rng(42)
    oos_scores = rng.standard_normal((20, 6))
    oos_targets = 0.5 * oos_scores + 0.1 * rng.standard_normal((20, 6))

    est = ConfidenceEstimator().fit(oos_scores, oos_targets)
    assert est.oos_reliability > 0.5

    scores = np.array([[1.0, 2.0, 3.0, 4.0, 100.0]])
    mask = np.array([[True, True, True, True, False]])
    c1 = est.estimate(scores, mask=mask)
    c2 = est.estimate(scores + 50.0, mask=mask)

    assert np.all((c1 >= 0.0) & (c1 <= 1.0))
    assert c1[0, 4] == 0.0
    # Shift invariance across cross-section (separated from raw score magnitude)
    assert np.allclose(c1, c2)
    assert not np.allclose(c1[0, :4], scores[0, :4])
