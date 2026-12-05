"""Unit tests for cross-sectional ranking and percentile conversion."""

import numpy as np
import pytest

from neuralfactor.alpha.ranking import rank_cross_section


@pytest.mark.quick
def test_rank_cross_section_2d_with_mask():
    scores = np.array([[0.2, 0.8, 0.5, 100.0], [-0.1, 0.3, 0.0, 0.0]])
    mask = np.array([[True, True, True, False], [True, True, False, False]])

    ranks, pcts = rank_cross_section(scores, mask=mask)
    assert ranks.tolist() == [[3, 1, 2, 0], [2, 1, 0, 0]]
    assert pcts[0, :3].tolist() == pytest.approx([0.0, 1.0, 0.5])
    assert np.isnan(pcts[0, 3])
    assert pcts[1, :2].tolist() == pytest.approx([0.0, 1.0])
