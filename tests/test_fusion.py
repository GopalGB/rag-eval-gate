"""Fusion math on fake scores (the reranker model itself is not needed for these)."""

import numpy as np
import pytest

from evalgate.fusion import blend, zscore


def test_zscore_has_zero_mean_and_unit_std():
    z = zscore(np.array([1.0, 2.0, 3.0, 4.0]))
    assert z.mean() == pytest.approx(0.0)
    assert z.std() == pytest.approx(1.0)


def test_zscore_of_constant_vector_is_zero_not_nan():
    assert np.all(zscore(np.array([5.0, 5.0, 5.0])) == 0.0)


def test_blend_endpoints_pick_one_signal():
    ce = np.array([0.0, 1.0, 2.0])
    bm = np.array([2.0, 1.0, 0.0])
    assert np.argsort(-blend(ce, bm, 1.0)).tolist() == [2, 1, 0]
    assert np.argsort(-blend(ce, bm, 0.0)).tolist() == [0, 1, 2]


def test_blend_half_is_the_mean_of_the_two_z_scores():
    ce = np.array([0.0, 1.0, 2.0])
    bm = np.array([2.0, 1.0, 0.0])
    expected = 0.5 * zscore(ce) + 0.5 * zscore(bm)
    assert np.allclose(blend(ce, bm, 0.5), expected)
