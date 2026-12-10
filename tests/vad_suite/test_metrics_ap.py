# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import numpy as np
import pytest

from vad.eval.metrics import (
    average_precision,
    fast_frame_level_ap,
    fast_video_bootstrap_ap_ci,
)


def test_average_precision_perfect_and_ties():
    assert average_precision([0.1, 0.4, 0.8, 0.9], [False, False, True, True]) == pytest.approx(1.0)
    # Tied scores: group of [pos, neg] at 0.5 -> precision = 0.5, recall = 1.0 -> AP = 0.5
    assert average_precision([0.5, 0.5], [True, False]) == pytest.approx(0.5)
    # Mixed: scores [0.9(T), 0.5(T), 0.5(F), 0.1(F)] -> thresholds 0.9 (P=1, dR=0.5), 0.5 (P=2/3, dR=0.5) -> 5/6
    assert average_precision([0.1, 0.5, 0.5, 0.9], [False, True, False, True]) == pytest.approx(5.0 / 6.0)
    assert math.isnan(average_precision([0.1, 0.2], [False, False]))
    assert math.isnan(average_precision([], []))


def test_fast_frame_level_ap_matches_scalar_and_rejects_nan():
    s = [np.array([0.1, 0.5, 0.9]), np.array([0.5, 0.2])]
    y = [np.array([False, True, True]), np.array([False, False])]
    expected = average_precision(np.concatenate(s).tolist(), np.concatenate(y).tolist())
    assert fast_frame_level_ap(s, y) == pytest.approx(expected)

    with pytest.raises(ValueError):
        fast_frame_level_ap([np.array([np.nan, 0.2])], [np.array([True, False])])


def test_fast_video_bootstrap_ap_ci_deterministic_and_bounded():
    s = [np.array([0.1, 0.2, 0.9]), np.array([0.2, 0.8]), np.array([0.1, 0.3]), np.array([0.4, 0.7])]
    y = [np.array([False, False, True]), np.array([False, True]), np.array([False, False]), np.array([False, True])]
    lo1, hi1 = fast_video_bootstrap_ap_ci(s, y, n_bootstraps=200, seed=7)
    lo2, hi2 = fast_video_bootstrap_ap_ci(s, y, n_bootstraps=200, seed=7)
    assert (lo1, hi1) == (lo2, hi2)
    assert 0.0 <= lo1 <= hi1 <= 1.0


def test_average_precision_accepts_numpy_arrays_and_zero_frame_inputs():
    assert average_precision(np.array([0.1, 0.9]), np.array([False, True])) == pytest.approx(1.0)
    assert math.isnan(average_precision(np.array([]), np.array([], dtype=bool)))
    assert math.isnan(fast_frame_level_ap([np.array([])], [np.array([], dtype=bool)]))
    lo, hi = fast_video_bootstrap_ap_ci([np.array([])], [np.array([], dtype=bool)], n_bootstraps=10)
    assert math.isnan(lo) and math.isnan(hi)
