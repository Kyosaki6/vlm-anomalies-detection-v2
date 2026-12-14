# -*- coding: utf-8 -*-
"""Test vad/temporal/segment.py: Segment-then-Score theo slide temporal_segment_direction. CPU, numpy."""
from __future__ import annotations

import numpy as np
import pytest

from vad.temporal.segment import (Segment, SegmentConfig, checkerboard_novelty, dp_boundaries, hysteresis_windows,
                                  lse_pool, novelty_boundaries, remove_background, score_segments, scores_to_frames,
                                  segment_contrast, segment_variation, similarity_matrix, topq_pool)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


# --- step 1: TAS ---------------------------------------------------------------------------

def test_remove_background_removes_static_part_and_normalizes():
    e = np.array([[10.0, 10.0], [10.0, 10.0], [11.0, 10.0], [10.0, 11.0]])
    tilde = remove_background(e)
    np.testing.assert_allclose(tilde[:2], 0.0)                  # frame trùng median -> vector 0
    np.testing.assert_allclose(np.linalg.norm(tilde[2:], axis=1), 1.0)
    assert np.allclose(tilde[2], [1.0, 0.0]) and np.allclose(tilde[3], [0.0, 1.0])


def test_similarity_matrix_is_gram_matrix():
    e = _unit(np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [2.0, 0.0, 1.0]]))
    s = similarity_matrix(e)
    np.testing.assert_allclose(s, e @ e.T)
    assert s.shape == (3, 3) and np.allclose(np.diag(s), 1.0)


def test_checkerboard_novelty_spikes_at_regime_change():
    e = np.array([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
    d = checkerboard_novelty(e, window=2)
    assert d[5] == pytest.approx(1.0)                            # trái toàn e0, phải toàn e1
    assert d[2] == pytest.approx(0.0) and d[8] == pytest.approx(0.0)
    assert d[0] == 0.0 and d[-1] == 0.0                          # biên thiếu một phía


def test_novelty_boundaries_cut_local_max_and_respect_min_length():
    d = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert novelty_boundaries(d, 0.5) == [0, 2, 6]
    assert novelty_boundaries(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), 0.5, min_segment_samples=2) == [0, 6]


def test_novelty_boundaries_collapse_plateau_and_ignore_flat_video():
    assert novelty_boundaries(np.array([0.0, 1.0, 1.0, 0.0, 0.0]), 0.5) == [0, 1, 5]
    assert novelty_boundaries(np.full(6, 0.5), 0.5) == [0, 6]     # phẳng, không có sườn dốc -> không cắt


def test_dp_boundaries_find_two_regimes_and_penalty_controls_count():
    e = np.array([[1.0, 0.0]] * 5 + [[0.0, 1.0]] * 5)
    assert dp_boundaries(e, penalty=0.1) == [0, 5, 10]
    assert dp_boundaries(e, penalty=100.0) == [0, 10]             # phạt quá lớn -> một đoạn
    assert dp_boundaries(e[:1], penalty=0.1) == [0, 1]


# --- step 2: segment scoring ---------------------------------------------------------------

def test_lse_and_topq_pooling():
    x = np.array([0.0, 1.0, 2.0])
    assert lse_pool(x, beta=1e6) == pytest.approx(2.0)            # beta lớn -> xấp xỉ max
    assert lse_pool(x, beta=1.0) > x.mean()
    assert topq_pool(x, 1) == 2.0
    assert topq_pool(x, 2) == 1.5
    assert topq_pool(x, 99) == 1.0
    with pytest.raises(ValueError):
        lse_pool(x, 0.0)
    with pytest.raises(ValueError):
        topq_pool(x, 0)


def test_segment_contrast_and_variation():
    bank = np.array([[1.0, 0.0], [0.0, 1.0]])
    mean = np.array([1.0, 0.1])
    expected = 1.0 - max(float(mean @ bank[0] / np.linalg.norm(mean)),
                         float(mean @ bank[1] / np.linalg.norm(mean)))
    assert segment_contrast(mean, bank) == pytest.approx(expected)
    assert segment_contrast(mean, None) == 0.0
    assert segment_contrast(np.zeros(2), bank) == 0.0
    e = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert segment_variation(e, 0, 3) == pytest.approx(1.0)       # hai cặp kề trực giao
    assert segment_variation(e, 0, 1) == 0.0


def test_score_segments_text_term_and_components():
    e = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    text = np.array([0.0, 0.0, 2.0, 2.0])
    memory = np.array([0.0, 0.0, 1.0, 1.0])
    bank = np.array([[1.0, 0.0]])
    cfg = SegmentConfig(pool_method="topq", topq=1, w_text=1.0, w_memory=0.0, w_contrast=0.0, w_variation=0.0)
    segs = score_segments(e, text, memory, bank, [0, 2, 4], cfg)
    assert len(segs) == 2 and segs[0].start == 0 and segs[1].end == 4
    np.testing.assert_allclose([s.score for s in segs], [0.0, 2.0])   # P~ = P (raw pooled)


def test_score_segments_contrast_and_variation_enter_the_sum():
    e = np.array([[1.0, 0.0], [0.0, 1.0]])
    text = np.zeros(2)
    bank = np.array([[1.0, 0.0]])
    cfg = SegmentConfig(w_text=0.0, w_memory=0.0, w_contrast=1.0, w_variation=1.0)
    segs = score_segments(e, text, None, bank, [0, 1, 2], cfg)
    assert segs[0].score == pytest.approx(segs[0].contrast + segs[0].variation)
    assert segs[0].contrast == 0.0 and segs[1].contrast == pytest.approx(1.0)


def test_score_segments_refuses_to_silently_drop_terms():
    e = np.ones((4, 2))
    text = np.zeros(4)
    with pytest.raises(ValueError, match="memory_scores"):
        score_segments(e, text, None, None, [0, 4], SegmentConfig(w_contrast=0.0))
    with pytest.raises(ValueError, match="normal_bank"):
        score_segments(e, text, None, None, [0, 4], SegmentConfig(w_memory=0.0))
    with pytest.raises(ValueError, match="boundaries"):
        score_segments(e, text, None, None, [0, 2], SegmentConfig(w_memory=0.0, w_contrast=0.0))


# --- step 3: hysteresis --------------------------------------------------------------------

def _segments(scores, means):
    out = []
    for k, (score, mean) in enumerate(zip(scores, means)):
        out.append(Segment(start=2 * k, end=2 * k + 2, score=score, contrast=0.0, variation=0.0))
        mean  # mean is encoded in frame_embs, not Segment
    return tuple(out)


def test_hysteresis_expands_by_cosine_when_score_is_below_tau_low():
    e = np.array([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 2)
    segs = _segments([0.9, 0.1, 0.1], [None, None, None])
    wins = hysteresis_windows(e, segs, tau_high=0.8, tau_low_ratio=0.2, gamma=0.9, sample_fps=1.0, video_id="v")
    assert len(wins) == 1 and wins[0].start_s == 0.0 and wins[0].end_s == 4.0 and wins[0].video_id == "v"


def test_hysteresis_expands_by_score_even_when_embeddings_differ():
    e = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    segs = _segments([0.9, 0.2, 0.1], [None, None, None])
    wins = hysteresis_windows(e, segs, tau_high=0.8, tau_low_ratio=0.2, gamma=0.99, sample_fps=1.0)
    assert len(wins) == 1 and wins[0].start_s == 0.0 and wins[0].end_s == 4.0


def test_hysteresis_merges_consecutive_and_returns_empty_without_core():
    e = np.array([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 2)
    segs = _segments([0.9, 0.9, 0.1], [None, None, None])
    wins = hysteresis_windows(e, segs, tau_high=0.8, tau_low_ratio=0.2, gamma=0.9, sample_fps=2.0)
    assert len(wins) == 1 and wins[0].start_s == 0.0 and wins[0].end_s == 2.0   # 4 mẫu / 2 fps
    assert hysteresis_windows(e, _segments([0.1, 0.1, 0.1], [None] * 3), 0.8, 0.2, 0.9, 1.0) == []


def test_scores_to_frames_piecewise_and_coverage():
    segs = (Segment(0, 2, score=1.0), Segment(2, 3, score=2.0))
    np.testing.assert_array_equal(scores_to_frames(segs, 3), [1.0, 1.0, 2.0])
    with pytest.raises(ValueError):
        scores_to_frames(segs, 4)


# --- config / hostile input ----------------------------------------------------------------

@pytest.mark.parametrize("kw", [dict(tas_method="x"), dict(pool_method="x"), dict(novelty_window_s=0),
                                dict(novelty_delta=-0.1), dict(dp_penalty=-1), dict(min_segment_s=-1),
                                dict(lse_beta=0), dict(topq=0), dict(w_text=-1),
                                dict(w_text=0, w_memory=0, w_contrast=0, w_variation=0),
                                dict(tau_low_ratio=1.5), dict(gamma=-1.1)])
def test_segment_config_rejects_bad_options(kw):
    with pytest.raises(ValueError):
        SegmentConfig(**kw)


def test_hostile_inputs_rejected():
    with pytest.raises(ValueError):
        remove_background(np.empty((0, 4)))
    with pytest.raises(ValueError):
        remove_background(np.array([[np.nan, 0.0]]))
    with pytest.raises(ValueError):
        checkerboard_novelty(np.ones((3, 2)), window=0)
    with pytest.raises(ValueError):
        novelty_boundaries(np.array([0.0, np.inf]), 0.5)
    with pytest.raises(ValueError):
        novelty_boundaries(np.array([0.0, 1.0]), 3.0)
    with pytest.raises(ValueError):
        dp_boundaries(np.array([[np.inf, 0.0]]), 0.1)
    with pytest.raises(ValueError):
        segment_variation(np.ones((3, 2)), 2, 2)
    with pytest.raises(ValueError):
        score_segments(np.ones((3, 2)), np.zeros(2), None, None, [0, 3],
                       SegmentConfig(w_memory=0.0, w_contrast=0.0))
    with pytest.raises(ValueError, match="normal_bank"):
        score_segments(np.ones((4, 2)), np.zeros(4), None, np.empty((0, 2)), [0, 4],
                       SegmentConfig(w_memory=0.0))
    with pytest.raises(ValueError, match="liền kề"):
        hysteresis_windows(np.ones((4, 2)), (Segment(0, 1, score=1.0), Segment(2, 4, score=1.0)),
                           0.5, 0.5, 0.8, 1.0)
    with pytest.raises(ValueError, match="tau_high"):
        hysteresis_windows(np.ones((2, 2)), (Segment(0, 2, score=1.0),), -0.1, 0.5, 0.8, 1.0)
