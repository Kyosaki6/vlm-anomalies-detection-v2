# -*- coding: utf-8 -*-
"""Offline CPU unit tests for vad/verify/visual_prompt.py (Task 5)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vad.verify.visual_prompt import (
    adaptive_high_fps_timestamps,
    enhance_low_light_clahe,
    find_motion_roi_box,
    make_dual_view_motion_frame,
    pick_baseline_normal_timestamp,
)


def test_find_motion_roi_box_localizes_small_moving_patch_and_handles_static():
    frames = []
    for i in range(4):
        arr = np.zeros((200, 200, 3), dtype=np.uint8)
        arr[140:160, 140 + i * 5 : 160 + i * 5] = 255
        frames.append(Image.fromarray(arr))
    x0, y0, x1, y1 = find_motion_roi_box(frames)
    assert 0 <= x0 <= 140 and x1 >= 175 and 0 <= y0 <= 140 and y1 >= 160
    assert x1 <= 200 and y1 <= 200

    # Static identical frames -> safe centered fallback without crash
    static = [Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))] * 3
    bx0, by0, bx1, by1 = find_motion_roi_box(static)
    assert 0 <= bx0 < bx1 <= 100 and 0 <= by0 < by1 <= 100

    # Single-frame clip -> safe fallback
    sx0, sy0, sx1, sy1 = find_motion_roi_box([static[0]])
    assert 0 <= sx0 < sx1 <= 100 and 0 <= sy0 < sy1 <= 100


def test_low_light_clahe_brightens_dark_only_and_handles_grayscale():
    dark_arr = np.full((64, 64, 3), 18, dtype=np.uint8)
    dark_arr[20:40, 20:40] = 32
    out_dark = enhance_low_light_clahe(Image.fromarray(dark_arr), luma_thresh=45.0)
    assert out_dark.mode == "RGB"
    assert float(np.array(out_dark).std()) > float(dark_arr.std())

    bright = Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8))
    out_bright = enhance_low_light_clahe(bright, luma_thresh=45.0)
    assert np.array_equal(np.array(out_bright), np.array(bright))

    gray = Image.fromarray(np.full((32, 32), 20, dtype=np.uint8), mode="L")
    assert enhance_low_light_clahe(gray).mode == "RGB"


def test_make_dual_view_and_baseline_timestamp():
    img = Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8))
    comp = make_dual_view_motion_frame(img, (100, 80, 180, 160), max_side=512)
    assert comp.mode == "RGB"
    assert comp.width > comp.height and max(comp.size) <= 512

    scores = np.array([0.05, 0.1, 0.9, 0.95, 0.8, 0.2, 0.02], dtype=np.float64)
    ts = pick_baseline_normal_timestamp(scores, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0)
    assert ts is not None and (ts == pytest.approx(0.5) or ts == pytest.approx(6.5))

    # When clip covers the whole video -> returns None cleanly
    ts_none = pick_baseline_normal_timestamp(scores, sample_fps=1.0, clip_start_s=0.0, clip_end_s=7.0)
    assert ts_none is None

    # When video_duration_s is shorter than (n_samples / sample_fps), baseline ts is clamped safely inside video
    ts_clamped = pick_baseline_normal_timestamp(
        scores, sample_fps=1.0, clip_start_s=0.0, clip_end_s=5.0, video_duration_s=6.1
    )
    assert ts_clamped is not None and ts_clamped <= 5.6 + 1e-6


def test_adaptive_high_fps_timestamps_concentrates_around_peak_and_clamps_edges():
    # Review Focus #4: normal window + near-0 edge + ultra-short clip
    ts = adaptive_high_fps_timestamps(
        10.0, 22.0, peak_s=15.0, duration_s=30.0, n_frames=12, burst_half_s=1.5, burst_frames=6
    )
    assert len(ts) == 12
    assert list(ts) == sorted(ts)
    assert all(0.0 <= t <= 30.0 for t in ts)
    # At least 6 frames concentrated inside [13.5, 16.5] (~2-4 fps burst around peak)
    assert sum(13.5 <= t <= 16.5 for t in ts) >= 6

    # Edge case: peak at 0.0 s in a 0.4 s clip
    ts_short = adaptive_high_fps_timestamps(
        0.0, 0.4, peak_s=0.0, duration_s=0.4, n_frames=8, burst_half_s=1.5, burst_frames=4
    )
    assert len(ts_short) == 8
    assert list(ts_short) == sorted(ts_short)
    assert all(0.0 <= t <= 0.4 for t in ts_short)

    # Edge case: peak near duration_s and window exceeding bounds
    ts_end = adaptive_high_fps_timestamps(
        25.0, 35.0, peak_s=30.5, duration_s=30.0, n_frames=10, burst_half_s=1.5, burst_frames=5
    )
    assert len(ts_end) == 10
    assert list(ts_end) == sorted(ts_end)
    assert all(0.0 <= t <= 30.0 for t in ts_end)

    # Edge case: zero-duration clip and boundary burst_frames (0, 1, n_frames)
    ts_zero = adaptive_high_fps_timestamps(
        0.0, 0.0, peak_s=0.0, duration_s=0.0, n_frames=6, burst_half_s=1.5, burst_frames=3
    )
    assert ts_zero == (0.0,) * 6

    ts_no_burst = adaptive_high_fps_timestamps(
        2.0, 10.0, peak_s=6.0, duration_s=20.0, n_frames=5, burst_half_s=1.0, burst_frames=0
    )
    assert len(ts_no_burst) == 5 and list(ts_no_burst) == sorted(ts_no_burst)

    ts_all_burst = adaptive_high_fps_timestamps(
        2.0, 10.0, peak_s=6.0, duration_s=20.0, n_frames=5, burst_half_s=1.0, burst_frames=5
    )
    assert len(ts_all_burst) == 5 and all(5.0 <= t <= 7.0 for t in ts_all_burst)

    ts_single = adaptive_high_fps_timestamps(
        2.0, 10.0, peak_s=6.0, duration_s=20.0, n_frames=1, burst_half_s=1.0, burst_frames=1
    )
    assert len(ts_single) == 1 and 5.0 <= ts_single[0] <= 7.0


def test_adaptive_high_fps_timestamps_rejects_invalid_and_non_finite_inputs():
    with pytest.raises(ValueError):
        adaptive_high_fps_timestamps(0.0, 10.0, peak_s=5.0, duration_s=20.0, n_frames=0, burst_frames=0)
    with pytest.raises(ValueError):
        adaptive_high_fps_timestamps(0.0, 10.0, peak_s=5.0, duration_s=20.0, n_frames=-4, burst_frames=0)
    with pytest.raises(ValueError):
        adaptive_high_fps_timestamps(0.0, 10.0, peak_s=5.0, duration_s=20.0, n_frames=8, burst_frames=-1)
    with pytest.raises(ValueError):
        adaptive_high_fps_timestamps(0.0, 10.0, peak_s=5.0, duration_s=20.0, n_frames=8, burst_frames=9)
    with pytest.raises(ValueError):
        adaptive_high_fps_timestamps(10.0, 5.0, peak_s=7.0, duration_s=20.0, n_frames=8, burst_frames=4)
    with pytest.raises(ValueError):
        adaptive_high_fps_timestamps(0.0, 10.0, peak_s=5.0, duration_s=20.0, n_frames=8, burst_half_s=-0.5, burst_frames=4)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            adaptive_high_fps_timestamps(bad, 10.0, peak_s=5.0, duration_s=20.0)
        with pytest.raises(ValueError):
            adaptive_high_fps_timestamps(0.0, bad, peak_s=5.0, duration_s=20.0)
        with pytest.raises(ValueError):
            adaptive_high_fps_timestamps(0.0, 10.0, peak_s=bad, duration_s=20.0)
        with pytest.raises(ValueError):
            adaptive_high_fps_timestamps(0.0, 10.0, peak_s=5.0, duration_s=bad)
        with pytest.raises(ValueError):
            adaptive_high_fps_timestamps(0.0, 10.0, peak_s=5.0, duration_s=20.0, burst_half_s=bad)


def test_pick_baseline_normal_timestamp_respects_max_baseline_score_and_nan():
    # High-anomaly video (like Arson011): all outside scores >= 0.40 -> returns None when guard=0.25
    high_scores = np.array([0.45, 0.50, 0.90, 0.95, 0.85, 0.40, 0.42], dtype=np.float64)
    assert (
        pick_baseline_normal_timestamp(
            high_scores, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0, max_baseline_score=0.25
        )
        is None
    )
    # Without guard (default None), still picks the lowest outside score (index 5 -> 5.5s)
    assert (
        pick_baseline_normal_timestamp(
            high_scores, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0
        )
        == pytest.approx(5.5)
    )
    # With one clean normal snippet (0.10) and a NaN outside snippet -> ignores NaN, picks 0.10 (index 6 -> 6.5s)
    mixed = np.array([float("nan"), 0.50, 0.90, 0.95, 0.85, 0.40, 0.10], dtype=np.float64)
    assert (
        pick_baseline_normal_timestamp(
            mixed, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0, max_baseline_score=0.25
        )
        == pytest.approx(6.5)
    )
    # All outside scores NaN -> returns None
    all_nan_out = np.array([float("nan"), float("nan"), 0.9, 0.9, float("nan")], dtype=np.float64)
    assert (
        pick_baseline_normal_timestamp(
            all_nan_out, sample_fps=1.0, clip_start_s=2.0, clip_end_s=4.0, max_baseline_score=0.25
        )
        is None
    )


def test_pick_baseline_normal_timestamp_rejects_invalid_max_baseline_score():
    scores = np.array([0.1, 0.9, 0.1], dtype=np.float64)
    for bad in (0.0, -0.1, 1.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_baseline_score"):
            pick_baseline_normal_timestamp(
                scores, sample_fps=1.0, clip_start_s=1.0, clip_end_s=2.0, max_baseline_score=bad
            )
