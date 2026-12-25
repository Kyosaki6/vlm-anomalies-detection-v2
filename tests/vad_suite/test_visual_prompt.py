# -*- coding: utf-8 -*-
"""Offline CPU unit tests for vad/verify/visual_prompt.py (Task 5)."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vad.verify.visual_prompt import (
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
