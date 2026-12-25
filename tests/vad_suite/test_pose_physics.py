# -*- coding: utf-8 -*-
"""Offline CPU tests for vad/features/pose_physics.py (Task 7)."""
from __future__ import annotations

import numpy as np
import pytest

from vad.features.pose_physics import (
    POSE_PHYSICS_DIM,
    compute_pose_physics_from_tracks,
    load_pose_physics,
    save_pose_physics,
)


def _make_person_frame(cx: float, cy: float, w: float, h: float, torso_dx: float = 0.0, torso_dy: float = -0.25, head_dy: float = -0.35):
    return {
        "bbox": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
        "hip": [cx, cy],
        "shoulder": [cx + torso_dx, cy + torso_dy],
        "head": [cx + torso_dx, cy + head_dy],
    }


def test_pose_physics_separates_fall_from_sleeping_and_handles_empty(tmp_path):
    # Track A (Fall): upright (0..3) -> rapid hip drop & horizontal flip (4..5) -> motionless prone (6..11)
    fall_frames = []
    for t in range(12):
        if t < 4:
            fall_frames.append([_make_person_frame(0.5, 0.45, 0.14, 0.40, torso_dx=0.0, torso_dy=-0.20, head_dy=-0.30)])
        elif t == 4:
            fall_frames.append([_make_person_frame(0.52, 0.68, 0.24, 0.24, torso_dx=0.14, torso_dy=-0.10, head_dy=-0.14)])
        else:
            fall_frames.append([_make_person_frame(0.55, 0.85, 0.38, 0.12, torso_dx=0.22, torso_dy=-0.02, head_dy=-0.03)])

    # Track B (Sleeping): seated slumped motionless throughout (head near shoulder height, minimal velocity)
    sleep_frames = [
        [_make_person_frame(0.5, 0.55, 0.18, 0.26, torso_dx=0.04, torso_dy=-0.14, head_dy=-0.16)]
        for _ in range(12)
    ]

    f_fall = compute_pose_physics_from_tracks(fall_frames, fps=2.0)
    f_sleep = compute_pose_physics_from_tracks(sleep_frames, fps=2.0)
    assert f_fall.shape == (POSE_PHYSICS_DIM,) and f_sleep.shape == (POSE_PHYSICS_DIM,)
    assert np.isfinite(f_fall).all() and np.isfinite(f_sleep).all()
    # [0]=max_torso_tilt, [1]=max_down_hip_vel, [2]=aspect_drop, [3]=post_drop_still, [4]=head_slump_still, [5]=multi_prox_vel
    assert float(f_fall[0]) > float(f_sleep[0]) + 0.3
    assert float(f_fall[1]) > float(f_sleep[1]) + 0.2
    assert float(f_fall[2]) > float(f_sleep[2]) + 0.2
    assert float(f_sleep[4]) > float(f_fall[4])

    # Empty 0-person / 1-frame clips -> deterministic finite 6-D vector
    f_empty = compute_pose_physics_from_tracks([], fps=2.0)
    assert f_empty.shape == (POSE_PHYSICS_DIM,) and np.isfinite(f_empty).all()
    f_one = compute_pose_physics_from_tracks([[]], fps=2.0)
    assert f_one.shape == (POSE_PHYSICS_DIM,) and np.isfinite(f_one).all()

    # Atomic save/load round-trip
    out = save_pose_physics(f_fall, "stec_v1", tmp_path)
    loaded = load_pose_physics("stec_v1", tmp_path)
    assert out.is_file() and np.allclose(loaded, f_fall, atol=1e-6)


def test_silhouette_physics_opencv_separates_fall_from_static_sleeping():
    from vad.features.pose_physics import compute_silhouette_physics_from_frames

    # Synthetic 120x120 frames: static gray background + white person silhouette
    fall_frames = []
    sleep_frames = []
    for t in range(14):
        bg_f = np.full((120, 120, 3), 40, dtype=np.uint8)
        bg_s = np.full((120, 120, 3), 40, dtype=np.uint8)
        # Fall: upright tall rectangle (t<5) -> drops down & turns horizontal wide rectangle (t>=6)
        if t < 5:
            bg_f[20:75, 50:68] = 230  # h=55, w=18 (tall upright)
        elif t == 5:
            bg_f[55:90, 45:80] = 230  # dropping
        else:
            bg_f[85:100, 35:95] = 230  # h=15, w=60 (prone horizontal motionless)
        fall_frames.append(bg_f)

        # Sleeping: motionless seated silhouette throughout
        bg_s[45:85, 48:72] = 230
        sleep_frames.append(bg_s)

    pf = compute_silhouette_physics_from_frames(fall_frames, fps=2.0)
    ps = compute_silhouette_physics_from_frames(sleep_frames, fps=2.0)
    assert pf.shape == (POSE_PHYSICS_DIM,) and ps.shape == (POSE_PHYSICS_DIM,)
    assert np.isfinite(pf).all() and np.isfinite(ps).all()
    # Fall has much higher downward drop velocity [1] and aspect-ratio drop [2]; Sleeping has higher full-clip stillness [4]
    assert float(pf[1]) > float(ps[1]) + 0.1
    assert float(pf[2]) > float(ps[2]) + 0.2
    assert float(ps[4]) > float(pf[4])


def test_pose_and_silhouette_physics_use_true_frame_gap_dt():
    from vad.features.pose_physics import compute_silhouette_physics_from_frames

    # Person moves down by dy=0.40 over a 4-frame gap (2.0s at 2fps) -> true velocity is 0.20/s, NOT 0.80/s!
    sparse_tracks = [
        [_make_person_frame(0.5, 0.30, 0.14, 0.30)],
        [],
        [],
        [],
        [_make_person_frame(0.5, 0.70, 0.14, 0.30)],
    ]
    p_tracks = compute_pose_physics_from_tracks(sparse_tracks, fps=2.0)
    assert float(p_tracks[1]) == pytest.approx(0.20, abs=1e-3)

    # Silhouette with empty foreground frames in between: drop of 0.30 across 3 frames (1.5s at 2fps) -> vel ~0.20/s
    frames = []
    for t in range(10):
        img = np.full((100, 100, 3), 40, dtype=np.uint8)
        if t == 1:
            img[10:30, 45:55] = 230  # center y = 19.5 -> 0.195
        elif t == 4:
            img[40:60, 45:55] = 230  # center y = 49.5 -> 0.495 (dy = 0.30 over dt = 3/2 = 1.5s -> 0.20/s)
        frames.append(img)
    p_sil = compute_silhouette_physics_from_frames(frames, fps=2.0)
    assert float(p_sil[1]) == pytest.approx(0.20, abs=0.02)
