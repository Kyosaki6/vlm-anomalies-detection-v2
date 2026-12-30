# -*- coding: utf-8 -*-
"""Unit tests for 10-fps CPU OpenCV fast kinematics & fire-flicker stream (Task 1)."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from vad.features.fast_kinematics import (
    FAST_KINEMATICS_DIM,
    compute_fast_kinematics_from_frames,
    extract_fast_kinematics_video,
    load_fast_kinematics,
    save_fast_kinematics,
)


def _make_blank_rgb(h: int = 64, w: int = 96, val: int = 20) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_fast_kinematics_detects_sudden_impact_jerk_and_flash():
    """20 frames at 10 fps (= 2 s -> 4 bins at 2 fps): smooth motion, then abrupt stop + bright flash at frame 10-11."""
    frames: list[np.ndarray] = []
    for t in range(20):
        img = _make_blank_rgb(64, 96, val=20)
        if t < 10:
            # Smooth constant-velocity square moving right by 4 px/frame
            x0 = 6 + t * 4
            img[20:44, x0 : x0 + 16] = (200, 200, 200)
        elif t in (10, 11):
            # Abrupt stop + bright flash at impact
            x0 = 6 + 9 * 4
            img[:, :] = 235 if t == 10 else 30
            img[20:44, x0 : x0 + 16] = (255, 255, 255)
        else:
            # Stopped after impact
            x0 = 6 + 9 * 4
            img[20:44, x0 : x0 + 16] = (200, 200, 200)
        frames.append(img)

    out = compute_fast_kinematics_from_frames(frames, sample_fps=10.0, target_fps=2.0)
    assert FAST_KINEMATICS_DIM == 8
    assert out.dtype == np.float32
    assert out.shape == (4, 8)
    assert np.isfinite(out).all()
    assert out[2, 2] > out[0, 2]  # max_flow_jerk peaks at impact bin
    assert out[2, 3] > out[0, 3]  # flash_luma_spike peaks at flash bin


def test_fast_kinematics_distinguishes_flickering_flame_from_static_orange_sign():
    """Static orange sign has fire_hsv_frac > 0 but fire_flicker_energy ~ 0; flickering flame has >> 3x flicker."""
    # Sequence A: static bright orange rectangle (RGB 255, 128, 0 -> HSV H~15, S=255, V=255)
    seq_a_frames: list[np.ndarray] = []
    for _ in range(15):
        img = _make_blank_rgb(64, 96, val=15)
        img[16:48, 30:66] = (255, 128, 0)
        seq_a_frames.append(img)

    # Sequence B: flickering orange/yellow flame blob with varying intensity & shape
    seq_b_frames: list[np.ndarray] = []
    for t in range(15):
        img = _make_blank_rgb(64, 96, val=15)
        if t % 2 == 0:
            img[14:50, 28:68] = (255, 200, 0)
        else:
            img[22:44, 34:60] = (220, 70, 0)
        seq_b_frames.append(img)

    seq_a = compute_fast_kinematics_from_frames(seq_a_frames, sample_fps=10.0, target_fps=2.0)
    seq_b = compute_fast_kinematics_from_frames(seq_b_frames, sample_fps=10.0, target_fps=2.0)

    assert seq_a.shape == (3, 8)
    assert seq_b.shape == (3, 8)
    assert seq_a[:, 4].max() > 0.0  # static orange sign triggers fire_hsv_frac
    assert seq_a[:, 5].max() < 1e-4  # static sign has ~0 flicker energy
    assert seq_b[:, 5].max() > max(seq_a[:, 5].max() * 3.0, 0.05)


def test_fast_kinematics_rejects_hostile_inputs(tmp_path: Path):
    valid_frame = _make_blank_rgb(32, 32, val=10)
    with pytest.raises(ValueError):
        compute_fast_kinematics_from_frames([], sample_fps=10.0, target_fps=2.0)
    with pytest.raises(ValueError):
        compute_fast_kinematics_from_frames([valid_frame], sample_fps=0.0, target_fps=2.0)
    with pytest.raises(ValueError):
        compute_fast_kinematics_from_frames([valid_frame], sample_fps=10.0, target_fps=-1.0)
    with pytest.raises(ValueError):
        compute_fast_kinematics_from_frames([valid_frame], sample_fps=2.0, target_fps=10.0)

    nan_frame = np.full((32, 32, 3), np.nan, dtype=np.float32)
    with pytest.raises(ValueError):
        compute_fast_kinematics_from_frames([nan_frame], sample_fps=10.0, target_fps=2.0)

    arr = np.zeros((4, 8), dtype=np.float32)
    for bad_id in ("", "../escape", "a/b", "a\\b", ".."):
        with pytest.raises(ValueError):
            save_fast_kinematics(arr, bad_id, tmp_path)
        with pytest.raises(ValueError):
            load_fast_kinematics(bad_id, tmp_path)

    bad_nan = arr.copy()
    bad_nan[1, 3] = np.nan
    with pytest.raises(ValueError):
        save_fast_kinematics(bad_nan, "vid_ok", tmp_path)

    bad_inf = arr.copy()
    bad_inf[0, 0] = np.inf
    with pytest.raises(ValueError):
        save_fast_kinematics(bad_inf, "vid_ok", tmp_path)

    with pytest.raises(ValueError):
        save_fast_kinematics(np.zeros((4, 6), dtype=np.float32), "vid_ok", tmp_path)


def test_fast_kinematics_save_load_roundtrip_and_nondefault_fps(tmp_path: Path):
    assert load_fast_kinematics("missing_vid", tmp_path) is None

    # Non-default sample_fps=6.0, target_fps=3.0 -> 2 sub-frames per bin -> 3 bins for 6 frames
    frames = [_make_blank_rgb(48, 64, val=10 + t * 15) for t in range(6)]
    vec = compute_fast_kinematics_from_frames(frames, sample_fps=6.0, target_fps=3.0)
    assert vec.shape == (3, 8)
    assert vec.dtype == np.float32

    saved = save_fast_kinematics(vec, "clip_001", tmp_path)
    assert saved.is_file()
    raw = np.load(saved)
    assert raw.dtype == np.float16

    loaded = load_fast_kinematics("clip_001", tmp_path)
    assert loaded is not None
    assert loaded.dtype == np.float32
    assert loaded.shape == vec.shape
    assert np.allclose(loaded, vec, atol=1e-2)


def test_extract_fast_kinematics_video_from_synthetic_mp4(tmp_path: Path):
    video_path = tmp_path / "synth.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        20.0,
        (160, 120),
    )
    assert writer.isOpened()
    for i in range(40):  # 2.0 seconds at 20 fps
        frame = np.full((120, 160, 3), 25, dtype=np.uint8)
        x0 = 10 + (i * 2) % 100
        frame[40:80, x0 : x0 + 20] = (0, 140, 255)  # BGR orange
        writer.write(frame)
    writer.release()

    out = extract_fast_kinematics_video(video_path, sample_fps=10.0, target_fps=2.0, max_side=80)
    assert out.dtype == np.float32
    assert out.ndim == 2 and out.shape[1] == 8
    assert out.shape[0] >= 3
    assert np.isfinite(out).all()

    with pytest.raises(FileNotFoundError):
        extract_fast_kinematics_video(tmp_path / "does_not_exist.mp4")


def test_cache_fast_kinematics_cli_sharding_and_resume(tmp_path: Path):
    from scripts.cache_fast_kinematics import main as cli_main

    videos: list[tuple[str, Path]] = []
    for idx in range(4):
        vid = f"vid_{idx:03d}"
        vp = tmp_path / f"{vid}.avi"
        writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for t in range(10):
            frame = np.full((48, 64, 3), 20 + t * 5, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        videos.append((vid, vp))

    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path"])
        w.writeheader()
        for vid, vp in videos:
            w.writerow({"video_id": vid, "path": str(vp)})

    out_dir = tmp_path / "cache_fk"
    rc1 = cli_main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--shard", "1/2", "--resume"])
    rc2 = cli_main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--shard", "2/2", "--resume"])
    assert rc1 == 0 and rc2 == 0

    for vid, _ in videos:
        arr = load_fast_kinematics(vid, out_dir)
        assert arr is not None
        assert arr.shape == (2, 8)
        assert np.isfinite(arr).all()

    # Second run with --resume should succeed cleanly without recomputing
    rc3 = cli_main(["--manifest", str(manifest), "--out-dir", str(out_dir), "--shard", "1/1", "--resume"])
    assert rc3 == 0


def test_fast_kinematics_streaming_helper_matches_sequence():
    """Streaming internal helper consumes a single-pass generator identically to Sequence input."""
    from vad.features.fast_kinematics import _compute_fast_kinematics_stream

    frames = []
    for t in range(13):  # non-multiple of bin_size=5 -> 3 bins (5, 5, 3)
        img = _make_blank_rgb(64, 96, val=15)
        x0 = 4 + (t * 5) % 60
        img[16:40, x0 : x0 + 18] = (255, 140, 0) if t % 2 == 0 else (200, 60, 0)
        frames.append(img)

    expected = compute_fast_kinematics_from_frames(frames, sample_fps=10.0, target_fps=2.0)

    def _gen():
        for fr in frames:
            yield fr

    streamed = _compute_fast_kinematics_stream(_gen(), sample_fps=10.0, target_fps=2.0)
    assert streamed.shape == expected.shape == (3, 8)
    assert np.array_equal(streamed, expected)


def test_fast_kinematics_honors_max_side_above_320(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Passing max_side > 320 must not be silently clamped to 320 in either API."""
    import vad.features.fast_kinematics as fk

    seen_shapes: list[tuple[int, int]] = []
    orig_prepare = fk._prepare_rgb_u8

    def _spy_prepare(frame: np.ndarray, max_side: int | None = 320) -> np.ndarray:
        res = orig_prepare(frame, max_side=max_side)
        seen_shapes.append((res.shape[0], res.shape[1]))
        return res

    monkeypatch.setattr(fk, "_prepare_rgb_u8", _spy_prepare)

    # 480x400 frames with max_side=480 should stay 480x400 (not clamped to 320)
    frames = [_make_blank_rgb(400, 480, val=20 + t * 5) for t in range(5)]
    out = compute_fast_kinematics_from_frames(frames, sample_fps=10.0, target_fps=2.0, max_side=480)
    assert out.shape == (1, 8)
    assert all(max(h, w) == 480 for h, w in seen_shapes)

    # Also verify extract_fast_kinematics_video forwards max_side=480 without clamping
    seen_shapes.clear()
    vp = tmp_path / "hi_res.avi"
    writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (480, 360))
    for t in range(10):
        writer.write(np.full((360, 480, 3), 20 + t * 5, dtype=np.uint8))
    writer.release()

    out_vid = extract_fast_kinematics_video(vp, sample_fps=10.0, target_fps=2.0, max_side=480)
    assert out_vid.shape == (2, 8)
    assert seen_shapes and all(max(h, w) == 480 for h, w in seen_shapes)

