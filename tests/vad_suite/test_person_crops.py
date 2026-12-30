# -*- coding: utf-8 -*-
"""Unit tests for v8 Task 2: person-centric tracklet crops and interaction kinematics."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from vad.fakes import FakeEmbedder
from vad.features.person_crops import (
    PERSON_KIN_DIM,
    compute_person_interaction_kinematics,
    crop_person_patches,
    load_person_crop_embeddings,
    load_person_kinematics,
    pool_person_crop_embeddings,
    save_person_crop_embeddings,
    save_person_kinematics,
    select_active_person_boxes,
)


def _blank_frames(n: int = 6, h: int = 128, w: int = 128) -> list[np.ndarray]:
    return [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(n)]


def test_select_active_person_boxes_clamps_padding_and_falls_back_cleanly():
    # 1) Supplied detector boxes: verifies 20% padding never exceeds frame bounds,
    #    ranks boxes by motion energy, and keeps top max_persons.
    frames = _blank_frames(n=5, h=128, w=128)
    # Box A near top-left edge (0, 0, 20, 40) -> static (no pixel change)
    # Box B near bottom-right edge (104, 80, 128, 128) -> strong motion inside
    # Box C in middle (50, 40, 70, 80) -> medium motion inside
    for t in range(len(frames)):
        # Static patch in Box A
        frames[t][2:38, 2:18] = 60
        # Strong alternating motion in Box B
        frames[t][82:126, 106:126] = 240 if t % 2 == 0 else 20
        # Medium alternating motion in Box C
        frames[t][42:78, 52:68] = 140 if t % 2 == 0 else 100

    det_boxes = [
        [(0, 0, 20, 40), (104, 80, 128, 128), (50, 40, 70, 80)]
        for _ in range(len(frames))
    ]
    boxes = select_active_person_boxes(
        frames,
        det_boxes_per_frame=det_boxes,
        max_persons=2,
        pad_frac=0.20,
    )
    assert len(boxes) == len(frames)
    assert len(boxes[2]) == 2
    for x0, y0, x1, y1 in boxes[2]:
        assert 0 <= x0 < x1 <= 128 and 0 <= y0 < y1 <= 128
    # Highest-motion Box B should be ranked first (padded near right/bottom edge)
    assert boxes[2][0][2] == 128 and boxes[2][0][3] == 128
    # Second should be Box C (middle), NOT static Box A
    assert boxes[2][1][0] > 30

    # 2) CPU fallback (det_boxes_per_frame=None) on static blank frames -> []
    blank_boxes = select_active_person_boxes(_blank_frames(n=6, h=128, w=128))
    assert len(blank_boxes) == 6
    assert all(len(b) == 0 for b in blank_boxes)

    # 3) CPU fallback on moving vertical person silhouette -> detects non-empty clamped box
    moving_frames = _blank_frames(n=10, h=128, w=128)
    for t in range(len(moving_frames)):
        x = 12 + t * 8
        moving_frames[t][30:94, x : x + 22] = 220
    mog_boxes = select_active_person_boxes(moving_frames, max_persons=2, pad_frac=0.20)
    assert len(mog_boxes) == len(moving_frames)
    assert any(len(b) >= 1 for b in mog_boxes[2:])
    for frame_boxes in mog_boxes:
        assert len(frame_boxes) <= 2
        for x0, y0, x1, y1 in frame_boxes:
            assert 0 <= x0 < x1 <= 128 and 0 <= y0 < y1 <= 128


def test_crop_person_patches_returns_rgb_pil_images():
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    frame[10:50, 20:60] = (200, 100, 50)
    patches = crop_person_patches(frame, [(20, 10, 60, 50), (0, 0, 10, 20)])
    assert len(patches) == 2
    assert all(isinstance(p, Image.Image) and p.mode == "RGB" for p in patches)
    assert patches[0].size == (40, 40)
    assert patches[1].size == (10, 20)
    assert np.asarray(patches[0]).mean(axis=(0, 1)).tolist() == pytest.approx([200.0, 100.0, 50.0])
    assert crop_person_patches(frame, []) == []


def test_compute_person_interaction_kinematics_captures_torso_activity_and_dwell():
    # Stationary person with localized mid-torso/hand motion (y in [30%, 75%] of bbox)
    # produces higher torso_hand_energy and increasing dwell_score.
    frames_torso = _blank_frames(n=8, h=128, w=128)
    # Person bbox: x in [40, 80] (w=40), y in [20, 100] (h=80)
    # Mid-torso region: y in [20 + 24, 20 + 60] = [44, 80]
    boxes = [[(40, 20, 80, 100)] for _ in range(len(frames_torso))]
    for t in range(len(frames_torso)):
        frames_torso[t][20:100, 40:80] = 80
        # Hand-to-pocket/bag motion inside mid-torso
        frames_torso[t][48:76, 46:74] = 240 if t % 2 == 0 else 40

    # Control: same stationary person, no torso motion (only slight head motion above 30%)
    frames_head = _blank_frames(n=8, h=128, w=128)
    for t in range(len(frames_head)):
        frames_head[t][20:100, 40:80] = 80
        frames_head[t][22:36, 52:68] = 240 if t % 2 == 0 else 40

    kin = compute_person_interaction_kinematics(frames_torso, boxes)
    kin_head = compute_person_interaction_kinematics(frames_head, boxes)

    assert PERSON_KIN_DIM == 4
    assert kin.shape == (len(frames_torso), 4)
    assert kin.dtype == np.float32
    assert np.isfinite(kin).all()
    assert kin[-1, 3] > kin[0, 3]  # dwell_score increases while person lingers
    assert kin[1:, 2].mean() > kin_head[1:, 2].mean()  # torso_hand_energy higher for torso motion
    assert kin[0, 0] == pytest.approx(1.0 / 5.0)

    # More than 5 persons clips n_persons_norm to 1.0
    many_boxes = [[(i * 15, 10, i * 15 + 12, 60) for i in range(7)] for _ in range(3)]
    kin_many = compute_person_interaction_kinematics(frames_torso[:3], many_boxes)
    assert np.allclose(kin_many[:, 0], 1.0)


def test_pool_person_crop_embeddings_mean_and_max_and_zero_fallback():
    frames = _blank_frames(n=4, h=64, w=64)
    for t, fr in enumerate(frames):
        fr[:, :, 0] = (t + 1) * 40
    boxes_per_frame = [
        [(5, 5, 25, 45), (30, 5, 50, 45)],
        [],  # no person -> zero vector
        [(10, 10, 30, 50)],
        [],
    ]
    embedder = FakeEmbedder(dim=16)

    emb_mean = pool_person_crop_embeddings(frames, boxes_per_frame, embedder, pool="mean")
    emb_max = pool_person_crop_embeddings(frames, boxes_per_frame, embedder, pool="max")
    assert emb_mean.shape == (4, 16)
    assert emb_max.shape == (4, 16)
    assert emb_mean.dtype == np.float32
    assert np.isfinite(emb_mean).all()
    assert np.allclose(emb_mean[1], 0.0)
    assert np.allclose(emb_mean[3], 0.0)
    assert np.linalg.norm(emb_mean[0]) == pytest.approx(1.0, abs=1e-4)
    assert np.linalg.norm(emb_max[0]) == pytest.approx(1.0, abs=1e-4)

    # All-empty boxes across video -> all zeros of shape (T, D)
    emb_zero = pool_person_crop_embeddings(frames, [[] for _ in frames], embedder)
    assert emb_zero.shape == (4, 16)
    assert np.allclose(emb_zero, 0.0)


def test_atomic_cache_roundtrip_and_hostile_inputs(tmp_path: Path):
    emb_dir = tmp_path / "embeddings"
    kin_dir = tmp_path / "kinematics"

    emb = np.ones((5, 16), dtype=np.float32) * 0.25
    kin = np.ones((5, PERSON_KIN_DIM), dtype=np.float32) * 0.5

    p_emb = save_person_crop_embeddings(emb, "Shoplifting001_x264", emb_dir)
    p_kin = save_person_kinematics(kin, "Shoplifting001_x264", kin_dir)
    assert p_emb.is_file()
    assert p_kin.is_file()
    assert not p_emb.with_suffix(".npy.tmp").exists()
    assert not p_kin.with_suffix(".npy.tmp").exists()

    loaded_emb = load_person_crop_embeddings("Shoplifting001_x264", emb_dir)
    loaded_kin = load_person_kinematics("Shoplifting001_x264", kin_dir)
    assert loaded_emb is not None and loaded_emb.shape == (5, 16)
    assert loaded_kin is not None and loaded_kin.shape == (5, 4)
    assert load_person_crop_embeddings("missing_video", emb_dir) is None
    assert load_person_kinematics("missing_video", kin_dir) is None

    # Unsafe video_ids
    for bad_vid in ("", "   ", ".", "..", "../evil", "a/b", "a\\b", "foo..bar"):
        with pytest.raises(ValueError):
            save_person_crop_embeddings(emb, bad_vid, emb_dir)
        with pytest.raises(ValueError):
            save_person_kinematics(kin, bad_vid, kin_dir)
        with pytest.raises(ValueError):
            load_person_crop_embeddings(bad_vid, emb_dir)
        with pytest.raises(ValueError):
            load_person_kinematics(bad_vid, kin_dir)

    # NaN / Inf rejection
    bad_emb = emb.copy()
    bad_emb[0, 0] = np.nan
    with pytest.raises(ValueError):
        save_person_crop_embeddings(bad_emb, "ok_vid", emb_dir)

    bad_kin = kin.copy()
    bad_kin[0, 0] = np.inf
    with pytest.raises(ValueError):
        save_person_kinematics(bad_kin, "ok_vid", kin_dir)

    bad_frame = np.zeros((32, 32, 3), dtype=np.float32)
    bad_frame[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        select_active_person_boxes([bad_frame])
    with pytest.raises(ValueError):
        compute_person_interaction_kinematics([bad_frame], [[]])

    # Invalid pad_frac / max_persons / empty inputs / mismatched boxes
    good_frames = _blank_frames(n=2, h=32, w=32)
    with pytest.raises(ValueError):
        select_active_person_boxes([])
    with pytest.raises(ValueError):
        select_active_person_boxes(good_frames, max_persons=0)
    with pytest.raises(ValueError):
        select_active_person_boxes(good_frames, pad_frac=-0.1)
    with pytest.raises(ValueError):
        select_active_person_boxes(good_frames, pad_frac=float("nan"))
    with pytest.raises(ValueError):
        select_active_person_boxes(good_frames, det_boxes_per_frame=[[]])
    with pytest.raises(ValueError):
        compute_person_interaction_kinematics([], [])
    with pytest.raises(ValueError):
        compute_person_interaction_kinematics(good_frames, [[]])


def test_cache_person_crops_cli_classes_shard_dry_run_and_fake_resume(tmp_path: Path):
    import scripts.cache_person_crops as cli

    # Create two tiny synthetic videos
    vid_shop = tmp_path / "Shoplifting001_x264.mp4"
    vid_arson = tmp_path / "Arson001_x264.mp4"
    for vp in (vid_shop, vid_arson):
        writer = cv2.VideoWriter(
            str(vp),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10.0,
            (64, 64),
        )
        assert writer.isOpened()
        for t in range(10):
            frame = np.zeros((64, 64, 3), dtype=np.uint8)
            x = 8 + t * 3
            frame[12:52, x : x + 12] = 200
            writer.write(frame)
        writer.release()

    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split"])
        w.writeheader()
        w.writerow({"video_id": "Shoplifting001_x264", "path": str(vid_shop), "dataset": "ucf", "split": "test"})
        w.writerow({"video_id": "Arson001_x264", "path": str(vid_arson), "dataset": "ucf", "split": "test"})

    out_dir = tmp_path / "cache_out"

    # Dry-run with class filter should exit 0 and create nothing
    rc = cli.main([
        "--manifest", str(manifest),
        "--out-dir", str(out_dir),
        "--classes", "Shoplifting,Burglary,Stealing,Normal",
        "--shard", "1/1",
        "--dry-run",
    ])
    assert rc == 0
    assert not out_dir.exists()

    # Fake end-to-end run with class filter: only Shoplifting001_x264 should be cached
    rc = cli.main([
        "--manifest", str(manifest),
        "--out-dir", str(out_dir),
        "--classes", "Shoplifting,Burglary,Stealing,Normal",
        "--shard", "1/1",
        "--fake",
        "--resume",
    ])
    assert rc == 0
    assert load_person_crop_embeddings("Shoplifting001_x264", out_dir / "embeddings") is not None
    assert load_person_kinematics("Shoplifting001_x264", out_dir / "kinematics") is not None
    assert load_person_crop_embeddings("Arson001_x264", out_dir / "embeddings") is None

    # Second run with --resume skips already cached video cleanly
    rc2 = cli.main([
        "--manifest", str(manifest),
        "--out-dir", str(out_dir),
        "--classes", "Shoplifting,Burglary,Stealing,Normal",
        "--shard", "1/1",
        "--fake",
        "--resume",
    ])
    assert rc2 == 0
