# -*- coding: utf-8 -*-
"""Unit tests for 2-fps audio impulse & spectral cues extractor (v8 Task 3)."""
from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from vad.features.audio_cues import (
    AUDIO_CUES_DIM,
    compute_audio_cues_from_pcm,
    extract_audio_cues_video,
    load_audio_cues,
    save_audio_cues,
)


def test_compute_audio_cues_detects_crash_impulse_and_low_freq_boom():
    sr = 16000
    pcm = np.zeros(sr * 2, dtype=np.float32)  # 2 s -> 4 bins at 2 fps
    # Inject loud broadband + 120 Hz boom impulse in bin 2 (1.0s - 1.5s)
    t = np.arange(sr // 4, dtype=np.float32) / sr
    pcm[sr : sr + sr // 4] = 0.8 * np.sin(2 * np.pi * 120.0 * t)
    out = compute_audio_cues_from_pcm(pcm, sr=sr, target_fps=2.0)
    assert out.shape == (4, 8)
    assert np.isfinite(out).all()
    assert out[2, 0] > out[0, 0]  # rms_energy
    assert out[2, 1] > out[0, 1]  # rms_onset_spike
    assert out[2, 5] > out[0, 5]  # low_freq_boom
    assert np.all(out[:, 7] == 1.0)  # has_audio_flag


def test_compute_audio_cues_silent_or_empty_returns_clean_zeros_with_flag_zero():
    # Review Focus #1: silent CCTV / missing audio stream
    out = compute_audio_cues_from_pcm(
        np.array([], dtype=np.float32), sr=16000, target_fps=2.0, n_frames_hint=6
    )
    assert out.shape == (6, 8)
    assert np.all(out == 0.0)
    assert np.all(out[:, 7] == 0.0)


def test_compute_audio_cues_all_zero_pcm_returns_clean_zeros_with_flag_zero():
    sr = 16000
    pcm = np.zeros(sr * 2, dtype=np.float32)
    out = compute_audio_cues_from_pcm(pcm, sr=sr, target_fps=2.0)
    assert AUDIO_CUES_DIM == 8
    assert out.dtype == np.float32
    assert out.shape == (4, 8)
    assert np.all(out == 0.0)
    assert np.all(out[:, 7] == 0.0)


def test_compute_audio_cues_distinguishes_high_freq_vs_low_freq():
    sr = 16000
    hop = sr // 2  # 0.5 s per bin at 2 fps
    t = np.arange(hop, dtype=np.float32) / sr
    low_bin = 0.7 * np.sin(2 * np.pi * 150.0 * t)
    high_bin = 0.7 * np.sin(2 * np.pi * 5000.0 * t)
    pcm = np.concatenate([low_bin, high_bin]).astype(np.float32)

    out = compute_audio_cues_from_pcm(pcm, sr=sr, target_fps=2.0)
    assert out.shape == (2, 8)
    assert np.isfinite(out).all()
    # Spectral flux should be positive on transition from 150 Hz to 5000 Hz
    assert out[1, 2] > 0.0
    # Spectral centroid, high_freq_ratio, and zcr should be much higher in bin 1
    assert out[1, 3] > out[0, 3]  # spectral_centroid
    assert out[1, 4] > out[0, 4]  # high_freq_ratio (> 3 kHz)
    assert out[0, 5] > out[1, 5]  # low_freq_boom (< 300 Hz)
    assert out[1, 6] > out[0, 6]  # zcr
    assert np.all(out[:, 7] == 1.0)


def test_compute_audio_cues_n_frames_hint_pad_and_truncate():
    sr = 8000  # non-default sr
    t = np.arange(sr, dtype=np.float32) / sr  # 1.0 s -> 4 bins at 4.0 fps
    pcm = 0.5 * np.sin(2 * np.pi * 440.0 * t)

    padded = compute_audio_cues_from_pcm(pcm, sr=sr, target_fps=4.0, n_frames_hint=6)
    assert padded.shape == (6, 8)
    assert np.all(padded[:, 7] == 1.0)
    assert np.all(padded[4:, :7] == 0.0)

    truncated = compute_audio_cues_from_pcm(pcm, sr=sr, target_fps=4.0, n_frames_hint=2)
    assert truncated.shape == (2, 8)
    assert np.all(truncated[:, 7] == 1.0)


def test_audio_cues_rejects_hostile_inputs(tmp_path: Path):
    valid_pcm = np.zeros(1600, dtype=np.float32)

    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(valid_pcm, sr=0, target_fps=2.0)
    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(valid_pcm, sr=-16000, target_fps=2.0)
    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(valid_pcm, sr=16000, target_fps=0.0)
    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(valid_pcm, sr=16000, target_fps=-2.0)
    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(valid_pcm, sr=16000, target_fps=float("nan"))
    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(valid_pcm, sr=16000, target_fps=2.0, n_frames_hint=0)

    nan_pcm = np.array([0.0, np.nan, 0.1], dtype=np.float32)
    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(nan_pcm, sr=16000, target_fps=2.0)

    inf_pcm = np.array([0.0, np.inf, 0.1], dtype=np.float32)
    with pytest.raises(ValueError):
        compute_audio_cues_from_pcm(inf_pcm, sr=16000, target_fps=2.0)

    arr = np.zeros((4, 8), dtype=np.float32)
    for bad_id in ("", "   ", ".", "..", "../escape", "a/b", "a\\b"):
        with pytest.raises(ValueError):
            save_audio_cues(arr, bad_id, tmp_path)
        with pytest.raises(ValueError):
            load_audio_cues(bad_id, tmp_path)

    bad_nan = arr.copy()
    bad_nan[0, 1] = np.nan
    with pytest.raises(ValueError):
        save_audio_cues(bad_nan, "vid_ok", tmp_path)

    bad_inf = arr.copy()
    bad_inf[1, 0] = np.inf
    with pytest.raises(ValueError):
        save_audio_cues(bad_inf, "vid_ok", tmp_path)

    with pytest.raises(ValueError):
        save_audio_cues(np.zeros((4, 5), dtype=np.float32), "vid_ok", tmp_path)


def test_audio_cues_save_load_roundtrip(tmp_path: Path):
    assert load_audio_cues("missing_vid", tmp_path) is None

    sr = 8000
    t = np.arange(sr, dtype=np.float32) / sr
    pcm = 0.6 * np.sin(2 * np.pi * 200.0 * t)
    vec = compute_audio_cues_from_pcm(pcm, sr=sr, target_fps=4.0)
    assert vec.shape == (4, 8)
    assert vec.dtype == np.float32

    saved = save_audio_cues(vec, "clip_audio_01", tmp_path)
    assert saved.is_file()
    raw = np.load(saved)
    assert raw.dtype == np.float16

    loaded = load_audio_cues("clip_audio_01", tmp_path)
    assert loaded is not None
    assert loaded.dtype == np.float32
    assert loaded.shape == vec.shape
    assert np.allclose(loaded, vec, atol=1e-2)


def test_extract_audio_cues_video_handles_silent_and_ffmpeg_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    with pytest.raises(FileNotFoundError):
        extract_audio_cues_video(tmp_path / "does_not_exist.mp4")

    # Real silent synthetic AVI (no audio stream)
    silent_avi = tmp_path / "silent_cctv.avi"
    writer = cv2.VideoWriter(
        str(silent_avi), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48)
    )
    assert writer.isOpened()
    for _ in range(20):  # 2.0 seconds at 10 fps
        writer.write(np.full((48, 64, 3), 30, dtype=np.uint8))
    writer.release()

    out_silent = extract_audio_cues_video(silent_avi, target_fps=2.0, n_frames_hint=4)
    assert out_silent.shape == (4, 8)
    assert np.all(out_silent == 0.0)
    assert np.all(out_silent[:, 7] == 0.0)

    # Simulated ffmpeg non-zero exit
    def _fake_fail(*args, **kwargs):
        return subprocess.CompletedProcess(args=args[0], returncode=1, stdout=b"", stderr=b"no audio")

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    out_fail = extract_audio_cues_video(silent_avi, target_fps=2.0, n_frames_hint=5)
    assert out_fail.shape == (5, 8)
    assert np.all(out_fail == 0.0)
    assert np.all(out_fail[:, 7] == 0.0)

    # Simulated missing ffmpeg binary
    def _fake_missing(*args, **kwargs):
        raise FileNotFoundError("ffmpeg not found")

    monkeypatch.setattr(subprocess, "run", _fake_missing)
    out_missing = extract_audio_cues_video(silent_avi, target_fps=2.0, n_frames_hint=3)
    assert out_missing.shape == (3, 8)
    assert np.all(out_missing == 0.0)

    # Simulated successful ffmpeg PCM16 output
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone_i16 = (0.7 * np.sin(2 * np.pi * 180.0 * t) * 32767.0).astype("<i2")

    def _fake_ok(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout=tone_i16.tobytes(), stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", _fake_ok)
    out_ok = extract_audio_cues_video(silent_avi, sr=sr, target_fps=2.0)
    assert out_ok.shape == (2, 8)
    assert np.isfinite(out_ok).all()
    assert out_ok[:, 0].max() > 0.0
    assert np.all(out_ok[:, 7] == 1.0)


def test_cache_audio_cues_cli_sharding_resume_and_dry_run(tmp_path: Path):
    from scripts.cache_audio_cues import main as cli_main

    videos: list[tuple[str, Path]] = []
    for idx in range(4):
        vid = f"xd_vid_{idx:03d}"
        vp = tmp_path / f"{vid}.avi"
        writer = cv2.VideoWriter(str(vp), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for _ in range(10):  # 1.0 s -> 2 bins at 2 fps
            writer.write(np.full((48, 64, 3), 25, dtype=np.uint8))
        writer.release()
        videos.append((vid, vp))

    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path"])
        w.writeheader()
        for vid, vp in videos:
            w.writerow({"video_id": vid, "path": str(vp)})

    out_dir = tmp_path / "cache_audio"
    rc_dry = cli_main(
        ["--manifest", str(manifest), "--out-dir", str(out_dir), "--shard", "1/2", "--dry-run"]
    )
    assert rc_dry == 0
    assert not out_dir.exists()

    rc1 = cli_main(
        ["--manifest", str(manifest), "--out-dir", str(out_dir), "--shard", "1/2", "--resume"]
    )
    rc2 = cli_main(
        ["--manifest", str(manifest), "--out-dir", str(out_dir), "--shard", "2/2", "--resume"]
    )
    assert rc1 == 0 and rc2 == 0

    for vid, _ in videos:
        arr = load_audio_cues(vid, out_dir)
        assert arr is not None
        assert arr.ndim == 2 and arr.shape[1] == 8
        assert arr.shape[0] >= 1
        assert np.isfinite(arr).all()
        assert np.all(arr[:, 7] == 0.0)  # silent synthetic AVIs

    # Second run with --resume skips all already-cached videos
    rc3 = cli_main(
        ["--manifest", str(manifest), "--out-dir", str(out_dir), "--shard", "1/1", "--resume"]
    )
    assert rc3 == 0
