# -*- coding: utf-8 -*-
"""Offline CPU tests for scripts/generate_train_pseudo_labels.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from vad.embed.cache import save_embeddings
from vad.verify.qwen3_soft import Qwen3SoftVerifier


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> Path:
    fieldnames = ["video_id", "path", "n_frames", "fps", "dataset"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def test_leakage_guard_raises_on_forbidden_overlap(tmp_path):
    from scripts.generate_train_pseudo_labels import assert_no_manifest_overlap

    train_rows = [
        {"video_id": "Shoplifting001_x264", "path": "/tmp/a.mp4", "n_frames": "600", "fps": "30", "dataset": "ucf_crime"},
        {"video_id": "Arson002_x264", "path": "/tmp/b.mp4", "n_frames": "600", "fps": "30", "dataset": "ucf_crime"},
    ]
    forbidden = _write_manifest(
        tmp_path / "ucf_test.csv",
        [{"video_id": "Arson002_x264", "path": "/tmp/b.mp4", "n_frames": "600", "fps": "30", "dataset": "ucf_crime"}],
    )
    with pytest.raises(RuntimeError, match="leakage|overlap|Arson002_x264"):
        assert_no_manifest_overlap(train_rows, [forbidden])

    # Non-overlapping forbidden manifest passes cleanly
    clean_forbidden = _write_manifest(
        tmp_path / "xd_test.csv",
        [{"video_id": "v=other_label_A", "path": "/tmp/c.mp4", "n_frames": "600", "fps": "30", "dataset": "xd_violence"}],
    )
    assert_no_manifest_overlap(train_rows, [clean_forbidden])


def test_class_filter_selects_weak_classes_and_skips_normal():
    from scripts.generate_train_pseudo_labels import filter_rows_by_classes

    rows = [
        {"video_id": "Normal_Videos001_x264", "path": "/tmp/Normal/a.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"},
        {"video_id": "Shoplifting010_x264", "path": "/tmp/Shoplifting/b.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"},
        {"video_id": "Arson005_x264", "path": "/tmp/Arson/c.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"},
        {"video_id": "Fighting003_x264", "path": "/tmp/Fighting/d.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"},
    ]
    selected = filter_rows_by_classes(rows, "Shoplifting,Arson")
    assert [r["video_id"] for r in selected] == ["Shoplifting010_x264", "Arson005_x264"]

    all_abn = filter_rows_by_classes(rows, "ALL")
    assert [r["video_id"] for r in all_abn] == ["Shoplifting010_x264", "Arson005_x264", "Fighting003_x264"]


def test_resumable_pseudo_label_generation_writes_exact_npy_and_skips_cached(tmp_path):
    from scripts.generate_train_pseudo_labels import generate_pseudo_labels

    model_id = "fake/siglip2"
    fps = 2.0
    cache_dir = tmp_path / "emb_cache"
    out_dir = tmp_path / "pseudo_out"
    verdict_log = out_dir / "train_verdicts.jsonl"

    # 20s video at 30fps -> 600 frames; 40 embeddings at 2 fps
    vid = "Shoplifting001_x264"
    save_embeddings(np.ones((40, 16), dtype=np.float16), model_id, vid, fps, cache_dir)

    train_manifest = _write_manifest(
        tmp_path / "ucf_train_kb.csv",
        [
            {"video_id": vid, "path": "/tmp/shop1.mp4", "n_frames": "600", "fps": "30", "dataset": "ucf_crime"},
            {"video_id": "Normal_Videos001_x264", "path": "/tmp/Normal/n1.mp4", "n_frames": "600", "fps": "30", "dataset": "ucf_crime"},
        ],
    )
    forbidden_manifest = _write_manifest(
        tmp_path / "ucf_test.csv",
        [{"video_id": "Abuse001_x264", "path": "/tmp/test1.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"}],
    )

    calls = {"count": 0}

    def fake_logit_runner(system_prompt: str, user_prompt: str, frames):
        calls["count"] += 1
        # Return high Yes probability for all clips
        return (3.0, -1.0)

    def fake_loader(video_path: str, timestamps_s: tuple[float, ...]):
        return [f"frame@{t}" for t in timestamps_s]

    verifier = Qwen3SoftVerifier(logit_runner=fake_logit_runner, prompt_domain="cctv_subtle_v2")

    summary1 = generate_pseudo_labels(
        train_manifest=train_manifest,
        forbidden_manifests=[forbidden_manifest],
        classes_spec="Shoplifting,Arson",
        model_id=model_id,
        sample_fps=fps,
        cache_dir=cache_dir,
        out_dir=out_dir,
        verdict_log=verdict_log,
        verifier=verifier,
        clip_loader=fake_loader,
        window_s=10.0,
        stride_s=6.0,
        n_frames=6,
    )
    assert summary1["videos_processed"] == 1
    assert summary1["clips_newly_scored"] > 0
    first_call_count = calls["count"]
    assert first_call_count == summary1["clips_newly_scored"]

    npy_path = out_dir / f"{vid}.npy"
    assert npy_path.is_file()
    arr = np.load(npy_path)
    assert arr.shape == (40,)
    assert arr.dtype == np.float16
    assert np.isfinite(arr).all()
    assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
    assert float(arr.max()) > 0.90

    # Verify JSONL log was written
    lines = [json.loads(ln) for ln in verdict_log.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    assert len(lines) == first_call_count

    # Second run resumes from JSONL log -> 0 new VLM calls!
    summary2 = generate_pseudo_labels(
        train_manifest=train_manifest,
        forbidden_manifests=[forbidden_manifest],
        classes_spec="Shoplifting,Arson",
        model_id=model_id,
        sample_fps=fps,
        cache_dir=cache_dir,
        out_dir=out_dir,
        verdict_log=verdict_log,
        verifier=verifier,
        clip_loader=fake_loader,
        window_s=10.0,
        stride_s=6.0,
        n_frames=6,
    )
    assert summary2["clips_newly_scored"] == 0
    assert calls["count"] == first_call_count


def test_class_conditioned_prompt_injects_sop_cues_and_rejects_normal():
    from scripts.generate_train_pseudo_labels import DEFAULT_SOP_YAML, build_class_conditioned_prompt

    sys_p, usr_p = build_class_conditioned_prompt(["Shoplifting"], DEFAULT_SOP_YAML)
    assert "Yes" in sys_p and "No" in sys_p
    assert "Shoplifting" in usr_p and "concealing merchandise" in usr_p.lower()
    assert "normal" in usr_p.lower()
    with pytest.raises(ValueError, match="Normal"):
        build_class_conditioned_prompt(["Normal"], DEFAULT_SOP_YAML)


def test_filter_rows_supports_xd_violence_multilabel_classes():
    from scripts.generate_train_pseudo_labels import filter_rows_by_classes

    rows = [
        {"video_id": "v=abc__label_B6-0-0", "path": "/tmp/a.mp4", "dataset": "xd_violence", "labels": "RoadAccidents"},
        {"video_id": "v=def__label_A", "path": "/tmp/b.mp4", "dataset": "xd_violence", "labels": "Normal"},
        {"video_id": "v=ghi__label_B1-B2-0", "path": "/tmp/c.mp4", "dataset": "xd_violence", "labels": "Fighting|Shooting"},
    ]
    sel = filter_rows_by_classes(rows, "RoadAccidents,Shooting")
    assert [r["video_id"] for r in sel] == ["v=abc__label_B6-0-0", "v=ghi__label_B1-B2-0"]


def test_within_video_relative_calibration_sharpens_subtle_peaks_safely():
    from scripts.generate_train_pseudo_labels import calibrate_within_video_pseudo_scores

    raw = np.array([0.08, 0.10, 0.09, 0.35, 0.42, 0.11], dtype=np.float32)
    cal = calibrate_within_video_pseudo_scores(raw, baseline_q=0.25, gain=1.5)
    assert cal.shape == raw.shape and np.isfinite(cal).all()
    assert 0.0 <= float(cal.min()) and float(cal.max()) <= 1.0
    assert float(cal[4]) > 0.70 and float(cal[0]) < 0.45

    flat = np.array([0.05, 0.06, 0.05, 0.06], dtype=np.float32)
    assert float(calibrate_within_video_pseudo_scores(flat).max()) < 0.5


def test_class_conditioned_generate_pseudo_labels_passes_class_prompt_and_keeps_leakage_gate(tmp_path):
    from scripts.generate_train_pseudo_labels import generate_pseudo_labels

    model_id = "fake/siglip2"
    fps = 2.0
    cache_dir = tmp_path / "emb_cache"
    out_dir = tmp_path / "pseudo_cc"
    verdict_log = out_dir / "train_verdicts.jsonl"
    vid = "Shoplifting009_x264"
    save_embeddings(np.ones((40, 16), dtype=np.float16), model_id, vid, fps, cache_dir)

    train_manifest = _write_manifest(
        tmp_path / "ucf_train_kb.csv",
        [{"video_id": vid, "path": "/tmp/s9.mp4", "n_frames": "600", "fps": "30", "dataset": "ucf_crime"}],
    )
    forbidden = _write_manifest(
        tmp_path / "ucf_test.csv",
        [{"video_id": "Abuse001_x264", "path": "/tmp/t.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"}],
    )
    seen_prompts: list[str] = []

    def mock_logits(sys_p: str, usr_p: str, frames):
        seen_prompts.append(usr_p)
        return (1.0, 0.0) if len(seen_prompts) == 2 else (-2.0, 2.0)

    verifier = Qwen3SoftVerifier(logit_runner=mock_logits, prompt_domain="cctv_subtle_v2")
    summary = generate_pseudo_labels(
        train_manifest=train_manifest,
        forbidden_manifests=[forbidden],
        classes_spec="Shoplifting",
        model_id=model_id,
        sample_fps=fps,
        cache_dir=cache_dir,
        out_dir=out_dir,
        verdict_log=verdict_log,
        verifier=verifier,
        clip_loader=lambda p, ts: ["f"] * len(ts),
        window_s=8.0,
        stride_s=6.0,
        n_frames=4,
        class_conditioned=True,
        relative_norm=True,
    )
    assert summary["videos_processed"] == 1
    assert seen_prompts and all("Shoplifting" in p for p in seen_prompts)
    arr = np.load(out_dir / f"{vid}.npy")
    assert arr.shape == (40,) and np.isfinite(arr).all() and float(arr.max()) > 0.70


def test_leakage_guard_rejects_empty_forbidden_manifests():
    from scripts.generate_train_pseudo_labels import assert_no_manifest_overlap

    train_rows = [{"video_id": "Shoplifting001_x264", "path": "/tmp/a.mp4", "dataset": "ucf_crime"}]
    with pytest.raises(ValueError, match="forbidden_manifests"):
        assert_no_manifest_overlap(train_rows, [])


def test_class_conditioned_verdict_cache_rejects_stale_blind_log(tmp_path):
    from scripts.generate_train_pseudo_labels import generate_pseudo_labels

    model_id = "fake/siglip2"
    fps = 2.0
    cache_dir = tmp_path / "emb_cache"
    out_dir = tmp_path / "pseudo_mix"
    verdict_log = out_dir / "train_verdicts.jsonl"
    vid = "Shoplifting011_x264"
    save_embeddings(np.ones((40, 16), dtype=np.float16), model_id, vid, fps, cache_dir)

    train_manifest = _write_manifest(
        tmp_path / "ucf_train_kb.csv",
        [{"video_id": vid, "path": "/tmp/s11.mp4", "n_frames": "600", "fps": "30", "dataset": "ucf_crime"}],
    )
    forbidden = _write_manifest(
        tmp_path / "ucf_test.csv",
        [{"video_id": "Abuse001_x264", "path": "/tmp/t.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"}],
    )
    verifier = Qwen3SoftVerifier(logit_runner=lambda s, u, f: (1.0, 0.0), prompt_domain="cctv_subtle_v2")
    # First run writes blind verdicts
    generate_pseudo_labels(
        train_manifest=train_manifest,
        forbidden_manifests=[forbidden],
        classes_spec="Shoplifting",
        model_id=model_id,
        sample_fps=fps,
        cache_dir=cache_dir,
        out_dir=out_dir,
        verdict_log=verdict_log,
        verifier=verifier,
        clip_loader=lambda p, ts: ["f"] * len(ts),
        class_conditioned=False,
    )
    # Reusing the blind verdict log in class_conditioned mode must raise RuntimeError!
    with pytest.raises(RuntimeError, match="mode|class_conditioned|mismatch"):
        generate_pseudo_labels(
            train_manifest=train_manifest,
            forbidden_manifests=[forbidden],
            classes_spec="Shoplifting",
            model_id=model_id,
            sample_fps=fps,
            cache_dir=cache_dir,
            out_dir=out_dir,
            verdict_log=verdict_log,
            verifier=verifier,
            clip_loader=lambda p, ts: ["f"] * len(ts),
            class_conditioned=True,
        )
