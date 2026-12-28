# -*- coding: utf-8 -*-
"""Unit tests for scripts/classify_datastec_vlm.py and Data_stec VLM low-shot fallback (CPU-only)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest


def test_parse_vlm_class_json_valid_fenced_and_invalid():
    from scripts.classify_datastec_vlm import parse_vlm_class_json

    ok = parse_vlm_class_json(
        '{"event_type": "Unauthorized_Access", "confidence": 0.91, "caption": "Person jumps over fence."}'
    )
    assert ok["event_type"] == "Unauthorized_Access"
    assert ok["confidence"] == pytest.approx(0.91)

    fenced = parse_vlm_class_json(
        '```json\n{"event_type": "Sleeping_On_Duty", "confidence": 0.85, "caption": "Guard asleep at desk."}\n```'
    )
    assert fenced["event_type"] == "Sleeping_On_Duty"

    with pytest.raises(ValueError, match="event_type"):
        parse_vlm_class_json('{"event_type": "Martian_Invasion", "confidence": 0.9, "caption": "x"}')
    with pytest.raises(ValueError, match="confidence"):
        parse_vlm_class_json('{"event_type": "Fighting", "confidence": 1.5, "caption": "x"}')
    with pytest.raises(ValueError, match="JSON"):
        parse_vlm_class_json("not json at all")


def test_classify_datastec_videos_resumable_and_exports_review_csv(tmp_path: Path):
    from scripts.classify_datastec_vlm import classify_datastec_videos

    manifest = tmp_path / "stec.csv"
    rows = [
        {"video_id": "v_jump", "path": str(tmp_path / "jump.mp4"), "split": "NHẢY", "dataset": "data_stec"},
        {"video_id": "v_unk1", "path": str(tmp_path / "u1.mp4"), "split": "SmartHome Bench LLM", "dataset": "data_stec"},
        {"video_id": "v_unk2", "path": str(tmp_path / "u2.mp4"), "split": "SmartHome Bench LLM", "dataset": "data_stec"},
    ]
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "split", "dataset"])
        w.writeheader()
        w.writerows(rows)

    out_jsonl = tmp_path / "preds.jsonl"
    # Pre-seed v_jump in cache so it must be skipped on first run
    out_jsonl.write_text(
        json.dumps({"video_id": "v_jump", "event_type": "Unauthorized_Access", "confidence": 0.95, "caption": "cached"})
        + "\n",
        encoding="utf-8",
    )

    calls: list[str] = []

    def fake_runner(sys_p: str, user_p: str, frames):
        calls.append(user_p)
        if len(calls) == 1:
            return '{"event_type": "Stealing", "confidence": 0.72, "caption": "Item taken"}'
        return '{"event_type": "Fallen_Person", "confidence": 0.94, "caption": "Person fell"}'

    review_csv = tmp_path / "triage.csv"
    summary = classify_datastec_videos(
        manifest_path=manifest,
        out_jsonl=out_jsonl,
        export_review_csv=review_csv,
        json_runner=fake_runner,
        frame_loader=lambda vp, n: ["f"] * n,
    )
    assert summary["total_videos"] == 3
    assert summary["newly_classified"] == 2
    assert len(calls) == 2

    # Review CSV contains only Unknown-folder videos sorted by confidence descending
    with open(review_csv, newline="", encoding="utf-8-sig") as f:
        rev_rows = list(csv.DictReader(f))
    assert [r["video_id"] for r in rev_rows] == ["v_unk2", "v_unk1"]
    assert rev_rows[0]["event_type"] == "Fallen_Person"


def test_cross_validate_datastec_head_vlm_fallback_rescues_low_shot():
    from scripts.eval_datastec import cross_validate_datastec_head

    rng = np.random.default_rng(7)
    # 15 Stealing + 15 Normal + 3 Unauthorized_Access with overlapping features so MLP alone gets 0.0 F1 on UA
    feats = np.vstack([
        rng.normal(loc=2.0, scale=0.3, size=(15, 8)),
        rng.normal(loc=-2.0, scale=0.3, size=(15, 8)),
        rng.normal(loc=2.0, scale=0.3, size=(3, 8)),
    ]).astype(np.float32)
    labels = ["Stealing"] * 15 + ["Normal"] * 15 + ["Unauthorized_Access"] * 3
    vids = [f"s_{i}" for i in range(15)] + [f"n_{i}" for i in range(15)] + [f"ua_{i}" for i in range(3)]

    vlm_preds = {
        "ua_0": ("Unauthorized_Access", 0.92),
        "ua_1": ("Unauthorized_Access", 0.88),
        "ua_2": ("Unauthorized_Access", 0.81),
        # High-support class prediction must NOT override Stealing even if high confidence
        "s_0": ("Normal", 0.99),
    }

    res_no_vlm = cross_validate_datastec_head(feats, labels, n_splits=5, epochs=20, seed=42, device="cpu")
    res_vlm = cross_validate_datastec_head(
        feats, labels, n_splits=5, epochs=20, seed=42, device="cpu",
        video_ids=vids, vlm_preds=vlm_preds, low_shot_threshold=5, vlm_fallback_conf=0.70,
    )
    assert res_no_vlm["oof_per_class"]["Unauthorized_Access"]["f1"] == 0.0
    assert res_vlm["oof_per_class"]["Unauthorized_Access"]["recall"] == 1.0
    assert res_vlm["oof_per_class"]["Unauthorized_Access"]["f1"] > 0.4
    assert res_vlm["oof_per_class"]["Normal"]["f1"] >= 0.9


def test_find_peak_motion_window_s_localizes_burst_and_handles_short_video():
    from scripts.classify_datastec_vlm import find_peak_motion_window_s

    # 60s video at 2 fps -> 120 samples; mostly static on axis 0, 2s burst at t=40s (indices 80..83)
    embs = np.zeros((120, 8), dtype=np.float32)
    embs[:, 0] = 1.0
    embs[80:84, 0] = 0.0
    embs[80:84, 1] = 1.0

    start_s, end_s = find_peak_motion_window_s(embs, sample_fps=2.0, window_s=8.0)
    assert abs((end_s - start_s) - 8.0) < 1e-3
    assert abs(start_s - 36.0) <= 1.5
    assert abs(end_s - 44.0) <= 1.5

    # Short video (dur=5s <= window_s=8s) returns (0.0, 5.0)
    short_embs = np.ones((10, 8), dtype=np.float32)
    s0, e0 = find_peak_motion_window_s(short_embs, sample_fps=2.0, window_s=8.0)
    assert s0 == pytest.approx(0.0, abs=1e-6)
    assert e0 == pytest.approx(5.0, abs=1e-6)

    with pytest.raises(ValueError):
        find_peak_motion_window_s(embs, sample_fps=0.0, window_s=8.0)
    with pytest.raises(ValueError):
        find_peak_motion_window_s(embs, sample_fps=2.0, window_s=-1.0)


def test_find_mil_peak_window_and_pairwise_disambiguate():
    from scripts.classify_datastec_vlm import (
        PAIRWISE_DISAMBIG_PROMPTS,
        disambiguate_pair_vlm,
        find_mil_peak_window_s,
    )
    from vad.verify.qwen3_soft import Qwen3SoftVerifier

    # 60s video @ 2fps; MIL peak at indices 80..85 (40s..42.5s)
    probs = np.full(120, 0.05, dtype=np.float32)
    probs[80:86] = 0.92
    s, e = find_mil_peak_window_s(probs, sample_fps=2.0, window_s=8.0)
    assert 36.5 <= s <= 38.5 and 44.5 <= e <= 46.5
    assert ("Stealing", "Unauthorized_Access") in PAIRWISE_DISAMBIG_PROMPTS
    assert ("Fallen_Person", "Sleeping_On_Duty") in PAIRWISE_DISAMBIG_PROMPTS

    v_yes = Qwen3SoftVerifier(logit_runner=lambda sys_p, usr_p, f: (3.0, -1.0))
    chosen_a, p_a = disambiguate_pair_vlm(v_yes, ["f1", "f2"], "Stealing", "Unauthorized_Access")
    assert chosen_a == "Stealing" and p_a > 0.90

    v_no = Qwen3SoftVerifier(logit_runner=lambda sys_p, usr_p, f: (-3.0, 1.0))
    chosen_b, p_b = disambiguate_pair_vlm(v_no, ["f1", "f2"], "Stealing", "Unauthorized_Access")
    assert chosen_b == "Unauthorized_Access" and p_b < 0.10


def test_classify_datastec_pairwise_mode_resumable_and_nonnegative_cached_count(tmp_path: Path):
    from scripts.classify_datastec_vlm import classify_datastec_videos

    manifest = tmp_path / "stec_pair.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "split", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "v1", "path": str(tmp_path / "v1.mp4"), "split": "NHẢY", "dataset": "data_stec"})
        w.writerow({"video_id": "v2", "path": str(tmp_path / "v2.mp4"), "split": "NGÃ", "dataset": "data_stec"})

    out_jsonl = tmp_path / "pairwise.jsonl"
    calls = {"n": 0}

    def fake_logits(sys_p: str, usr_p: str, frames):
        calls["n"] += 1
        return (2.0, -1.0)

    s1 = classify_datastec_videos(
        manifest_path=manifest,
        out_jsonl=out_jsonl,
        only_labelled=True,
        mode="pairwise",
        logit_runner=fake_logits,
        frame_loader=lambda vp, n: ["f"] * n,
    )
    assert s1["total_videos"] == 2
    assert s1["newly_classified"] == 4  # 2 videos x 2 pairs
    assert s1["cached_reused"] == 0
    assert calls["n"] == 4

    # Re-run reuses all 4 cached pair verdicts -> 0 new calls, cached_reused == 4!
    s2 = classify_datastec_videos(
        manifest_path=manifest,
        out_jsonl=out_jsonl,
        only_labelled=True,
        mode="pairwise",
        logit_runner=fake_logits,
        frame_loader=lambda vp, n: ["f"] * n,
    )
    assert s2["newly_classified"] == 0
    assert s2["cached_reused"] == 4
    assert calls["n"] == 4


def test_classify_datastec_respects_external_labels_for_only_labelled_and_only_unknown(tmp_path: Path):
    from scripts.classify_datastec_vlm import classify_datastec_videos

    manifest = tmp_path / "stec_ext.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "split", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "v_lbl", "path": str(tmp_path / "v_lbl.mp4"), "split": "NGÃ", "dataset": "data_stec"})
        w.writerow({"video_id": "v_ext", "path": str(tmp_path / "v_ext.mp4"), "split": "SmartHome Bench LLM", "dataset": "data_stec"})
        w.writerow({"video_id": "v_oos", "path": str(tmp_path / "v_oos.mp4"), "split": "SmartHome Bench LLM", "dataset": "data_stec"})

    ext_csv = tmp_path / "ext.csv"
    ext_csv.write_text("video_id,event_type\nv_ext,Unauthorized_Access\n", encoding="utf-8")

    seen_lbl: list[str] = []

    def fake_json(sys_p: str, usr_p: str, frames):
        seen_lbl.append(frames[0])
        return '{"event_type": "Normal", "confidence": 0.9, "caption": "ok"}'

    s_lbl = classify_datastec_videos(
        manifest_path=manifest,
        out_jsonl=tmp_path / "lbl.jsonl",
        only_labelled=True,
        external_labels_path=ext_csv,
        json_runner=fake_json,
        frame_loader=lambda vp, n: [Path(vp).stem] * n,
    )
    assert s_lbl["total_videos"] == 2
    assert set(seen_lbl) == {"v_lbl", "v_ext"}

    seen_unk: list[str] = []
    s_unk = classify_datastec_videos(
        manifest_path=manifest,
        out_jsonl=tmp_path / "unk.jsonl",
        only_unknown=True,
        external_labels_path=ext_csv,
        json_runner=lambda sp, up, f: (seen_unk.append(f[0]) or '{"event_type": "Unknown", "confidence": 0.8, "caption": "oos"}'),
        frame_loader=lambda vp, n: [Path(vp).stem] * n,
    )
    assert s_unk["total_videos"] == 1
    assert seen_unk == ["v_oos"]

