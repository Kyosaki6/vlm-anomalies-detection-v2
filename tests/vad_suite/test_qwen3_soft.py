# -*- coding: utf-8 -*-
"""Unit tests for vad/verify/qwen3_soft.py (CPU-only, no model downloads)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from vad.graph.graphrag import SurveillanceGraphRAG
from vad.rag.store import PastEventMatch, PastEventRecord
from vad.types import EventType, Window
from vad.verify.qwen3_soft import (
    Qwen3SoftVerifier,
    SoftClipVerdict,
    fuse_three_way,
    fuse_vlm_residual,
    plan_peak_centered_clips,
    project_vlm_scores_with_decay,
    tune_three_way_weights,
    yes_no_probability,
)


def test_fuse_vlm_residual_preserves_unevaluated_normal_frames():
    base = np.full(40, 0.01, dtype=np.float64)
    base[20:26] = 0.85
    verdicts = [SoftClipVerdict(video_id="V1", start_s=10.0, end_s=13.0, p_vlm=0.9999)]
    fused = fuse_vlm_residual(base, sample_fps=2.0, verdicts=verdicts, vlm_weight=0.2, vlm_temp=3.0, decay_tau_s=2.0)
    # Far outside evaluated clip -> stays near 0.01 (NOT dragged up toward 0.5!)
    assert fused[0] < 0.02
    # Inside evaluated clip -> boosted slightly toward calibrated VLM score
    assert fused[22] > base[22]


def test_fuse_vlm_residual_asymmetric_symmetric_parity():
    base = np.array([0.1, 0.4, 0.85, 0.95, 0.2], dtype=np.float64)
    verdicts = [SoftClipVerdict(video_id="V1", start_s=0.0, end_s=2.5, p_vlm=0.05)]
    fused = fuse_vlm_residual(
        base, sample_fps=2.0, verdicts=verdicts, vlm_weight=0.15, vlm_temp=3.0, decay_tau_s=6.0
    )
    # Exact pre-change symmetric formula: (1 - w*m) * base + w*m * p_cal
    p_cal = 1.0 / (1.0 + np.exp(-np.log(0.05 / 0.95) / 3.0))
    expected = (1.0 - 0.15) * base + 0.15 * p_cal
    assert np.array_equal(fused, expected)
    # Explicit vlm_weight_down=None must be byte-identical
    fused_none = fuse_vlm_residual(
        base,
        sample_fps=2.0,
        verdicts=verdicts,
        vlm_weight=0.15,
        vlm_temp=3.0,
        decay_tau_s=6.0,
        vlm_weight_down=None,
        high_conf_floor=0.75,
    )
    assert np.array_equal(fused, fused_none)


def test_fuse_vlm_residual_asymmetric_boost_only():
    # Low base with high VLM -> lifted; high base with low VLM -> unchanged
    base = np.array([0.30, 0.85], dtype=np.float64)
    verdicts = [
        SoftClipVerdict(video_id="V1", start_s=0.0, end_s=0.5, p_vlm=0.95),
        SoftClipVerdict(video_id="V1", start_s=0.5, end_s=1.0, p_vlm=0.05),
    ]
    fused = fuse_vlm_residual(
        base,
        sample_fps=2.0,
        verdicts=verdicts,
        vlm_weight=0.2,
        vlm_temp=3.0,
        decay_tau_s=0.0,
        vlm_weight_down=0.0,
        high_conf_floor=0.75,
    )
    assert fused[0] > 0.30
    assert fused[1] == pytest.approx(0.85, abs=1e-12)


def test_fuse_vlm_residual_asymmetric_high_conf_protection():
    base = np.array([0.60, 0.90], dtype=np.float64)
    verdicts = [SoftClipVerdict(video_id="V1", start_s=0.0, end_s=1.0, p_vlm=0.05)]
    fused = fuse_vlm_residual(
        base,
        sample_fps=2.0,
        verdicts=verdicts,
        vlm_weight=0.2,
        vlm_temp=3.0,
        decay_tau_s=0.0,
        vlm_weight_down=0.1,
        high_conf_floor=0.75,
    )
    drop_mid = base[0] - fused[0]
    drop_high = base[1] - fused[1]
    assert drop_mid > 0.0
    assert 0.0 < drop_high < drop_mid
    assert np.isfinite(fused).all()
    assert ((fused >= 0.0) & (fused <= 1.0)).all()


def test_fuse_vlm_residual_asymmetric_invalid_params():
    base = np.array([0.5, 0.5], dtype=np.float64)
    verdicts = [SoftClipVerdict(video_id="V1", start_s=0.0, end_s=1.0, p_vlm=0.5)]
    with pytest.raises(ValueError, match="vlm_weight_down"):
        fuse_vlm_residual(base, sample_fps=2.0, verdicts=verdicts, vlm_weight_down=-0.1)
    with pytest.raises(ValueError, match="vlm_weight_down"):
        fuse_vlm_residual(base, sample_fps=2.0, verdicts=verdicts, vlm_weight_down=1.1)
    with pytest.raises(ValueError, match="high_conf_floor"):
        fuse_vlm_residual(base, sample_fps=2.0, verdicts=verdicts, vlm_weight_down=0.05, high_conf_floor=1.2)


def test_fuse_vlm_residual_adaptive_decay_short_vs_long_clip():
    # 40 samples at 2 fps = 20s; verdict inside [8, 10] (2s) vs [8, 20] (12s)
    base = np.full(40, 0.2, dtype=np.float64)
    short_v = [SoftClipVerdict(video_id="V1", start_s=8.0, end_s=10.0, p_vlm=0.98)]
    long_v = [SoftClipVerdict(video_id="V1", start_s=8.0, end_s=20.0, p_vlm=0.98)]

    fused_short_fixed = fuse_vlm_residual(
        base, sample_fps=2.0, verdicts=short_v, vlm_weight=0.2, decay_tau_s=6.0, adaptive_decay=False
    )
    fused_short_adapt = fuse_vlm_residual(
        base, sample_fps=2.0, verdicts=short_v, vlm_weight=0.2, decay_tau_s=6.0, adaptive_decay=True
    )
    fused_long_adapt = fuse_vlm_residual(
        base, sample_fps=2.0, verdicts=long_v, vlm_weight=0.2, decay_tau_s=6.0, adaptive_decay=True
    )
    # At t = 4.25s (index 8, dist = 3.75s before start_s=8.0), adaptive short clip decays much faster
    assert fused_short_adapt[8] < fused_short_fixed[8]
    assert fused_short_adapt[8] < fused_long_adapt[8]
    # Inside the clip (index 17, t=8.75s), both have m=1.0 so identical
    assert fused_short_adapt[17] == pytest.approx(fused_short_fixed[17], abs=1e-12)


def test_fuse_vlm_residual_contrast_gate_protects_peak_and_suppresses_flat_fp():
    # Localized anomalous peak (e.g. dark burglary): med=0.05, peak=0.85 -> contrast=0.80
    anom_base = np.full(20, 0.05, dtype=np.float64)
    anom_base[8:12] = 0.85
    # Flat normal-video FP: med=0.75, region=0.80 -> contrast=0.05
    fp_base = np.full(20, 0.75, dtype=np.float64)
    fp_base[8:12] = 0.80
    verdicts = [SoftClipVerdict(video_id="V1", start_s=4.0, end_s=6.0, p_vlm=0.02)]

    anom_sym = fuse_vlm_residual(
        anom_base, sample_fps=2.0, verdicts=verdicts, vlm_weight=0.15, decay_tau_s=0.0
    )
    anom_gated = fuse_vlm_residual(
        anom_base, sample_fps=2.0, verdicts=verdicts, vlm_weight=0.15, decay_tau_s=0.0, contrast_gate_margin=0.25
    )
    fp_sym = fuse_vlm_residual(
        fp_base, sample_fps=2.0, verdicts=verdicts, vlm_weight=0.15, decay_tau_s=0.0
    )
    fp_gated = fuse_vlm_residual(
        fp_base, sample_fps=2.0, verdicts=verdicts, vlm_weight=0.15, decay_tau_s=0.0, contrast_gate_margin=0.25
    )

    # Localized peak loses far less score under contrast gating than symmetric suppression
    assert (anom_base[9] - anom_gated[9]) < 0.35 * (anom_base[9] - anom_sym[9])
    # Flat FP (contrast 0.05 < 0.25) gets full suppression identical to symmetric
    assert np.allclose(fp_gated, fp_sym)
    # Invalid margins rejected
    for bad in (-0.01, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="contrast_gate_margin"):
            fuse_vlm_residual(anom_base, sample_fps=2.0, verdicts=verdicts, contrast_gate_margin=bad)


def test_plan_peak_centered_clips_short_and_long_windows():
    # 60s video at 2 fps -> 120 samples
    scores = np.zeros(120, dtype=np.float64)
    scores[30] = 0.95  # peak at 15.25s

    short_win = Window(video_id="V1", start_s=12.0, end_s=18.0, score=0.95)
    plans = plan_peak_centered_clips(short_win, scores, sample_fps=2.0, video_duration_s=60.0)
    assert len(plans) == 1
    assert 8 <= len(plans[0].timestamps_s) <= 16
    assert abs(plans[0].end_s - plans[0].start_s - 10.0) < 1e-3

    # Long window (> 20s) -> multiple sliding 12s sub-windows
    long_win = Window(video_id="V1", start_s=5.0, end_s=40.0, score=0.95)
    long_plans = plan_peak_centered_clips(long_win, scores, sample_fps=2.0, video_duration_s=60.0)
    assert len(long_plans) >= 4
    assert all(8 <= len(p.timestamps_s) <= 16 for p in long_plans)


def test_plan_peak_centered_clips_multi_peak():
    # 30s video at 2 fps -> 60 samples, two distinct peaks inside an 18s window
    scores = np.full(60, 0.1, dtype=np.float64)
    scores[8] = 0.92   # peak 1 at 4.25s
    scores[32] = 0.88  # peak 2 at 16.25s
    win = Window(video_id="V1", start_s=1.0, end_s=19.0, score=0.92)

    single = plan_peak_centered_clips(win, scores, sample_fps=2.0, video_duration_s=30.0, clip_s=6.0, max_peaks=1)
    assert len(single) == 1

    multi = plan_peak_centered_clips(win, scores, sample_fps=2.0, video_duration_s=30.0, clip_s=6.0, max_peaks=2)
    assert len(multi) == 2
    assert multi[0].peak_s < multi[1].peak_s
    assert abs(multi[0].peak_s - 4.25) < 0.6
    assert abs(multi[1].peak_s - 16.25) < 0.6

    with pytest.raises(ValueError, match="max_peaks"):
        plan_peak_centered_clips(win, scores, sample_fps=2.0, video_duration_s=30.0, max_peaks=0)


def test_plan_peak_centered_clips_adaptive_zoom_short_burst():
    # 60s video at 2 fps; 1.5s burst collision around t=20s
    scores = np.zeros(120, dtype=np.float64)
    scores[40:43] = 0.95
    burst_win = Window(video_id="V1", start_s=19.5, end_s=21.0, score=0.95)

    legacy = plan_peak_centered_clips(burst_win, scores, sample_fps=2.0, video_duration_s=60.0, adaptive_zoom=False)
    zoomed = plan_peak_centered_clips(burst_win, scores, sample_fps=2.0, video_duration_s=60.0, adaptive_zoom=True)

    assert len(legacy) == 1 and len(zoomed) == 1
    assert abs((legacy[0].end_s - legacy[0].start_s) - 10.0) < 1e-3
    assert (zoomed[0].end_s - zoomed[0].start_s) <= 5.0
    assert 8 <= len(zoomed[0].timestamps_s) <= 16
    # Peak must remain inside zoomed clip
    assert zoomed[0].start_s <= zoomed[0].peak_s <= zoomed[0].end_s


def test_yes_no_probability_monotonic_and_stable():
    assert abs(yes_no_probability(0.0, 0.0) - 0.5) < 1e-9
    assert yes_no_probability(5.0, 0.0) > 0.99
    assert yes_no_probability(-5.0, 0.0) < 0.01
    assert yes_no_probability(1000.0, -1000.0) == 1.0
    with pytest.raises(ValueError):
        yes_no_probability(float("nan"), 0.0)


def test_project_vlm_scores_with_smooth_prior_decay():
    verdicts = [SoftClipVerdict(video_id="V1", start_s=10.0, end_s=14.0, p_vlm=0.9)]
    timeline = project_vlm_scores_with_decay(n_samples=60, sample_fps=2.0, verdicts=verdicts, prior=0.5, decay_tau_s=4.0)
    assert timeline.shape == (60,)
    # Inside [10, 14] -> sample index 20..27 should equal 0.9
    assert np.allclose(timeline[20:28], 0.9)
    # Outside -> decays smoothly toward 0.5 (never hard-zeroed!)
    assert 0.5 < timeline[18] < 0.9
    assert 0.5 <= timeline[0] < timeline[18]


def test_tune_three_way_weights_prefers_informative_branch():
    # VLM + Temp carry strong signal, RAG is noisy -> tuner should achieve near-1.0 AUC
    y1 = np.array([False] * 10 + [True] * 10)
    y2 = np.array([False] * 20)
    st = [np.linspace(0.1, 0.9, 20), np.full(20, 0.2)]
    sr = [np.zeros(20), np.zeros(20)]
    sv = [np.array([0.1] * 10 + [0.95] * 10), np.full(20, 0.1)]

    best_w, best_auc = tune_three_way_weights(st, sr, sv, [y1, y2], step=0.25)
    assert best_auc >= 0.99
    assert abs(sum(best_w) - 1.0) < 1e-6

    fused = fuse_three_way(st[0], sr[0], sv[0], *best_w)
    assert fused.shape == (20,)
    assert fused[15] > fused[2]


def test_qwen3_soft_verifier_with_graphrag_context_and_retry():
    grag = SurveillanceGraphRAG()
    rec = PastEventRecord("Arson001_p0", "Arson001", "Arson", 2.0, 8.0, 0.9, 0, caption_en="Suspect ignites fuel")
    grag.add_past_events([rec])
    pkt = grag.build_context_packet([PastEventMatch(rec, 0.92)], zone="market", hour=23)

    captured_prompts: list[str] = []

    def mock_logits(system: str, user: str, frames):
        captured_prompts.append(user)
        return 3.0, -1.0  # strong Yes

    calls = {"n": 0}

    def mock_json(system: str, user: str, frames):
        calls["n"] += 1
        if calls["n"] == 1:
            return "not valid json"
        return json.dumps({
            "event_type": "Arson",
            "caption": "Subject pours flammable liquid and ignites fire near entrance.",
            "matched_past_events": ["Arson001_p0"],
            "visual_cues_confirmed": ["deliberate_ignition_with_lighter_or_torch"],
            "handling_plan": ["Trigger fire alarm", "Call fire department"],
            "esoac": {"total_score": 90, "alert_tier": "Red Alert"},
        })

    verifier = Qwen3SoftVerifier(logit_runner=mock_logits, json_runner=mock_json, max_attempts=2)
    p_vlm = verifier.score_clip(frames=["frame1", "frame2"], context_packet=pkt)
    assert p_vlm > 0.95
    assert "Arson001_p0" in captured_prompts[0]

    expl = verifier.explain_alert(frames=["frame1", "frame2"], p_vlm=p_vlm, context_packet=pkt)
    assert calls["n"] == 2  # retried once on malformed JSON
    assert expl.event_type == EventType.ARSON
    assert expl.matched_past_events == ("Arson001_p0",)
    assert expl.esoac["alert_tier"] == "Red Alert"


def test_qwen3_soft_verifier_vera_decomposed_max_and_noisy_or():
    responses = iter([(3.0, -1.0), (-3.0, 3.0), (-3.0, 3.0)])
    seen_users: list[str] = []

    def mock_logits(system: str, user: str, frames):
        seen_users.append(user)
        return next(responses)

    verifier = Qwen3SoftVerifier(
        logit_runner=mock_logits,
        prompt_domain="vera_decomposed",
        vera_top_k_questions=3,
        vera_agg="max",
    )
    p_max = verifier.score_clip(frames=["f1", "f2"])
    assert len(seen_users) == 3
    assert p_max > 0.90

    # noisy_or on three moderate 0.5 probabilities -> 1 - 0.5^3 = 0.875
    def mock_half(system: str, user: str, frames):
        return (0.0, 0.0)

    v_or = Qwen3SoftVerifier(
        logit_runner=mock_half,
        prompt_domain="vera_decomposed",
        vera_top_k_questions=3,
        vera_agg="noisy_or",
    )
    assert v_or.score_clip(frames=["f1"]) == pytest.approx(0.875, abs=1e-6)

    # Validation on invalid agg / top_k
    with pytest.raises(ValueError, match="vera_agg|agg"):
        Qwen3SoftVerifier(logit_runner=mock_half, prompt_domain="vera_decomposed", vera_agg="bad")
    with pytest.raises(ValueError, match="top_k"):
        Qwen3SoftVerifier(logit_runner=mock_half, prompt_domain="vera_decomposed", vera_top_k_questions=0)
    with pytest.raises(ValueError, match="agg"):
        v_or.score_clip_decomposed(frames=["f1"], top_k=3, agg="invalid")
    with pytest.raises(ValueError, match="top_k"):
        v_or.score_clip_decomposed(frames=["f1"], top_k=0, agg="max")


def test_vera_prior_subtraction_and_baseline_frame_notice(tmp_path):
    from scripts.calibrate_vera_priors import calibrate_vera_priors
    from vad.verify.qwen3_soft import load_vera_priors

    # Question 1 (property_stealth) has biased logit +2.0 even on normal scenes; calibrated prior=+2.0 -> 0.5
    # Question 2 (intrusion_night) has prior=0.0 and strong +3.0 signal -> >0.95
    # Question 3 (fire_explosion) has -2.0 -> low
    responses = iter([(2.0, 0.0), (0.0, 0.0), (-2.0, 0.0)])
    seen_users: list[str] = []

    def mock_logits(system: str, user: str, frames):
        seen_users.append(user)
        return next(responses)

    priors = {"property_stealth": 2.0, "intrusion_night": 0.0}
    verifier = Qwen3SoftVerifier(
        logit_runner=mock_logits,
        prompt_domain="vera_decomposed",
        vera_top_k_questions=3,
        vera_agg="max",
        vera_priors=priors,
    )
    p = verifier.score_clip(frames=["base", "f1", "f2"], has_baseline_frame=True)
    # After subtracting prior +2.0 from property_stealth, max logit is 0.0 -> prob 0.5 (not 0.88!)
    assert p == pytest.approx(0.5, abs=1e-5)
    assert all("Image 1" in u for u in seen_users)

    # Save & load priors JSON round-trip + leakage gate check on calibrate_vera_priors
    import csv

    val_csv = tmp_path / "val.csv"
    test_csv = tmp_path / "test.csv"
    with open(val_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "n_frames", "fps", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "Normal_Videos001_x264", "path": "/tmp/Normal/a.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"})
    with open(test_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "n_frames", "fps", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "Normal_Videos001_x264", "path": "/tmp/Normal/a.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"})

    out_priors = tmp_path / "vera_priors.json"
    with pytest.raises(RuntimeError, match="leakage|overlap"):
        calibrate_vera_priors(
            val_manifest=val_csv,
            forbidden_manifests=[test_csv],
            out_path=out_priors,
            verifier=Qwen3SoftVerifier(logit_runner=lambda s, u, f: (1.0, 0.0)),
            clip_loader=lambda p, ts: ["f"] * len(ts),
        )

    # Clean forbidden manifest succeeds and writes loadable priors
    clean_test = tmp_path / "clean_test.csv"
    with open(clean_test, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "n_frames", "fps", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "Other_001", "path": "/tmp/o.mp4", "n_frames": "300", "fps": "30", "dataset": "ucf_crime"})

    res = calibrate_vera_priors(
        val_manifest=val_csv,
        forbidden_manifests=[clean_test],
        out_path=out_priors,
        verifier=Qwen3SoftVerifier(logit_runner=lambda s, u, f: (1.5, 0.5)),
        clip_loader=lambda p, ts: ["f"] * len(ts),
        max_videos=5,
    )
    loaded = load_vera_priors(out_priors)
    assert loaded["property_stealth"] == pytest.approx(1.0, abs=1e-4)
    assert res["n_clips"] == 1

    # Non-finite VERA priors in constructor or calibration must raise ValueError
    with pytest.raises(ValueError, match="finite|NaN|prior"):
        Qwen3SoftVerifier(logit_runner=lambda s, u, f: (0.0, 0.0), vera_priors={"property_stealth": float("nan")})
    with pytest.raises(ValueError, match="finite|NaN|logit"):
        calibrate_vera_priors(
            val_manifest=val_csv,
            forbidden_manifests=[clean_test],
            out_path=tmp_path / "bad_priors.json",
            verifier=Qwen3SoftVerifier(logit_runner=lambda s, u, f: (float("nan"), 0.0)),
            clip_loader=lambda p, ts: ["f"] * len(ts),
        )
