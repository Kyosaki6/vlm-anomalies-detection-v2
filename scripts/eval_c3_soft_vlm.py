# -*- coding: utf-8 -*-
"""Evaluate C3 (Continuous Soft Qwen3-VL-8B + 2-Hop GraphRAG + Calibrated 3-Way Fusion) (Phase 4.3).

Usage:
    python scripts/eval_c3_soft_vlm.py \
        --checkpoint checkpoints/temporal_mil_so400m.pt \
        --rag-dir index/rag_so400m \
        --test-manifest manifests/ucf_test.csv \
        --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
        --verdict-cache results/c3_soft_verdicts.jsonl \
        --weights 0.5,0.2,0.3 \
        --out results/eval_C3_soft_vlm.json

Resumable: clip-level soft p_VLM verdicts are cached per clip in --verdict-cache JSONL so
weight tuning and re-evaluation run in seconds without re-running Qwen3-VL.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_temporal_mil import (  # noqa: E402
    DEFAULT_ANNOTATIONS,
    EvalInputError,
    LENGTH_TOLERANCE,
    _git_commit,
    compute_operating_point_metrics,
    load_mil_checkpoint,
    read_eval_manifest,
    score_embeddings_mil,
    write_json_atomic,
)
from vad.datasets.ucf_crime import Annotation, load_annotations, load_gt  # noqa: E402
from vad.datasets.xd_violence import XDAnnotation, is_xd_normal, load_xd_annotations, load_xd_gt  # noqa: E402
from vad.embed.cache import DEFAULT_CACHE_DIR, load_embeddings  # noqa: E402
from vad.eval.metrics import (  # noqa: E402
    fast_frame_level_ap,
    fast_frame_level_auc,
    fast_video_bootstrap_ap_ci,
    fast_video_bootstrap_auc_ci,
)
from vad.eval.per_class import compute_per_class_metrics, format_per_class_table  # noqa: E402
from vad.graph.graphrag import SurveillanceGraphRAG  # noqa: E402
from vad.rag.store import MultimodalRAGStore, fuse_temp_rag, l2_normalize  # noqa: E402
from vad.temporal.ops import candidate_windows, expand_to_frames  # noqa: E402
from vad.verify.qwen3_soft import (  # noqa: E402
    PROMPT_DOMAINS,
    VERA_AGG_MODES,
    Qwen3SoftVerifier,
    SoftClipVerdict,
    fuse_three_way,
    fuse_vlm_residual,
    load_vera_priors,
    plan_peak_centered_clips,
    project_vlm_scores_with_decay,
)
from vad.verify.visual_prompt import (  # noqa: E402
    adaptive_high_fps_timestamps,
    pick_baseline_normal_timestamp,
    preprocess_clip_frames,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "eval_C3_soft_vlm.json"
ClipFrameLoader = Callable[[str, tuple[float, ...]], list[Any]]


def _default_clip_loader(video_path: str, timestamps_s: tuple[float, ...]) -> list[Any]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: list[Any] = []
    for ts in timestamps_s:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(ts * fps))))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")
    return frames


def load_verdict_cache(path: Path) -> dict[str, SoftClipVerdict]:
    if not path.is_file():
        return {}
    out: dict[str, SoftClipVerdict] = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            key = f"{d['video_id']}:{d['start_s']:.3f}:{d['end_s']:.3f}"
            out[key] = SoftClipVerdict(
                video_id=d["video_id"], start_s=float(d["start_s"]), end_s=float(d["end_s"]), p_vlm=float(d["p_vlm"])
            )
    return out


VERDICT_MERGE_MODES = ("max", "mean", "min")


def merge_verdict_caches(paths: Sequence[Path], mode: str = "max") -> dict[str, SoftClipVerdict]:
    """Load and merge multiple clip verdict JSONL caches by clip key using max/mean/min."""
    if mode not in VERDICT_MERGE_MODES:
        raise ValueError(f"verdict_merge must be one of {VERDICT_MERGE_MODES}, got {mode!r}")
    grouped: dict[str, list[SoftClipVerdict]] = {}
    for p in paths:
        for k, v in load_verdict_cache(p).items():
            if not (math.isfinite(v.p_vlm) and 0.0 <= v.p_vlm <= 1.0):
                raise ValueError(f"Invalid p_vlm={v.p_vlm} for key={k} in {p}")
            grouped.setdefault(k, []).append(v)
    merged: dict[str, SoftClipVerdict] = {}
    for k, vals in grouped.items():
        ps = [v.p_vlm for v in vals]
        if mode == "max":
            p_merged = max(ps)
        elif mode == "min":
            p_merged = min(ps)
        else:
            p_merged = float(sum(ps) / len(ps))
        ref = vals[0]
        merged[k] = SoftClipVerdict(
            video_id=ref.video_id, start_s=ref.start_s, end_s=ref.end_s, p_vlm=p_merged
        )
    return merged


def append_verdict_cache(path: Path, verdict: SoftClipVerdict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "video_id": verdict.video_id,
                    "start_s": verdict.start_s,
                    "end_s": verdict.end_s,
                    "p_vlm": verdict.p_vlm,
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def validate_extra_checkpoint_compat(primary_cfg: dict[str, Any], extra_cfg: dict[str, Any]) -> None:
    """Ensure primary and extra Tier-1 checkpoints share the same embedder model_id and sample fps."""
    mid_p = str(primary_cfg.get("model_id", "google/siglip2-so400m-patch14-384"))
    mid_e = str(extra_cfg.get("model_id", "google/siglip2-so400m-patch14-384"))
    if mid_p != mid_e:
        raise EvalInputError(
            f"Incompatible --checkpoint-extra model_id: primary={mid_p!r} vs extra={mid_e!r}"
        )
    fps_p = float(primary_cfg.get("fps", 2.0))
    fps_e = float(extra_cfg.get("fps", 2.0))
    if abs(fps_p - fps_e) > 1e-6:
        raise EvalInputError(
            f"Incompatible --checkpoint-extra fps: primary={fps_p} vs extra={fps_e}"
        )


def evaluate_c3_soft_vlm(
    model,
    rag_store: MultimodalRAGStore,
    graphrag: SurveillanceGraphRAG,
    verifier: Qwen3SoftVerifier,
    test_rows: list[dict[str, Any]],
    video_paths: dict[str, str],
    annotations: dict[str, Annotation | XDAnnotation],
    model_id: str,
    sample_fps: float,
    cache_dir: str | Path,
    verdict_cache_path: Path,
    extra_verdict_caches: Sequence[Path] = (),
    verdict_merge: str = "max",
    weights: tuple[float, float, float] = (0.5, 0.2, 0.3),
    rag_alpha: float = 1.0,
    rag_k: int = 5,
    trigger_threshold: float = 0.5,
    boost_trigger_threshold: float | None = None,
    prior: float = 0.5,
    decay_tau_s: float = 6.0,
    vlm_temp: float = 3.0,
    vlm_weight_down: float | None = None,
    high_conf_floor: float = 0.75,
    adaptive_decay: bool = False,
    contrast_gate_margin: float | None = None,
    fusion_mode: str = "residual",
    op_threshold: float = 0.5,
    debias_beta: float = 0.5,
    n_bootstraps: int = 1000,
    seed: int = 42,
    clip_loader: ClipFrameLoader | None = None,
    device: torch.device | str = "cpu",
    dataset: str = "ucf_crime",
    allowed_sources: list[str] | None = None,
    domain_id: int | None = None,
    model_extra: Any = None,
    extra_weight: float = 0.5,
    debias_beta_extra: float | None = None,
    domain_id_extra: int | None = None,
    max_peaks: int = 1,
    adaptive_clip_zoom: bool = False,
    adaptive_burst_zoom: bool = False,
    motion_roi_zoom: bool = False,
    low_light_clahe: bool = False,
    baseline_normal_frame: bool = False,
    baseline_max_score: float | None = None,
    aux_feature_dirs: Sequence[str | Path] | None = None,
    aux_dims: Sequence[int] | None = None,
    aux_mean: Sequence[float] | np.ndarray | None = None,
    aux_std: Sequence[float] | np.ndarray | None = None,
    person_crop_dir: str | Path | None = None,
    person_crop_dim: int = 0,
) -> dict[str, Any]:
    """Run C3 continuous soft VLM verification + 3-way fusion evaluation."""
    t0 = time.time()
    test_ids = {r["video_id"] for r in test_rows}
    rag_store.assert_no_leakage(test_ids)
    graphrag.assert_no_test_leakage(test_ids)

    if dataset == "xd_violence":
        unannotated = [
            r["video_id"] for r in test_rows
            if r["video_id"] not in annotations and not is_xd_normal(r["video_id"])
        ]
    else:
        unannotated = [r["video_id"] for r in test_rows if r["video_id"] not in annotations]
    if unannotated:
        raise EvalInputError(f"{len(unannotated)} test videos missing from annotations: {unannotated[:10]}")

    if boost_trigger_threshold is not None and not (
        math.isfinite(boost_trigger_threshold) and 0.0 < boost_trigger_threshold < trigger_threshold
    ):
        raise ValueError(
            f"boost_trigger_threshold must be in (0, trigger_threshold={trigger_threshold}), got {boost_trigger_threshold}"
        )
    if baseline_max_score is not None and (
        isinstance(baseline_max_score, bool)
        or not (math.isfinite(float(baseline_max_score)) and 0.0 < float(baseline_max_score) <= 1.0)
    ):
        raise ValueError(f"baseline_max_score must be finite and in (0, 1], got {baseline_max_score!r}")
    if model_extra is not None and (
        isinstance(extra_weight, bool)
        or not (math.isfinite(float(extra_weight)) and 0.0 < float(extra_weight) < 1.0)
    ):
        raise ValueError(f"extra_weight must be finite and in (0, 1), got {extra_weight!r}")

    all_cache_paths = [verdict_cache_path, *extra_verdict_caches]
    cache_meta_path = verdict_cache_path.with_name(verdict_cache_path.name + ".meta.json")
    cache_config_fp = {
        "prompt_domain": str(getattr(verifier, "prompt_domain", "unknown")),
        "vera_top_k_questions": int(getattr(verifier, "vera_top_k_questions", 3)),
        "vera_agg": str(getattr(verifier, "vera_agg", "max")),
        "vera_priors": dict(sorted((getattr(verifier, "vera_priors", None) or {}).items())),
        "motion_roi_zoom": bool(motion_roi_zoom),
        "low_light_clahe": bool(low_light_clahe),
        "baseline_normal_frame": bool(baseline_normal_frame),
        "baseline_max_score": (float(baseline_max_score) if baseline_max_score is not None else None),
        "adaptive_clip_zoom": bool(adaptive_clip_zoom),
        "adaptive_burst_zoom": bool(adaptive_burst_zoom),
        "max_peaks": int(max_peaks),
    }
    if not extra_verdict_caches and cache_meta_path.is_file():
        saved_fp = json.loads(cache_meta_path.read_text(encoding="utf-8-sig"))
        diffs = [k for k, v in cache_config_fp.items() if saved_fp.get(k) != v]
        if diffs:
            raise RuntimeError(
                f"Verdict cache config mismatch for {verdict_cache_path} (sidecar {cache_meta_path.name}): "
                f"differing keys={diffs}. Use a fresh --verdict-cache path for new VLM/visual-prompting configs."
            )
    cached = (
        merge_verdict_caches(all_cache_paths, mode=verdict_merge)
        if extra_verdict_caches
        else load_verdict_cache(verdict_cache_path)
    )
    if not extra_verdict_caches and not cache_meta_path.is_file() and not cached:
        write_json_atomic(cache_meta_path, cache_config_fp)
    loader = clip_loader or _default_clip_loader

    w1, w2, w3 = weights
    snippet_scores_pv: list[np.ndarray] = []
    frame_scores_pv: list[np.ndarray] = []
    labels_pv: list[np.ndarray] = []
    total_clips_scored = 0
    newly_scored = 0

    for r in test_rows:
        vid = r["video_id"]
        embs = load_embeddings(model_id, vid, sample_fps, cache_dir).astype(np.float32)
        want = math.ceil(r["n_frames"] * sample_fps / r["fps"])
        if abs(len(embs) - want) > LENGTH_TOLERANCE:
            raise EvalInputError(f"Cache length mismatch for {vid}: {len(embs)} vs ~{want}")
        aux_arr = None
        if aux_feature_dirs and aux_dims:
            from vad.models.temporal_mil import load_aligned_aux_features
            aux_arr = load_aligned_aux_features(
                vid, len(embs), aux_feature_dirs, aux_dims, aux_mean=aux_mean, aux_std=aux_std
            )
        pc_arr = None
        if person_crop_dir is not None and int(person_crop_dim) > 0:
            from vad.models.temporal_mil import load_aligned_person_features
            pc_arr = load_aligned_person_features(vid, len(embs), person_crop_dir, int(person_crop_dim))
        s_temp, aligned = score_embeddings_mil(
            model,
            embs,
            device=device,
            debias_beta=debias_beta,
            return_aligned=True,
            domain_id=domain_id,
            aux_feats=aux_arr,
            person_feats=pc_arr,
        )
        if model_extra is not None:
            extra_aux = aux_arr if int(getattr(model_extra, "aux_dim", 0) or 0) > 0 else None
            extra_pc = pc_arr if int(getattr(model_extra, "person_crop_dim", 0) or 0) > 0 else None
            s_temp_extra = score_embeddings_mil(
                model_extra,
                embs,
                device=device,
                debias_beta=(debias_beta if debias_beta_extra is None else debias_beta_extra),
                return_aligned=False,
                domain_id=domain_id_extra,
                aux_feats=extra_aux,
                person_feats=extra_pc,
            )
            ew = float(extra_weight)
            s_temp = ((1.0 - ew) * s_temp + ew * s_temp_extra).astype(np.float32)
        s_rag = rag_store.score_contrastive(aligned, k=rag_k, alpha=rag_alpha, allowed_sources=allowed_sources)
        s_c2 = fuse_temp_rag(s_temp, s_rag, w1=w1, w2=w2) if (w1 + w2) > 0 else s_temp

        wins = candidate_windows(s_c2, sample_fps=sample_fps, threshold=trigger_threshold, video_id=vid)
        dur_s = r["n_frames"] / r["fps"]

        def _score_windows(win_list) -> list[SoftClipVerdict]:
            nonlocal total_clips_scored, newly_scored
            out_v: list[SoftClipVerdict] = []
            for w in win_list:
                plans = plan_peak_centered_clips(
                    w, s_c2, sample_fps=sample_fps, video_duration_s=dur_s, max_peaks=max_peaks,
                    adaptive_zoom=adaptive_clip_zoom,
                )
                for plan in plans:
                    total_clips_scored += 1
                    key = f"{vid}:{plan.start_s:.3f}:{plan.end_s:.3f}"
                    if key in cached:
                        out_v.append(cached[key])
                        continue
                    vpath = video_paths.get(vid)
                    if not vpath:
                        raise EvalInputError(f"Missing video path for {vid} needed to decode VLM frames")
                    if adaptive_burst_zoom:
                        n_ts = max(1, len(plan.timestamps_s))
                        ts_s = adaptive_high_fps_timestamps(
                            plan.start_s,
                            plan.end_s,
                            peak_s=plan.peak_s,
                            duration_s=dur_s,
                            n_frames=n_ts,
                            burst_frames=min(6, n_ts),
                        )
                    else:
                        ts_s = plan.timestamps_s
                    frames = loader(vpath, ts_s)
                    has_base = False
                    from PIL import Image

                    if (motion_roi_zoom or low_light_clahe or baseline_normal_frame) and frames and isinstance(frames[0], Image.Image):
                        base_img = None
                        if baseline_normal_frame:
                            base_ts = pick_baseline_normal_timestamp(
                                s_c2,
                                sample_fps,
                                plan.start_s,
                                plan.end_s,
                                video_duration_s=dur_s,
                                max_baseline_score=baseline_max_score,
                            )
                            if base_ts is not None:
                                try:
                                    base_loaded = loader(vpath, (base_ts,))
                                except (RuntimeError, FileNotFoundError):
                                    base_loaded = []
                                if base_loaded and isinstance(base_loaded[0], Image.Image):
                                    base_img = base_loaded[0]
                                    has_base = True
                        frames = preprocess_clip_frames(
                            frames,
                            low_light_clahe=low_light_clahe,
                            motion_roi_zoom=motion_roi_zoom,
                            baseline_frame=base_img,
                        )
                    peak_idx = min(len(aligned) - 1, max(0, int(round(plan.peak_s * sample_fps))))
                    matches = rag_store.retrieve_precedents(aligned[peak_idx], top_k=5, allowed_sources=allowed_sources)
                    pkt = graphrag.build_context_packet(matches)
                    p_vlm = verifier.score_clip(frames, context_packet=pkt, has_baseline_frame=has_base)
                    v = SoftClipVerdict(video_id=vid, start_s=plan.start_s, end_s=plan.end_s, p_vlm=p_vlm)
                    cached[key] = v
                    append_verdict_cache(verdict_cache_path, v)
                    out_v.append(v)
                    newly_scored += 1
            return out_v

        verdicts = _score_windows(wins)
        boost_verdicts: list[SoftClipVerdict] = []
        if boost_trigger_threshold is not None:
            wins_low = [
                w
                for w in candidate_windows(s_c2, sample_fps=sample_fps, threshold=boost_trigger_threshold, video_id=vid)
                if w.score < trigger_threshold
            ]
            boost_verdicts = _score_windows(wins_low)

        if fusion_mode == "residual":
            s_final = fuse_vlm_residual(
                s_c2, sample_fps=sample_fps, verdicts=verdicts,
                vlm_weight=w3, vlm_temp=vlm_temp, decay_tau_s=decay_tau_s,
                vlm_weight_down=vlm_weight_down, high_conf_floor=high_conf_floor,
                adaptive_decay=adaptive_decay, contrast_gate_margin=contrast_gate_margin,
            )
            if boost_verdicts:
                s_final = fuse_vlm_residual(
                    s_final, sample_fps=sample_fps, verdicts=boost_verdicts,
                    vlm_weight=w3, vlm_temp=vlm_temp, decay_tau_s=decay_tau_s,
                    vlm_weight_down=0.0, adaptive_decay=adaptive_decay,
                )
        else:
            s_vlm = project_vlm_scores_with_decay(
                len(s_temp), sample_fps=sample_fps, verdicts=verdicts + boost_verdicts, prior=prior, decay_tau_s=decay_tau_s
            )
            s_final = fuse_three_way(s_temp, s_rag, s_vlm, w1=w1, w2=w2, w3=w3)
        snippet_scores_pv.append(s_final)
        frame_scores_pv.append(expand_to_frames(s_final, sample_fps, r["fps"], r["n_frames"]))
        gt_fn = load_xd_gt if dataset == "xd_violence" else load_gt
        labels_pv.append(gt_fn(annotations, vid, r["n_frames"]))

    micro = fast_frame_level_auc(frame_scores_pv, labels_pv)
    lo, hi = fast_video_bootstrap_auc_ci(frame_scores_pv, labels_pv, n_bootstraps=n_bootstraps, seed=seed)
    ap_micro = fast_frame_level_ap(frame_scores_pv, labels_pv)
    ap_lo, ap_hi = fast_video_bootstrap_ap_ci(frame_scores_pv, labels_pv, n_bootstraps=n_bootstraps, seed=seed)
    op = compute_operating_point_metrics(
        test_rows, snippet_scores_pv, annotations, sample_fps=sample_fps, threshold=op_threshold
    )

    def _clean(v: float) -> float | None:
        return None if v is None or math.isnan(v) else float(v)

    per_video = [
        {
            "video_id": r["video_id"],
            "n_frames": int(len(s)),
            "n_anomalous_frames": int(y.sum()),
            "auc": _clean(fast_frame_level_auc([s], [y])),
        }
        for r, s, y in zip(test_rows, frame_scores_pv, labels_pv)
    ]
    macro_vals = [v["auc"] for v in per_video if v["auc"] is not None]
    per_class = compute_per_class_metrics(
        [r["video_id"] for r in test_rows], frame_scores_pv, labels_pv, dataset=dataset
    )

    return {
        "protocol": "micro-pooled frame-level AUC & AP, CI bootstrap over videos",
        "dataset": dataset,
        "auc_micro": _clean(micro),
        "frame_level_auc": _clean(micro),
        "ci_lo": _clean(lo),
        "ci_hi": _clean(hi),
        "ap_micro": _clean(ap_micro),
        "frame_level_ap": _clean(ap_micro),
        "ap_ci_lo": _clean(ap_lo),
        "ap_ci_hi": _clean(ap_hi),
        "ap_ci_95": [_clean(ap_lo), _clean(ap_hi)],
        "auc_macro_mean_per_video": _clean(float(np.mean(macro_vals))) if macro_vals else None,
        "n_videos": len(test_rows),
        "n_frames": int(sum(len(s) for s in frame_scores_pv)),
        "clips_evaluated": total_clips_scored,
        "clips_newly_scored": newly_scored,
        "weights": {
            "w1_temp": w1,
            "w2_rag": w2,
            "w3_vlm": w3,
            "vlm_weight_down": vlm_weight_down,
            "high_conf_floor": high_conf_floor,
            "adaptive_decay": bool(adaptive_decay),
            "contrast_gate_margin": contrast_gate_margin,
            "boost_trigger_threshold": boost_trigger_threshold,
            "ensemble_weight": (float(extra_weight) if model_extra is not None else None),
            "verdict_merge": verdict_merge if extra_verdict_caches else None,
            "n_verdict_caches": len(all_cache_paths),
        },
        "operating_point": op,
        "elapsed_s": round(time.time() - t0, 2),
        "per_class": per_class,
        "per_video": per_video,
    }


def main(argv: list[str] | None = None) -> int:
    import csv

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/temporal_mil_so400m.pt")
    p.add_argument(
        "--checkpoint-extra",
        default=None,
        help="Optional second Tier-1 TemporalMIL checkpoint to blend with --checkpoint before proposal generation",
    )
    p.add_argument(
        "--ensemble-weight",
        type=float,
        default=0.5,
        help="Weight for --checkpoint-extra in (0, 1); primary --checkpoint gets (1 - ensemble_weight)",
    )
    p.add_argument("--rag-dir", default="index/rag_so400m")
    p.add_argument("--test-manifest", default="manifests/ucf_test.csv")
    p.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    p.add_argument("--dataset", default="ucf_crime", choices=["ucf_crime", "xd_violence"])
    p.add_argument("--allowed-sources", default=None, help="Comma-separated RAG source filter")
    p.add_argument("--prompt-domain", default="cctv", choices=list(PROMPT_DOMAINS))
    p.add_argument("--vera-top-k-questions", type=int, default=3, help="Number of VERA guiding questions when --prompt-domain vera_decomposed")
    p.add_argument("--vera-agg", default="max", choices=list(VERA_AGG_MODES), help="VERA guiding-question aggregation operator (max or noisy_or)")
    p.add_argument("--vera-priors", default=None, help="Optional JSON of val_tune-calibrated VERA normal logit priors")
    p.add_argument("--max-peaks", type=int, default=1, help="Max peak-centered clips per short candidate window")
    p.add_argument("--adaptive-clip-zoom", action="store_true", help="Use tighter 4-6s higher-fps clips on short <=6s candidate windows")
    p.add_argument("--adaptive-burst-zoom", action="store_true", help="Concentrate high-FPS burst frames around candidate peak inside each VLM clip")
    p.add_argument("--motion-roi-zoom", action="store_true", help="Composite full frame + 2x zoomed active-motion ROI for Qwen3-VL")
    p.add_argument("--low-light-clahe", action="store_true", help="Apply LAB CLAHE enhancement to dark CCTV frames (luma < 45)")
    p.add_argument("--baseline-normal-frame", action="store_true", help="Prepend same-camera lowest-score baseline frame as Image 1")
    p.add_argument(
        "--baseline-max-score",
        type=float,
        default=None,
        help="Skip prepending baseline normal frame unless min outside Tier-1 score < this guard (e.g. 0.25)",
    )
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument(
        "--aux-feature-dirs",
        default=None,
        help="Optional comma-separated auxiliary feature dirs for v8 multi-stream checkpoints",
    )
    p.add_argument(
        "--person-crop-dir",
        default=None,
        help="Optional person-crop embedding dir for v8 multi-stream checkpoints",
    )
    p.add_argument("--verdict-cache", default="results/c3_soft_verdicts.jsonl")
    p.add_argument(
        "--verdict-cache-extra",
        action="append",
        default=None,
        help="Additional verdict JSONL cache(s) to merge with --verdict-cache (e.g. cctv + cctv_subtle)",
    )
    p.add_argument(
        "--verdict-merge",
        default="max",
        choices=list(VERDICT_MERGE_MODES),
        help="Merge operator across multiple verdict caches (max, mean, min)",
    )
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--weights", default="0.5,0.2,0.3", help="Comma-separated w1,w2,w3 tuned on val_tune")
    p.add_argument("--rag-alpha", type=float, default=1.0)
    p.add_argument("--trigger-threshold", type=float, default=0.5)
    p.add_argument("--boost-trigger-threshold", type=float, default=None, help="Lower threshold for boost-only uncertainty-band VLM routing")
    p.add_argument("--op-threshold", type=float, default=0.5)
    p.add_argument("--prior", type=float, default=0.5)
    p.add_argument("--decay-tau-s", type=float, default=6.0)
    p.add_argument("--vlm-temp", type=float, default=3.0, help="Logit temperature for soft VLM calibration")
    p.add_argument("--vlm-weight-down", type=float, default=None, help="Asymmetric VLM suppression weight when p_cal < s_base")
    p.add_argument("--high-conf-floor", type=float, default=0.75, help="Tier-1 score floor above which VLM suppression is attenuated")
    p.add_argument("--adaptive-decay", action="store_true", help="Scale per-verdict decay tau to clip duration")
    p.add_argument("--contrast-gate-margin", type=float, default=None, help="Attenuate VLM suppression on localized peaks (s_base - median >= margin)")
    p.add_argument("--fusion-mode", default="residual", choices=["residual", "three_way"])
    p.add_argument("--n-bootstraps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    w_parts = [float(x.strip()) for x in args.weights.split(",")]
    if len(w_parts) != 3:
        p.error("--weights must be 3 comma-separated floats (w1,w2,w3)")
    weights = (w_parts[0], w_parts[1], w_parts[2])

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt_cfg = load_mil_checkpoint(args.checkpoint, device=dev)
    mid = str(ckpt_cfg.get("model_id", "google/siglip2-so400m-patch14-384"))
    fps = float(ckpt_cfg.get("fps", 2.0))
    beta_by_ds = ckpt_cfg.get("debias_beta_by_dataset", {})
    beta = float(beta_by_ds.get(args.dataset, ckpt_cfg.get("debias_beta", 0.5)))
    dom_map = ckpt_cfg.get("domain_to_idx", {})
    domain_id = int(dom_map.get(args.dataset, 0)) if dom_map else None
    model_extra = None
    beta_extra = None
    domain_id_extra = None
    if args.checkpoint_extra:
        model_extra, extra_cfg = load_mil_checkpoint(args.checkpoint_extra, device=dev)
        validate_extra_checkpoint_compat(ckpt_cfg, extra_cfg)
        beta_by_ds_extra = extra_cfg.get("debias_beta_by_dataset", {})
        beta_extra = float(beta_by_ds_extra.get(args.dataset, extra_cfg.get("debias_beta", 0.5)))
        dom_map_extra = extra_cfg.get("domain_to_idx", {})
        domain_id_extra = int(dom_map_extra.get(args.dataset, 0)) if dom_map_extra else None
    allowed = [s.strip() for s in args.allowed_sources.split(",") if s.strip()] if args.allowed_sources else None

    rag_store = MultimodalRAGStore.load(args.rag_dir)
    graphrag = SurveillanceGraphRAG()
    graphrag.add_past_events(rag_store.records)
    vera_priors = load_vera_priors(args.vera_priors) if args.vera_priors else None
    verifier = Qwen3SoftVerifier(
        device="cuda:0" if dev.type == "cuda" else str(dev),
        prompt_domain=args.prompt_domain,
        vera_top_k_questions=args.vera_top_k_questions,
        vera_agg=args.vera_agg,
        vera_priors=vera_priors,
    )

    test_rows = read_eval_manifest(args.test_manifest)
    video_paths: dict[str, str] = {}
    with open(args.test_manifest, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            video_paths[row["video_id"]] = row["path"]

    aux_dirs_list = [x.strip() for x in args.aux_feature_dirs.split(",") if x.strip()] if args.aux_feature_dirs else None
    ckpt_aux_dims = ckpt_cfg.get("aux_dims")
    if aux_dirs_list and not ckpt_aux_dims:
        from vad.models.temporal_mil import infer_feature_dir_dim
        ckpt_aux_dims = [infer_feature_dir_dim(d, allow_kin_suffix=True) for d in aux_dirs_list]
    ckpt_pc_dim = int(ckpt_cfg.get("person_crop_dim", 0))
    if args.person_crop_dir and ckpt_pc_dim <= 0:
        from vad.models.temporal_mil import infer_feature_dir_dim
        ckpt_pc_dim = infer_feature_dir_dim(args.person_crop_dir, allow_kin_suffix=False)

    annotations = load_xd_annotations(args.annotations) if args.dataset == "xd_violence" else load_annotations(args.annotations)
    res = evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag_store,
        graphrag=graphrag,
        verifier=verifier,
        test_rows=test_rows,
        video_paths=video_paths,
        annotations=annotations,
        model_id=mid,
        sample_fps=fps,
        cache_dir=args.cache_dir,
        verdict_cache_path=Path(args.verdict_cache),
        extra_verdict_caches=[Path(x) for x in (args.verdict_cache_extra or ())],
        verdict_merge=args.verdict_merge,
        weights=weights,
        rag_alpha=args.rag_alpha,
        trigger_threshold=args.trigger_threshold,
        boost_trigger_threshold=args.boost_trigger_threshold,
        prior=args.prior,
        decay_tau_s=args.decay_tau_s,
        vlm_temp=args.vlm_temp,
        vlm_weight_down=args.vlm_weight_down,
        high_conf_floor=args.high_conf_floor,
        adaptive_decay=args.adaptive_decay,
        contrast_gate_margin=args.contrast_gate_margin,
        fusion_mode=args.fusion_mode,
        op_threshold=args.op_threshold,
        debias_beta=beta,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
        device=dev,
        dataset=args.dataset,
        allowed_sources=allowed,
        domain_id=domain_id,
        model_extra=model_extra,
        extra_weight=args.ensemble_weight,
        debias_beta_extra=beta_extra,
        domain_id_extra=domain_id_extra,
        max_peaks=args.max_peaks,
        adaptive_clip_zoom=args.adaptive_clip_zoom,
        adaptive_burst_zoom=args.adaptive_burst_zoom,
        motion_roi_zoom=args.motion_roi_zoom,
        low_light_clahe=args.low_light_clahe,
        baseline_normal_frame=args.baseline_normal_frame,
        baseline_max_score=args.baseline_max_score,
        aux_feature_dirs=aux_dirs_list,
        aux_dims=ckpt_aux_dims,
        aux_mean=ckpt_cfg.get("aux_mean"),
        aux_std=ckpt_cfg.get("aux_std"),
        person_crop_dir=args.person_crop_dir,
        person_crop_dim=ckpt_pc_dim,
    )
    res["commit"] = _git_commit()
    res["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out_path = write_json_atomic(Path(args.out), res)
    fmt = lambda v: "nan" if v is None else f"{100.0 * v:.2f}"  # noqa: E731
    print(
        f"C3 (Soft VLM+GraphRAG): AUC micro {fmt(res['auc_micro'])} "
        f"CI95 [{fmt(res['ci_lo'])}, {fmt(res['ci_hi'])}] "
        f"clips={res['clips_evaluated']} -> {out_path}"
    )
    print(format_per_class_table(res["per_class"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
