# -*- coding: utf-8 -*-
"""Evaluate TemporalMILModel (C1) on UCF-Crime test (290 videos) with exact frame-level micro-AUC.

Usage:
    python scripts/eval_temporal_mil.py \
        --checkpoint checkpoints/temporal_mil_so400m.pt \
        --manifest manifests/ucf_test.csv \
        --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
        --out results/eval_C1_temporal_mil.json

Follows the exact LAVAD micro-pooled frame-level AUC + video-level bootstrap CI protocol,
and UCF-Crime inclusive [start, end] -> half-open [start/fps, (end+1)/fps) incident overlap convention.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.datasets.ucf_crime import Annotation, load_annotations, load_gt  # noqa: E402
from vad.datasets.xd_violence import XDAnnotation, is_xd_normal, load_xd_annotations, load_xd_gt  # noqa: E402
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.eval.metrics import (  # noqa: E402
    false_alarms_per_hour,
    fast_frame_level_ap,
    fast_frame_level_auc,
    fast_video_bootstrap_ap_ci,
    fast_video_bootstrap_auc_ci,
)
from vad.eval.per_class import compute_per_class_metrics, format_per_class_table  # noqa: E402
from vad.models.temporal_mil import (  # noqa: E402
    TemporalMILModel,
    align_aux_sequence,
    infer_feature_dir_dim,
    load_aligned_aux_features,
    load_aligned_person_features,
)
from vad.temporal.ops import (  # noqa: E402
    candidate_windows,
    ema,
    expand_to_frames,
    median_smooth,
    window_topk_pool,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = ROOT / "datasets" / "ucf_crime" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
DEFAULT_OUT = ROOT / "results" / "eval_C1_temporal_mil.json"
LENGTH_TOLERANCE = 2


class EvalInputError(ValueError):
    """Invalid or missing evaluation inputs (never silently skipped)."""


def scene_debias(embs: np.ndarray, beta: float) -> np.ndarray:
    """Subtract beta * per-video median embedding and L2-normalize."""
    x = np.asarray(embs, dtype=np.float32)
    if beta <= 0.0 or x.size == 0:
        return x.copy()
    med = np.median(x, axis=0, keepdims=True)
    out = x - beta * med
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-8)


def normal_anchored_debias(
    embs: np.ndarray,
    normal_anchor: np.ndarray | None,
    beta: float = 0.5,
    video_normal_frac: float = 0.3,
    min_normal_sim: float = 0.5,
) -> np.ndarray:
    """Non-inverting scene debiasing anchored to normal prototypes.

    Selects the top `video_normal_frac` most normal-looking frames (by cosine similarity to
    `normal_anchor`) to estimate the camera background. If the entire video is anomalous
    (best frame similarity < `min_normal_sim`), falls back to the nearest `normal_anchor`
    prototype so anomalous frames are never subtracted away or inverted.
    """
    x = np.asarray(embs, dtype=np.float32)
    if beta <= 0.0 or x.size == 0:
        return x.copy()
    if normal_anchor is None or np.asarray(normal_anchor).size == 0:
        return scene_debias(x, beta)
    u = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)
    anc = np.asarray(normal_anchor, dtype=np.float32)
    if anc.ndim == 1:
        anc = anc[None, :]
    anc_u = anc / np.maximum(np.linalg.norm(anc, axis=-1, keepdims=True), 1e-8)
    sim_mat = u @ anc_u.T  # (T, M)
    best_sim = sim_mat.max(axis=1)  # (T,)

    k = max(1, int(round(u.shape[0] * float(video_normal_frac))))
    top_idx = np.argsort(-best_sim)[:k]
    norm_idx = top_idx[best_sim[top_idx] >= float(min_normal_sim)]
    if norm_idx.size == 0:
        # Majority/100%-anomalous video: subtract nearest normal prototype instead of video content
        best_proto_idx = int(np.argmax(sim_mat.mean(axis=0)))
        bg = anc_u[best_proto_idx : best_proto_idx + 1]
    else:
        bg = np.median(u[norm_idx], axis=0, keepdims=True)

    out = u - float(beta) * bg
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return (out / np.maximum(norms, 1e-8)).astype(np.float32)


def load_mil_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[TemporalMILModel, dict[str, Any]]:
    """Load TemporalMILModel and its saved config dict from a .pt checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    model = TemporalMILModel(
        in_dim=int(cfg.get("in_dim", 1152)),
        hidden_dim=int(cfg.get("hidden_dim", 512)),
        num_layers=int(cfg.get("num_layers", 2)),
        num_heads=int(cfg.get("num_heads", 4)),
        dropout=float(cfg.get("dropout", 0.5)),
        use_motion_delta=bool(cfg.get("use_motion_delta", False)),
        use_bg_delta=bool(cfg.get("use_bg_delta", False)),
        use_accel_delta=bool(cfg.get("use_accel_delta", False)),
        num_normal_memory=int(cfg.get("num_normal_memory", 0)),
        num_domains=int(cfg.get("num_domains", 0)),
        num_experts=int(cfg.get("num_experts", 1)),
        aux_dim=int(cfg.get("aux_dim", 0)),
        person_crop_dim=int(cfg.get("person_crop_dim", 0)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


@torch.no_grad()
def score_embeddings_mil(
    model: TemporalMILModel,
    embs: np.ndarray,
    device: torch.device | str = "cpu",
    debias_beta: float = 0.5,
    window_len: int = 256,
    stride: int = 128,
    return_aligned: bool = False,
    domain_id: int | None = None,
    normal_anchor: np.ndarray | None = None,
    aux_feats: np.ndarray | None = None,
    person_feats: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run TemporalMILModel over a (T, D) embedding array -> (T,) probabilities in [0, 1].

    When window_len > 0 and T > window_len, runs overlapping sliding windows and averages
    overlapping logits (and aligned embeddings if return_aligned=True).
    """
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise EvalInputError(f"Embeddings must be non-empty 2-D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise EvalInputError("Embeddings contain NaN or Inf")

    if debias_beta > 0.0:
        if normal_anchor is not None:
            arr = normal_anchored_debias(arr, normal_anchor=normal_anchor, beta=debias_beta)
        else:
            arr = scene_debias(arr, debias_beta)

    t_len, dim = arr.shape
    aux_arr = align_aux_sequence(aux_feats, t_len) if aux_feats is not None else None
    pc_arr = align_aux_sequence(person_feats, t_len) if person_feats is not None else None
    dev = torch.device(device)
    dom_tensor: torch.Tensor | None = None
    if getattr(model, "num_domains", 0) > 0:
        resolved = 0 if domain_id is None or domain_id < 0 or domain_id >= model.num_domains else int(domain_id)
        dom_tensor = torch.tensor([resolved], dtype=torch.long, device=dev)

    if window_len <= 0 or t_len <= window_len:
        x = torch.from_numpy(arr).unsqueeze(0).to(dev)
        fwd_kwargs: dict[str, Any] = {"domain_ids": dom_tensor}
        if aux_arr is not None:
            fwd_kwargs["aux_feats"] = torch.from_numpy(aux_arr).unsqueeze(0).to(dev)
        if pc_arr is not None:
            fwd_kwargs["person_feats"] = torch.from_numpy(pc_arr).unsqueeze(0).to(dev)
        logits, aligned = model(x, **fwd_kwargs)
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy().astype(np.float64)
        if return_aligned:
            return probs, aligned.squeeze(0).cpu().numpy().astype(np.float32)
        return probs

    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    logit_sum = np.zeros(t_len, dtype=np.float64)
    counts = np.zeros(t_len, dtype=np.float64)
    aligned_sum = np.zeros((t_len, dim), dtype=np.float64) if return_aligned else None

    starts = list(range(0, max(1, t_len - window_len + 1), stride))
    if starts[-1] + window_len < t_len:
        starts.append(t_len - window_len)

    for s in starts:
        e = min(s + window_len, t_len)
        chunk = torch.from_numpy(arr[s:e]).unsqueeze(0).to(dev)
        fwd_kwargs = {"domain_ids": dom_tensor}
        if aux_arr is not None:
            fwd_kwargs["aux_feats"] = torch.from_numpy(aux_arr[s:e]).unsqueeze(0).to(dev)
        if pc_arr is not None:
            fwd_kwargs["person_feats"] = torch.from_numpy(pc_arr[s:e]).unsqueeze(0).to(dev)
        logits, aligned = model(chunk, **fwd_kwargs)
        logit_sum[s:e] += logits.squeeze(0).cpu().numpy().astype(np.float64)
        counts[s:e] += 1.0
        if aligned_sum is not None:
            aligned_sum[s:e] += aligned.squeeze(0).cpu().numpy().astype(np.float64)

    mean_logits = logit_sum / np.maximum(counts, 1.0)
    probs = 1.0 / (1.0 + np.exp(-np.clip(mean_logits, -60.0, 60.0)))
    if aligned_sum is not None:
        mean_aligned = (aligned_sum / np.maximum(counts[:, None], 1.0)).astype(np.float32)
        norms = np.linalg.norm(mean_aligned, axis=-1, keepdims=True)
        mean_aligned = mean_aligned / np.maximum(norms, 1e-8)
        return probs, mean_aligned
    return probs


def smooth_scores(
    scores: np.ndarray,
    ema_alpha: float = 1.0,
    median_kernel: int = 1,
    topk_window: int = 1,
    topk_k: int = 1,
) -> np.ndarray:
    """Optional temporal post-processing on snippet-level scores."""
    s = np.asarray(scores, dtype=np.float64).copy()
    if topk_window > 1:
        s = window_topk_pool(s, window=topk_window, k=topk_k)
    if median_kernel > 1:
        s = median_smooth(s, kernel=median_kernel)
    if ema_alpha < 1.0:
        s = ema(s, alpha=ema_alpha)
    return s


def read_eval_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if not r.get("n_frames") or not r.get("fps"):
                raise EvalInputError(f"Manifest missing n_frames/fps for {r.get('video_id')!r}")
            rows.append({
                "video_id": r["video_id"],
                "n_frames": int(r["n_frames"]),
                "fps": float(r["fps"]),
            })
    ids = [r["video_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise EvalInputError("Manifest contains duplicate video_id entries")
    return rows


def _intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return a_start < b_end and b_start < a_end


def compute_operating_point_metrics(
    rows: list[dict[str, Any]],
    snippet_scores_pv: list[np.ndarray],
    annotations: dict[str, Annotation],
    sample_fps: float,
    threshold: float,
    min_len_s: float = 1.0,
    merge_gap_s: float = 5.0,
) -> dict[str, Any]:
    """Compute FA/hour, incident recall, and window precision at operating threshold.

    UCF-Crime GT segments are inclusive [start, end] frames -> half-open [start/fps, (end+1)/fps).
    """
    n_false_alarms = 0
    normal_seconds = 0.0
    total_windows = 0
    tp_windows = 0
    total_incidents = 0
    recalled_incidents = 0
    videos_with_windows = 0

    for r, s in zip(rows, snippet_scores_pv):
        vid = r["video_id"]
        fps = r["fps"]
        duration_s = r["n_frames"] / fps
        wins = candidate_windows(
            s, sample_fps=sample_fps, threshold=threshold, video_id=vid,
            min_len_s=min_len_s, merge_gap_s=merge_gap_s,
        )
        if wins:
            videos_with_windows += 1
        total_windows += len(wins)

        ann = annotations.get(vid)
        gt_intervals = [
            (start / fps, (end + 1) / fps)
            for start, end in (ann.segments if ann else ())
        ]

        if not gt_intervals:
            normal_seconds += duration_s
            n_false_alarms += len(wins)
        else:
            total_incidents += len(gt_intervals)
            for gs, ge in gt_intervals:
                if any(_intervals_overlap(w.start_s, w.end_s, gs, ge) for w in wins):
                    recalled_incidents += 1
            for w in wins:
                if any(_intervals_overlap(w.start_s, w.end_s, gs, ge) for gs, ge in gt_intervals):
                    tp_windows += 1

    fa_hr = false_alarms_per_hour(n_false_alarms, normal_seconds) if normal_seconds > 0 else None
    inc_recall = (recalled_incidents / total_incidents) if total_incidents > 0 else None
    win_prec = (tp_windows / total_windows) if total_windows > 0 else None
    return {
        "threshold": float(threshold),
        "total_windows": int(total_windows),
        "videos_with_windows": int(videos_with_windows),
        "n_false_alarms": int(n_false_alarms),
        "normal_seconds": round(float(normal_seconds), 2),
        "fa_per_hour": round(float(fa_hr), 4) if fa_hr is not None else None,
        "total_incidents": int(total_incidents),
        "recalled_incidents": int(recalled_incidents),
        "incident_recall": round(float(inc_recall), 4) if inc_recall is not None else None,
        "tp_windows": int(tp_windows),
        "window_precision": round(float(win_prec), 4) if win_prec is not None else None,
    }


def evaluate_temporal_mil(
    model: TemporalMILModel,
    rows: list[dict[str, Any]],
    annotations: dict[str, Annotation | XDAnnotation],
    model_id: str,
    sample_fps: float,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    device: torch.device | str = "cpu",
    debias_beta: float = 0.5,
    window_len: int = 256,
    stride: int = 128,
    ema_alpha: float = 1.0,
    median_kernel: int = 1,
    topk_window: int = 1,
    topk_k: int = 1,
    threshold: float = 0.5,
    min_len_s: float = 1.0,
    merge_gap_s: float = 5.0,
    n_bootstraps: int = 1000,
    seed: int = 42,
    dataset: str = "ucf_crime",
    domain_id: int | None = None,
    normal_anchor: np.ndarray | None = None,
    aux_feature_dirs: Sequence[str | Path] | None = None,
    aux_dims: Sequence[int] | None = None,
    aux_mean: Sequence[float] | np.ndarray | None = None,
    aux_std: Sequence[float] | np.ndarray | None = None,
    person_crop_dir: str | Path | None = None,
    person_crop_dim: int = 0,
) -> dict[str, Any]:
    """Run full frame-level micro-AUC + micro-AP + bootstrap CI + operating-point evaluation."""
    t0 = time.time()
    missing = [r["video_id"] for r in rows if not has_cached(model_id, r["video_id"], sample_fps, cache_dir)]
    if missing:
        raise EvalInputError(
            f"Missing cached embeddings ({model_id}, fps={sample_fps:g}) for {len(missing)} videos: {missing[:10]}"
        )
    if dataset == "xd_violence":
        unannotated = [
            r["video_id"] for r in rows
            if r["video_id"] not in annotations and not is_xd_normal(r["video_id"])
        ]
    else:
        unannotated = [r["video_id"] for r in rows if r["video_id"] not in annotations]
    if unannotated:
        raise EvalInputError(
            f"{len(unannotated)} videos missing from annotations file: {unannotated[:10]}"
        )

    snippet_scores_pv: list[np.ndarray] = []
    frame_scores_pv: list[np.ndarray] = []
    labels_pv: list[np.ndarray] = []
    bad_len: list[str] = []

    resolved_aux_dirs = [Path(d) for d in (aux_feature_dirs or ())]
    resolved_aux_dims = list(aux_dims) if aux_dims is not None else []
    if resolved_aux_dirs and not resolved_aux_dims:
        vids = [r["video_id"] for r in rows]
        resolved_aux_dims = [infer_feature_dir_dim(d, vids, allow_kin_suffix=True) for d in resolved_aux_dirs]
    resolved_pc_dim = int(person_crop_dim or getattr(model, "person_crop_dim", 0))
    if person_crop_dir is not None and resolved_pc_dim <= 0:
        resolved_pc_dim = infer_feature_dir_dim(person_crop_dir, [r["video_id"] for r in rows], allow_kin_suffix=False)

    for r in rows:
        vid = r["video_id"]
        embs = load_embeddings(model_id, vid, sample_fps, cache_dir)
        want = math.ceil(r["n_frames"] * sample_fps / r["fps"])
        if abs(len(embs) - want) > LENGTH_TOLERANCE:
            bad_len.append(f"{vid} (cache={len(embs)}, expected~{want})")
            continue
        vid_aux = (
            load_aligned_aux_features(
                vid,
                len(embs),
                resolved_aux_dirs,
                resolved_aux_dims,
                aux_mean=aux_mean,
                aux_std=aux_std,
            )
            if resolved_aux_dirs and getattr(model, "aux_dim", 0) > 0
            else None
        )
        vid_pc = (
            load_aligned_person_features(vid, len(embs), person_crop_dir, resolved_pc_dim)
            if person_crop_dir is not None and getattr(model, "person_crop_dim", 0) > 0 and resolved_pc_dim > 0
            else None
        )
        raw_probs = score_embeddings_mil(
            model, embs, device=device, debias_beta=debias_beta,
            window_len=window_len, stride=stride, return_aligned=False,
            domain_id=domain_id, normal_anchor=normal_anchor,
            aux_feats=vid_aux, person_feats=vid_pc,
        )
        assert isinstance(raw_probs, np.ndarray)
        sm = smooth_scores(
            raw_probs, ema_alpha=ema_alpha, median_kernel=median_kernel,
            topk_window=topk_window, topk_k=topk_k,
        )
        if not np.isfinite(sm).all():
            raise EvalInputError(f"Non-finite scores produced for {vid}")
        snippet_scores_pv.append(sm)
        frame_scores_pv.append(expand_to_frames(sm, sample_fps, r["fps"], r["n_frames"]))
        gt_fn = load_xd_gt if dataset == "xd_violence" else load_gt
        labels_pv.append(gt_fn(annotations, vid, r["n_frames"]))

    if bad_len:
        raise EvalInputError(
            f"Cache length mismatch (> {LENGTH_TOLERANCE} samples) for {len(bad_len)} videos: {bad_len[:10]}"
        )

    t_score = time.time() - t0
    micro = fast_frame_level_auc(frame_scores_pv, labels_pv)
    lo, hi = fast_video_bootstrap_auc_ci(frame_scores_pv, labels_pv, n_bootstraps=n_bootstraps, seed=seed)
    ap_micro = fast_frame_level_ap(frame_scores_pv, labels_pv)
    ap_lo, ap_hi = fast_video_bootstrap_ap_ci(frame_scores_pv, labels_pv, n_bootstraps=n_bootstraps, seed=seed)

    def _nan_to_none(v: float) -> float | None:
        return None if v is None or math.isnan(v) else float(v)

    per_video = []
    for r, s, y in zip(rows, frame_scores_pv, labels_pv):
        per_video.append({
            "video_id": r["video_id"],
            "n_frames": int(len(s)),
            "n_anomalous_frames": int(y.sum()),
            "auc": _nan_to_none(fast_frame_level_auc([s], [y])),
        })
    macro_vals = [v["auc"] for v in per_video if v["auc"] is not None]
    per_class = compute_per_class_metrics(
        [r["video_id"] for r in rows], frame_scores_pv, labels_pv, dataset=dataset
    )
    n_anom = sum(1 for y in labels_pv if y.any())

    op = compute_operating_point_metrics(
        rows, snippet_scores_pv, annotations, sample_fps=sample_fps,
        threshold=threshold, min_len_s=min_len_s, merge_gap_s=merge_gap_s,
    )

    return {
        "protocol": "micro-pooled frame-level AUC & AP, CI bootstrap over videos",
        "dataset": dataset,
        "auc_micro": _nan_to_none(micro),
        "frame_level_auc": _nan_to_none(micro),
        "ci_lo": _nan_to_none(lo),
        "ci_hi": _nan_to_none(hi),
        "ap_micro": _nan_to_none(ap_micro),
        "frame_level_ap": _nan_to_none(ap_micro),
        "ap_ci_lo": _nan_to_none(ap_lo),
        "ap_ci_hi": _nan_to_none(ap_hi),
        "ap_ci_95": [_nan_to_none(ap_lo), _nan_to_none(ap_hi)],
        "auc_macro_mean_per_video": _nan_to_none(float(np.mean(macro_vals))) if macro_vals else None,
        "n_videos": len(rows),
        "n_videos_anomalous": n_anom,
        "n_videos_normal": len(rows) - n_anom,
        "n_frames": int(sum(len(s) for s in frame_scores_pv)),
        "n_anomalous_frames": int(sum(int(y.sum()) for y in labels_pv)),
        "operating_point": op,
        "eval_params": {
            "model_id": model_id,
            "sample_fps": sample_fps,
            "debias_beta": debias_beta,
            "window_len": window_len,
            "stride": stride,
            "ema_alpha": ema_alpha,
            "median_kernel": median_kernel,
            "topk_window": topk_window,
            "topk_k": topk_k,
            "n_bootstraps": n_bootstraps,
            "seed": seed,
        },
        "elapsed_s": {"score": round(t_score, 2), "total": round(time.time() - t0, 2)},
        "per_class": per_class,
        "per_video": per_video,
    }


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def write_json_atomic(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/temporal_mil_so400m.pt")
    p.add_argument("--manifest", default="manifests/ucf_test.csv")
    p.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    p.add_argument("--dataset", default="ucf_crime", choices=["ucf_crime", "xd_violence"])
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--model", default=None, help="Override model_id from checkpoint config")
    p.add_argument("--fps", type=float, default=None, help="Override sample_fps from checkpoint config")
    p.add_argument("--debias-beta", type=float, default=None, help="Override debias_beta from checkpoint config")
    p.add_argument(
        "--normal-anchor-rag-dir",
        default=None,
        help="Optional train_kb RAG dir whose normal prototypes anchor non-inverting scene debiasing",
    )
    p.add_argument(
        "--aux-feature-dirs",
        default=None,
        help="Optional comma-separated dirs of 2-D (T, C) auxiliary feature .npy caches",
    )
    p.add_argument(
        "--person-crop-dir",
        default=None,
        help="Optional dir of 2-D (T, D) person-crop embedding .npy caches",
    )
    p.add_argument("--window-len", type=int, default=256, help="Sliding window length (0 = full sequence)")
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--ema-alpha", type=float, default=1.0)
    p.add_argument("--median-kernel", type=int, default=1)
    p.add_argument("--topk-window", type=int, default=1)
    p.add_argument("--topk-k", type=int, default=1)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--min-len-s", type=float, default=1.0)
    p.add_argument("--merge-gap-s", type=float, default=5.0)
    p.add_argument("--n-bootstraps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt_cfg = load_mil_checkpoint(args.checkpoint, device=dev)
    model_id = args.model or str(ckpt_cfg.get("model_id", "google/siglip2-so400m-patch14-384"))
    sample_fps = args.fps if args.fps is not None else float(ckpt_cfg.get("fps", 2.0))
    beta_by_ds = ckpt_cfg.get("debias_beta_by_dataset", {})
    default_beta = float(beta_by_ds.get(args.dataset, ckpt_cfg.get("debias_beta", 0.5)))
    debias_beta = args.debias_beta if args.debias_beta is not None else default_beta
    dom_map = ckpt_cfg.get("domain_to_idx", {})
    domain_id = int(dom_map.get(args.dataset, 0)) if dom_map else None

    rows = read_eval_manifest(args.manifest)
    annotations = load_xd_annotations(args.annotations) if args.dataset == "xd_violence" else load_annotations(args.annotations)
    normal_anchor = None
    if args.normal_anchor_rag_dir:
        from vad.rag.store import MultimodalRAGStore  # noqa: E402

        rag_store = MultimodalRAGStore.load(args.normal_anchor_rag_dir)
        rag_store.assert_no_leakage({r["video_id"] for r in rows})
        normal_anchor = rag_store.normal_vis.reconstruct_n(0, rag_store.normal_vis.ntotal)

    aux_dirs = [Path(s.strip()) for s in (args.aux_feature_dirs or "").split(",") if s.strip()]
    person_crop_dir = Path(args.person_crop_dir) if args.person_crop_dir else None

    res = evaluate_temporal_mil(
        model=model,
        rows=rows,
        annotations=annotations,
        model_id=model_id,
        sample_fps=sample_fps,
        cache_dir=args.cache_dir,
        device=dev,
        debias_beta=debias_beta,
        window_len=args.window_len,
        stride=args.stride,
        ema_alpha=args.ema_alpha,
        median_kernel=args.median_kernel,
        topk_window=args.topk_window,
        topk_k=args.topk_k,
        threshold=args.threshold,
        min_len_s=args.min_len_s,
        merge_gap_s=args.merge_gap_s,
        n_bootstraps=args.n_bootstraps,
        seed=args.seed,
        dataset=args.dataset,
        domain_id=domain_id,
        normal_anchor=normal_anchor,
        aux_feature_dirs=aux_dirs or None,
        aux_dims=ckpt_cfg.get("aux_dims"),
        aux_mean=ckpt_cfg.get("aux_mean"),
        aux_std=ckpt_cfg.get("aux_std"),
        person_crop_dir=person_crop_dir,
        person_crop_dim=int(ckpt_cfg.get("person_crop_dim", 0)),
    )
    res["checkpoint"] = str(args.checkpoint)
    res["checkpoint_config"] = ckpt_cfg
    res["manifest"] = str(args.manifest)
    res["commit"] = _git_commit()
    res["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    out_path = write_json_atomic(Path(args.out), res)
    fmt = lambda v: "nan" if v is None else f"{100.0 * v:.2f}"  # noqa: E731
    op = res["operating_point"]
    print(
        f"C1 TemporalMIL: AUC micro {fmt(res['auc_micro'])} "
        f"CI95 [{fmt(res['ci_lo'])}, {fmt(res['ci_hi'])}] "
        f"macro {fmt(res['auc_macro_mean_per_video'])} | "
        f"FA/hr={op['fa_per_hour']} inc_recall={op['incident_recall']} win_prec={op['window_precision']} "
        f"({res['n_videos']} videos, {res['n_frames']} frames) -> {out_path}"
    )
    print(format_per_class_table(res["per_class"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
