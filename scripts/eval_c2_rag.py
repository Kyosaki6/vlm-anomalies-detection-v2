# -*- coding: utf-8 -*-
"""Evaluate C2 (TemporalMIL + Contrastive Multimodal RAG) with val_tune-only tuning (Phase 2.4).

Usage:
    python scripts/eval_c2_rag.py \
        --checkpoint checkpoints/temporal_mil_so400m.pt \
        --rag-dir index/rag_so400m \
        --val-manifest manifests/ucf_val_tune.csv \
        --test-manifest manifests/ucf_test.csv \
        --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
        --out results/eval_C2_rag.json

Strictly tunes (alpha, w1, w2) on val_tune ONLY, asserts 0 leakage between RAG KB and test split,
then runs locked micro frame-level AUC + video-level 95% bootstrap CI on ucf_test.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
    smooth_scores,
    write_json_atomic,
)
from vad.datasets.ucf_crime import Annotation, load_annotations, load_gt  # noqa: E402
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.eval.metrics import fast_frame_level_auc, fast_video_bootstrap_auc_ci, roc_auc  # noqa: E402
from vad.rag.store import MultimodalRAGStore, fuse_temp_rag, l2_normalize  # noqa: E402
from vad.temporal.ops import expand_to_frames  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "eval_C2_rag.json"


def _is_normal_video(video_id: str, path: str) -> bool:
    return "Normal" in video_id or "Normal" in Path(path).parts


def tune_c2_on_val_tune(
    model,
    rag_store: MultimodalRAGStore,
    val_manifest: str | Path,
    model_id: str,
    sample_fps: float,
    cache_dir: str | Path,
    device: torch.device | str = "cpu",
    debias_beta: float = 0.5,
    top_k_frac: float = 0.125,
    rag_k: int = 5,
    txt_weight: float = 0.0,
    alphas: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25),
    w2_grid: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5),
    use_aligned: bool = True,
) -> dict[str, Any]:
    """Grid-search (alpha, w1, w2) strictly on val_tune video-level ROC-AUC."""
    with open(val_manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    s_temp_list: list[np.ndarray] = []
    feat_list: list[np.ndarray] = []
    labels: list[bool] = []
    for r in rows:
        vid = r["video_id"]
        if not has_cached(model_id, vid, sample_fps, cache_dir):
            continue
        embs = load_embeddings(model_id, vid, sample_fps, cache_dir).astype(np.float32)
        probs, aligned = score_embeddings_mil(
            model, embs, device=device, debias_beta=debias_beta, return_aligned=True
        )
        s_temp_list.append(probs)
        feat_list.append(aligned if use_aligned else l2_normalize(embs))
        labels.append(not _is_normal_video(vid, r.get("path", "")))

    if not s_temp_list:
        raise EvalInputError(f"No cached val_tune videos found for {val_manifest}")

    # Precompute abn/norm top-k similarity per video once, then sweep alpha & w2 quickly
    best_auc = -1.0
    best_cfg = {"alpha": 1.0, "w1": 1.0, "w2": 0.0}
    c1_val_scores = [float(np.sort(s)[-max(1, int(round(len(s) * top_k_frac))):].mean()) for s in s_temp_list]
    c1_val_auc = float(roc_auc(c1_val_scores, labels))

    for alpha in alphas:
        s_rag_list = [
            rag_store.score_contrastive(feat, k=rag_k, alpha=alpha, txt_weight=txt_weight)
            for feat in feat_list
        ]
        for w2 in w2_grid:
            w1 = round(1.0 - w2, 4)
            vid_scores = []
            for st, sr in zip(s_temp_list, s_rag_list):
                fused = fuse_temp_rag(st, sr, w1=w1, w2=w2)
                k = max(1, int(round(len(fused) * top_k_frac)))
                vid_scores.append(float(np.sort(fused)[-k:].mean()))
            auc = float(roc_auc(vid_scores, labels))
            if not math.isnan(auc) and auc > best_auc:
                best_auc = auc
                best_cfg = {"alpha": float(alpha), "w1": float(w1), "w2": float(w2)}

    return {
        "n_val_videos": len(s_temp_list),
        "c1_val_video_auc": None if math.isnan(c1_val_auc) else round(c1_val_auc, 4),
        "c2_best_val_video_auc": None if best_auc < 0 else round(best_auc, 4),
        **best_cfg,
    }


def evaluate_c2_test(
    model,
    rag_store: MultimodalRAGStore,
    test_rows: list[dict[str, Any]],
    annotations: dict[str, Annotation],
    model_id: str,
    sample_fps: float,
    cache_dir: str | Path,
    alpha: float,
    w1: float,
    w2: float,
    rag_k: int = 5,
    txt_weight: float = 0.0,
    debias_beta: float = 0.5,
    ema_alpha: float = 1.0,
    median_kernel: int = 1,
    threshold: float = 0.5,
    n_bootstraps: int = 1000,
    seed: int = 42,
    use_aligned: bool = True,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Locked frame-level micro-AUC evaluation of C2 on UCF-Crime test (290 videos)."""
    t0 = time.time()
    test_ids = {r["video_id"] for r in test_rows}
    rag_store.assert_no_leakage(test_ids)

    missing = [r["video_id"] for r in test_rows if not has_cached(model_id, r["video_id"], sample_fps, cache_dir)]
    if missing:
        raise EvalInputError(f"Missing cached test embeddings for {len(missing)} videos: {missing[:10]}")
    unannotated = [r["video_id"] for r in test_rows if r["video_id"] not in annotations]
    if unannotated:
        raise EvalInputError(f"{len(unannotated)} test videos missing from annotations: {unannotated[:10]}")

    snippet_scores_pv: list[np.ndarray] = []
    frame_scores_pv: list[np.ndarray] = []
    labels_pv: list[np.ndarray] = []

    for r in test_rows:
        vid = r["video_id"]
        embs = load_embeddings(model_id, vid, sample_fps, cache_dir).astype(np.float32)
        want = math.ceil(r["n_frames"] * sample_fps / r["fps"])
        if abs(len(embs) - want) > LENGTH_TOLERANCE:
            raise EvalInputError(f"Cache length mismatch for {vid}: {len(embs)} vs ~{want}")
        s_temp, aligned = score_embeddings_mil(
            model, embs, device=device, debias_beta=debias_beta, return_aligned=True
        )
        feat = aligned if use_aligned else l2_normalize(embs)
        s_rag = rag_store.score_contrastive(feat, k=rag_k, alpha=alpha, txt_weight=txt_weight)
        fused = fuse_temp_rag(s_temp, s_rag, w1=w1, w2=w2)
        sm = smooth_scores(fused, ema_alpha=ema_alpha, median_kernel=median_kernel)
        snippet_scores_pv.append(sm)
        frame_scores_pv.append(expand_to_frames(sm, sample_fps, r["fps"], r["n_frames"]))
        labels_pv.append(load_gt(annotations, vid, r["n_frames"]))

    micro = fast_frame_level_auc(frame_scores_pv, labels_pv)
    lo, hi = fast_video_bootstrap_auc_ci(frame_scores_pv, labels_pv, n_bootstraps=n_bootstraps, seed=seed)
    op = compute_operating_point_metrics(
        test_rows, snippet_scores_pv, annotations, sample_fps=sample_fps, threshold=threshold
    )

    def _clean(v: float) -> float | None:
        return None if v is None or math.isnan(v) else float(v)

    return {
        "protocol": "micro-pooled frame-level AUC (LAVAD), CI bootstrap over videos",
        "auc_micro": _clean(micro),
        "ci_lo": _clean(lo),
        "ci_hi": _clean(hi),
        "n_videos": len(test_rows),
        "n_frames": int(sum(len(s) for s in frame_scores_pv)),
        "operating_point": op,
        "c2_params": {"alpha": alpha, "w1": w1, "w2": w2, "rag_k": rag_k, "txt_weight": txt_weight},
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/temporal_mil_so400m.pt")
    p.add_argument("--rag-dir", default="index/rag_so400m")
    p.add_argument("--val-manifest", default="manifests/ucf_val_tune.csv")
    p.add_argument("--test-manifest", default="manifests/ucf_test.csv")
    p.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--rag-k", type=int, default=5)
    p.add_argument("--txt-weight", type=float, default=0.0)
    p.add_argument("--ema-alpha", type=float, default=1.0)
    p.add_argument("--median-kernel", type=int, default=1)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--n-bootstraps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--raw-embeddings", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt_cfg = load_mil_checkpoint(args.checkpoint, device=dev)
    mid = str(ckpt_cfg.get("model_id", "google/siglip2-so400m-patch14-384"))
    fps = float(ckpt_cfg.get("fps", 2.0))
    beta = float(ckpt_cfg.get("debias_beta", 0.5))

    rag_store = MultimodalRAGStore.load(args.rag_dir)
    tuned = tune_c2_on_val_tune(
        model, rag_store, args.val_manifest, mid, fps, args.cache_dir,
        device=dev, debias_beta=beta, rag_k=args.rag_k, txt_weight=args.txt_weight,
        use_aligned=not args.raw_embeddings,
    )

    test_rows = read_eval_manifest(args.test_manifest)
    annotations = load_annotations(args.annotations)
    res = evaluate_c2_test(
        model, rag_store, test_rows, annotations, mid, fps, args.cache_dir,
        alpha=tuned["alpha"], w1=tuned["w1"], w2=tuned["w2"],
        rag_k=args.rag_k, txt_weight=args.txt_weight, debias_beta=beta,
        ema_alpha=args.ema_alpha, median_kernel=args.median_kernel,
        threshold=args.threshold, n_bootstraps=args.n_bootstraps, seed=args.seed,
        use_aligned=not args.raw_embeddings, device=dev,
    )
    res["val_tune"] = tuned
    res["commit"] = _git_commit()
    res["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out_path = write_json_atomic(Path(args.out), res)
    fmt = lambda v: "nan" if v is None else f"{100.0 * v:.2f}"  # noqa: E731
    print(
        f"C2 (Temp+RAG): AUC micro {fmt(res['auc_micro'])} "
        f"CI95 [{fmt(res['ci_lo'])}, {fmt(res['ci_hi'])}] "
        f"(val_tune alpha={tuned['alpha']}, w1={tuned['w1']}, w2={tuned['w2']}) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
