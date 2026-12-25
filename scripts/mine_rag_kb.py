# -*- coding: utf-8 -*-
"""Mine clean anomaly key-snippets & diverse+hard-normal prototypes from train_kb (Phase 2.2).

Usage:
    python scripts/mine_rag_kb.py \
        --checkpoint checkpoints/temporal_mil_so400m.pt \
        --train-kb manifests/ucf_train_kb.csv \
        --test-manifest manifests/ucf_test.csv \
        --out-dir index/rag_so400m
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collections import defaultdict
from scripts.eval_temporal_mil import load_mil_checkpoint, score_embeddings_mil  # noqa: E402
from vad.datasets.xd_violence import is_xd_normal, parse_xd_filename_labels  # noqa: E402
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.rag.store import (  # noqa: E402
    MultimodalRAGStore,
    PastEventRecord,
    l2_normalize,
    mine_peak_windows,
)

ROOT = Path(__file__).resolve().parents[1]


def _is_normal_video(video_id: str, path: str, dataset: str = "ucf_crime") -> bool:
    if dataset == "xd_violence":
        return is_xd_normal(video_id)
    return "Normal" in video_id or "Normal" in Path(path).parts


def _infer_class_label(video_id: str, path: str, dataset: str = "ucf_crime", labels_col: str = "") -> str:
    if dataset == "xd_violence":
        if labels_col.strip():
            return labels_col.strip().split("|")[0]
        return parse_xd_filename_labels(video_id)[0]
    if _is_normal_video(video_id, path, dataset):
        return "Normal"
    # e.g. Abuse028_x264 -> Abuse, RoadAccidents001_x264 -> RoadAccidents
    m = re.match(r"^([A-Za-z]+)", video_id)
    return m.group(1) if m else "Unknown"


def _source_tag_for_dataset(dataset: str) -> str:
    return "xd_train_kb" if dataset == "xd_violence" else "ucf_train_kb"


def _split_csv_paths(spec: str | Path | None) -> list[Path]:
    if spec is None:
        return []
    return [Path(s.strip()) for s in str(spec).split(",") if s.strip()]


def _read_video_ids(manifest_path: Path) -> set[str]:
    if not manifest_path.is_file():
        return set()
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        return {row["video_id"] for row in csv.DictReader(f) if row.get("video_id")}


def mine_rag_knowledge_base(
    checkpoint_path: str | Path,
    train_kb_manifest: str | Path,
    out_dir: str | Path,
    test_manifest: str | Path | None = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    model_id: str | None = None,
    sample_fps: float | None = None,
    debias_beta: float | None = None,
    max_peaks_per_video: int = 3,
    window_s: float = 6.0,
    min_peak_score: float = 0.25,
    n_normal_clusters: int = 4096,
    n_hard_normals: int = 1000,
    use_aligned_embeddings: bool = True,
    pseudo_label_dir: str | Path | None = None,
    min_pseudo_score: float = 0.75,
    pseudo_blend: float = 0.7,
    device: str | None = None,
    seed: int = 42,
) -> MultimodalRAGStore:
    """Mine anomaly key-snippets and diverse+hard-normal prototypes strictly from train_kb."""
    t0 = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt_cfg = load_mil_checkpoint(checkpoint_path, device=dev)
    mid = model_id or str(ckpt_cfg.get("model_id", "google/siglip2-so400m-patch14-384"))
    fps = sample_fps if sample_fps is not None else float(ckpt_cfg.get("fps", 2.0))
    beta_default = debias_beta if debias_beta is not None else float(ckpt_cfg.get("debias_beta", 0.5))
    beta_by_ds = ckpt_cfg.get("debias_beta_by_dataset", {})
    dom_map = ckpt_cfg.get("domain_to_idx", {})
    pseudo_dir_path = Path(pseudo_label_dir) if pseudo_label_dir is not None else None
    if not (0.0 <= float(pseudo_blend) <= 1.0):
        raise ValueError(f"pseudo_blend must be in [0, 1], got {pseudo_blend}")

    forbidden: set[str] = set()
    for tp in _split_csv_paths(test_manifest):
        forbidden |= _read_video_ids(tp)

    abn_embs: list[np.ndarray] = []
    records: list[PastEventRecord] = []
    norm_embs_by_src: dict[str, list[np.ndarray]] = defaultdict(list)
    norm_scores_by_src: dict[str, list[np.ndarray]] = defaultdict(list)

    n_abn_videos = 0
    n_norm_videos = 0
    n_skipped = 0

    rows: list[dict[str, str]] = []
    for mp in _split_csv_paths(train_kb_manifest):
        with open(mp, newline="", encoding="utf-8-sig") as f:
            rows.extend(csv.DictReader(f))

    for row in rows:
        vid = row["video_id"]
        dataset = (row.get("dataset") or "ucf_crime").strip()
        src_tag = _source_tag_for_dataset(dataset)
        beta = debias_beta if debias_beta is not None else float(beta_by_ds.get(dataset, beta_default))

        if vid in forbidden:
            raise ValueError(f"Anti-leakage violation: {vid} appears in both train_kb and test manifest!")
        if not has_cached(mid, vid, fps, cache_dir):
            n_skipped += 1
            continue

        raw_embs = load_embeddings(mid, vid, fps, cache_dir).astype(np.float32)
        dom_id = int(dom_map.get(dataset, 0)) if getattr(model, "num_domains", 0) > 0 else None
        probs, aligned = score_embeddings_mil(
            model, raw_embs, device=dev, debias_beta=beta, return_aligned=True, domain_id=dom_id
        )
        feat = aligned if use_aligned_embeddings else l2_normalize(raw_embs)

        if _is_normal_video(vid, row.get("path", ""), dataset):
            n_norm_videos += 1
            norm_embs_by_src[src_tag].append(feat)
            norm_scores_by_src[src_tag].append(probs)
        else:
            n_abn_videos += 1
            cls_label = _infer_class_label(vid, row.get("path", ""), dataset, row.get("labels", ""))
            mine_scores = probs
            eff_min_peak = min_peak_score
            if pseudo_dir_path is not None and float(pseudo_blend) > 0.0:
                p_file = pseudo_dir_path / f"{vid}.npy"
                if p_file.is_file():
                    p_arr = np.load(p_file).astype(np.float64)
                    if p_arr.ndim == 1 and len(p_arr) == len(probs) and np.isfinite(p_arr).all():
                        p_arr = np.clip(p_arr, 0.0, 1.0)
                        mine_scores = (1.0 - float(pseudo_blend)) * probs + float(pseudo_blend) * p_arr
                        eff_min_peak = min(min_peak_score, float(min_pseudo_score) * float(pseudo_blend))
            peaks = mine_peak_windows(
                mine_scores, sample_fps=fps, max_peaks=max_peaks_per_video,
                window_s=window_s, min_score=eff_min_peak,
            )
            # Always keep at least the single top peak for every anomalous train_kb video
            if not peaks:
                peaks = mine_peak_windows(mine_scores, sample_fps=fps, max_peaks=1, window_s=window_s, min_score=0.0)
            for k_idx, (s_idx, e_idx, peak_score) in enumerate(peaks):
                weights = np.maximum(mine_scores[s_idx:e_idx], 1e-4)
                pooled = np.average(feat[s_idx:e_idx], axis=0, weights=weights).astype(np.float32)
                pooled = l2_normalize(pooled)[0]
                emb_idx = len(abn_embs)
                abn_embs.append(pooled)
                records.append(
                    PastEventRecord(
                        past_event_id=f"{vid}_p{k_idx}",
                        video_id=vid,
                        class_label=cls_label,
                        t_start=round(s_idx / fps, 2),
                        t_end=round(e_idx / fps, 2),
                        mil_score=round(float(peak_score), 4),
                        vis_emb_idx=emb_idx,
                        source=src_tag,
                    )
                )

    if not abn_embs or not norm_embs_by_src:
        raise RuntimeError(
            f"Insufficient cached train_kb videos (abn={n_abn_videos}, norm={n_norm_videos}, skipped={n_skipped})"
        )

    abn_mat = np.stack(abn_embs, axis=0)
    proto_blocks: list[np.ndarray] = []
    normal_sources: list[str] = []
    total_diverse = 0
    total_hard = 0

    for src_tag in sorted(norm_embs_by_src):
        all_norm = np.concatenate(norm_embs_by_src[src_tag], axis=0).astype(np.float32)
        all_norm_scores = np.concatenate(norm_scores_by_src[src_tag], axis=0).astype(np.float64)
        dim = all_norm.shape[1]

        k_clusters = min(n_normal_clusters, len(all_norm))
        if k_clusters < len(all_norm) and k_clusters >= 2:
            kmeans = faiss.Kmeans(d=dim, k=k_clusters, niter=20, verbose=False, seed=seed, spherical=True)
            kmeans.train(l2_normalize(all_norm))
            diverse_norm = l2_normalize(kmeans.centroids)
        else:
            diverse_norm = l2_normalize(all_norm)

        k_hard = min(n_hard_normals, len(all_norm))
        if k_hard > 0:
            hard_idx = np.argsort(all_norm_scores)[-k_hard:]
            hard_norm = l2_normalize(all_norm[hard_idx])
            block = np.concatenate([diverse_norm, hard_norm], axis=0)
        else:
            block = diverse_norm

        proto_blocks.append(block)
        normal_sources.extend([src_tag] * len(block))
        total_diverse += len(diverse_norm)
        total_hard += k_hard

    norm_prototypes = np.concatenate(proto_blocks, axis=0)

    store = MultimodalRAGStore.build(
        abnormal_vis_embs=abn_mat,
        records=records,
        normal_vis_embs=norm_prototypes,
        forbidden_video_ids=forbidden,
        normal_sources=normal_sources,
    )
    store.save(out_dir)
    print(
        f"Mined RAG KB in {time.time() - t0:.1f}s -> {out_dir} | "
        f"abn_videos={n_abn_videos} -> {len(records)} key-snippets | "
        f"norm_videos={n_norm_videos} -> {len(norm_prototypes)} prototypes "
        f"(clusters={total_diverse} + hard={total_hard}) | skipped={n_skipped}"
    )
    return store


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/temporal_mil_so400m.pt")
    p.add_argument("--train-kb", default="manifests/ucf_train_kb.csv")
    p.add_argument("--test-manifest", default="manifests/ucf_test.csv")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out-dir", default="index/rag_so400m")
    p.add_argument("--model", default=None)
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--debias-beta", type=float, default=None)
    p.add_argument("--max-peaks", type=int, default=3)
    p.add_argument("--window-s", type=float, default=6.0)
    p.add_argument("--min-peak-score", type=float, default=0.25)
    p.add_argument("--n-normal-clusters", type=int, default=4096)
    p.add_argument("--n-hard-normals", type=int, default=1000)
    p.add_argument("--raw-embeddings", action="store_true", help="Use raw SigLIP embeddings instead of A-Branch aligned")
    p.add_argument("--pseudo-label-dir", default=None, help="Optional dir of train_kb VLM pseudo-labels for clean snippet mining")
    p.add_argument("--min-pseudo-score", type=float, default=0.75)
    p.add_argument("--pseudo-blend", type=float, default=0.7)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    mine_rag_knowledge_base(
        checkpoint_path=args.checkpoint,
        train_kb_manifest=args.train_kb,
        out_dir=args.out_dir,
        test_manifest=args.test_manifest,
        cache_dir=args.cache_dir,
        model_id=args.model,
        sample_fps=args.fps,
        debias_beta=args.debias_beta,
        max_peaks_per_video=args.max_peaks,
        window_s=args.window_s,
        min_peak_score=args.min_peak_score,
        n_normal_clusters=args.n_normal_clusters,
        n_hard_normals=args.n_hard_normals,
        use_aligned_embeddings=not args.raw_embeddings,
        pseudo_label_dir=args.pseudo_label_dir,
        min_pseudo_score=args.min_pseudo_score,
        pseudo_blend=args.pseudo_blend,
        device=args.device,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
