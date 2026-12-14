# -*- coding: utf-8 -*-
"""Per-class frame-level AUC/AP breakdown helpers for UCF-Crime and XD-Violence."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from vad.datasets.xd_violence import is_xd_normal, parse_xd_filename_labels
from vad.eval.metrics import fast_frame_level_ap, fast_frame_level_auc


def _nan_to_none(val: float | None) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return float(val)


def extract_video_classes(video_id: str, dataset: str) -> list[str]:
    """Return canonical class name(s) for a video_id under ucf_crime or xd_violence."""
    ds = (dataset or "ucf_crime").strip().lower()
    if ds == "xd_violence":
        if is_xd_normal(video_id):
            return ["Normal"]
        labels = list(parse_xd_filename_labels(video_id))
        return labels if labels else ["Unknown"]

    if "Normal" in video_id:
        return ["Normal"]
    m = re.match(r"^([A-Za-z]+)", video_id)
    if m:
        return [m.group(1)]
    return ["Unknown"]


def compute_per_class_metrics(
    video_ids: Sequence[str],
    frame_scores_pv: Sequence[np.ndarray],
    labels_pv: Sequence[np.ndarray],
    dataset: str,
) -> dict[str, dict[str, Any]]:
    """Compute per-class mean video AUC plus class+normal pooled micro AUC and micro AP.

    Multi-label XD-Violence videos contribute to every active anomaly class bucket.
    Undefined metrics (e.g. zero positive or zero negative frames) are returned as None.
    """
    if not (len(video_ids) == len(frame_scores_pv) == len(labels_pv)):
        raise ValueError(
            f"Length mismatch: video_ids={len(video_ids)}, "
            f"frame_scores_pv={len(frame_scores_pv)}, labels_pv={len(labels_pv)}"
        )

    normal_scores: list[np.ndarray] = []
    normal_labels: list[np.ndarray] = []
    by_class_idx: dict[str, list[int]] = defaultdict(list)

    for idx, vid in enumerate(video_ids):
        classes = extract_video_classes(vid, dataset)
        if classes == ["Normal"]:
            normal_scores.append(frame_scores_pv[idx])
            normal_labels.append(labels_pv[idx])
            continue
        for cls in classes:
            if cls != "Normal":
                by_class_idx[cls].append(idx)

    raw_out: dict[str, dict[str, Any]] = {}
    for cls, indices in by_class_idx.items():
        cls_scores = [frame_scores_pv[i] for i in indices]
        cls_labels = [labels_pv[i] for i in indices]

        vid_aucs: list[float] = []
        for s, y in zip(cls_scores, cls_labels):
            a = fast_frame_level_auc([s], [y])
            if not math.isnan(a):
                vid_aucs.append(float(a))
        mean_vid_auc = float(np.mean(vid_aucs)) if vid_aucs else None

        pooled_scores = cls_scores + normal_scores
        pooled_labels = cls_labels + normal_labels
        has_neg = any((y == 0).any() for y in pooled_labels)
        pooled_auc = _nan_to_none(fast_frame_level_auc(pooled_scores, pooled_labels))
        pooled_ap = _nan_to_none(fast_frame_level_ap(pooled_scores, pooled_labels)) if has_neg else None

        raw_out[cls] = {
            "n_videos": len(indices),
            "mean_video_auc": _nan_to_none(mean_vid_auc),
            "pooled_auc_with_normals": pooled_auc,
            "pooled_ap_with_normals": pooled_ap,
        }

    # Sort ascending by mean_video_auc so weakest classes appear first
    sorted_items = sorted(
        raw_out.items(),
        key=lambda kv: (-1.0 if kv[1]["mean_video_auc"] is None else kv[1]["mean_video_auc"], kv[0]),
    )
    return dict(sorted_items)


def format_per_class_table(per_class: dict[str, dict[str, Any]]) -> str:
    """Format a compact aligned per-class table (sorted worst-first)."""
    if not per_class:
        return "Per-class breakdown: (empty)"

    def _pct(v: float | None) -> str:
        return "   n/a" if v is None else f"{100.0 * v:6.2f}"

    lines = [
        "Per-class breakdown (worst mean video AUC first):",
        f"  {'Class':18s} {'N':>4s} {'VidAUC%':>8s} {'PoolAUC%':>9s} {'PoolAP%':>8s}",
    ]
    for cls, row in per_class.items():
        lines.append(
            f"  {cls:18s} {int(row['n_videos']):4d} "
            f"{_pct(row.get('mean_video_auc')):>8s} "
            f"{_pct(row.get('pooled_auc_with_normals')):>9s} "
            f"{_pct(row.get('pooled_ap_with_normals')):>8s}"
        )
    return "\n".join(lines)
