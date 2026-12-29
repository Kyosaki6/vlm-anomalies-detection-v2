# -*- coding: utf-8 -*-
"""Track 3 Evaluation on Data_stec: S-TEC E-S-O-A-C Mapping, Zero-Shot MIL + Lightweight Multi-Class Head.

Usage:
    python scripts/eval_datastec.py \
        --manifest manifests/datastec_videos.csv \
        --checkpoint checkpoints/temporal_mil_so400m.pt \
        --out results/eval_D1_datastec.json \
        --train-head
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_temporal_mil import load_mil_checkpoint, score_embeddings_mil  # noqa: E402
from vad.datasets.datastec_hygiene import (  # noqa: E402
    SOURCE_DOMAINS,
    classify_source_domain,
    deduplicate_datastec_records,
    extract_cv_group,
)
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.eval.metrics import roc_auc  # noqa: E402
from vad.features.pose_physics import POSE_PHYSICS_DIM, load_pose_physics  # noqa: E402
from vad.graph.graphrag import SurveillanceGraphRAG  # noqa: E402
from vad.rag.store import MultimodalRAGStore  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "eval_D1_datastec.json"


def _norm_key(text: str) -> str:
    """Fold Unicode accents, lowercase, and normalize separators for Vietnamese/English folder matching."""
    nfd = unicodedata.normalize("NFD", text.strip().lower())
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    folded = stripped.replace("đ", "d")
    return re.sub(r"[\s_\-/\\]+", " ", folded).strip()


def map_datastec_folder_to_event(
    split_or_path: str,
    *,
    strict_guard_policy: bool = False,
) -> tuple[str, bool]:
    """Map a Data_stec folder/path name to (canonical S-TEC EventType, is_anomalous).

    Returns ("Normal", False) for benign baseline folders, or (EventType, True) for incident folders.
    When ``strict_guard_policy=True``, guard policy violation folders (smoking, unprofessional
    posture, sitting on motorbike) map to ``("Guard_Policy_Violation", True)`` instead of ``Normal``.
    """
    k = _norm_key(split_or_path)
    if any(tok in k for tok in ("an trom", "trom cap", "steal", "theft", "shoplift")):
        return "Stealing", True
    if any(tok in k for tok in ("danh nhau", "gay roi", "assault", "violence")) or re.search(
        r"\bfight(?:ing|s)?\b", k
    ):
        return "Fighting", True
    if any(tok in k for tok in ("te nga", "bat tinh")) or re.search(r"\b(nga|fall|falls|falling|fallen)\b", k):
        return "Fallen_Person", True
    if any(tok in k for tok in ("ngu gat", "sleep")) or re.search(r"\bngu\b", k):
        return "Sleeping_On_Duty", True
    if any(
        tok in k
        for tok in (
            "nhay",
            "treo tuong",
            "dot nhap",
            "jump",
            "climb",
            "trespass",
            "unauthorized",
            "hazardous area",
            "restricted",
        )
    ):
        return "Unauthorized_Access", True
    if "crowd" in k:
        return "Crowd_Surge", True
    if any(tok in k for tok in ("luggage", "bag", "unattended")):
        return "Unattended_Luggage", True
    if any(tok in k for tok in ("fire", "smoke", "arson", "leak")):
        return "Fire_Leak_Damage", True
    if "patrol normal" in k or re.search(r"\b(normal|benign|standing|walking)\b", k):
        return "Normal", False
    if "security guard" in k:
        # Non-sleeping guard activity folders without explicit anomaly cue default to Normal
        if any(tok in k for tok in ("phone", "absent", "leaving")):
            return "Sleeping_On_Duty", True
        if strict_guard_policy and any(
            tok in k for tok in ("smoking", "smoke", "unprofessional", "posture", "motorbike", "sitting")
        ):
            return "Guard_Policy_Violation", True
        return "Normal", False
    return "Unknown", True


STEC_CLASS_PROMPTS: dict[str, list[str]] = {
    "Normal": [
        "CCTV security camera footage of normal everyday activity with people walking calmly",
        "surveillance video of a security guard standing on duty in a quiet corridor or lobby",
        "routine peaceful indoor or outdoor scene captured by a fixed security camera",
    ],
    "Stealing": [
        "CCTV footage of a person stealing an item, shoplifting, or taking property without permission",
        "surveillance video of a thief sneaking around and grabbing a package, bag, or object",
        "security camera capturing burglary or theft inside a home, store, or entrance",
    ],
    "Fighting": [
        "CCTV footage of two or more people fighting, punching, kicking, or physically assaulting each other",
        "surveillance video of a violent altercation or physical brawl between people",
        "security camera showing aggressive pushing, grappling, and street fighting",
    ],
    "Fallen_Person": [
        "CCTV footage of a person slipping, tripping, and falling down onto the floor",
        "surveillance video of an unconscious or injured person lying motionless on the ground",
        "security camera showing someone collapsing suddenly on the floor or sidewalk",
    ],
    "Sleeping_On_Duty": [
        "CCTV footage of a security guard sleeping or dozing off at a desk or chair while on duty",
        "surveillance video of a worker nodding off with head down or distracted on a phone while seated",
        "security camera showing a guard resting eyes closed instead of monitoring the post",
    ],
    "Unauthorized_Access": [
        "CCTV footage of a person climbing over a wall, fence, or barrier to enter a restricted area",
        "surveillance video of an intruder jumping a gate or trespassing into a hazardous or secured zone",
        "security camera capturing unauthorized entry into a closed or access-controlled facility",
    ],
    "Crowd_Surge": [
        "CCTV footage of a dense crowd surging, rushing, or gathering chaotically in a public area",
        "surveillance video of many people running or pushing together in a crowded space",
    ],
    "Unattended_Luggage": [
        "CCTV footage of an unattended suitcase, backpack, or suspicious bag left alone in a public area",
        "surveillance video of an abandoned piece of luggage sitting near an entrance or hallway",
    ],
    "Fire_Leak_Damage": [
        "CCTV footage of fire flames, heavy smoke, or arson burning inside or outside a building",
        "surveillance video of a smoke cloud, water leak, or visible property damage hazard",
    ],
    "Guard_Policy_Violation": [
        "CCTV footage of a uniformed security guard smoking a cigarette, lounging on a motorbike, or slouching unprofessionally while on duty",
        "surveillance video of a security guard violating post discipline by sitting casually or smoking instead of patrolling",
    ],
}


class DataStecMultiClassHead(nn.Module):
    """Lightweight 2-layer MLP head over pooled SigLIP 2 video descriptors (+ optional prototype features)."""

    def __init__(self, feat_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mil_attention_weights(mil_probs: np.ndarray, temperature: float = 0.25) -> np.ndarray:
    """Numerically stable softmax attention weights over per-frame MIL anomaly probabilities."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    p = np.asarray(mil_probs, dtype=np.float32).reshape(-1)
    if p.size == 0:
        raise ValueError("mil_probs must be non-empty")
    if not np.isfinite(p).all():
        raise ValueError("mil_probs contains NaN or Inf")
    shifted = (p - float(p.max())) / float(temperature)
    exp_w = np.exp(shifted)
    w = exp_w / float(exp_w.sum())
    return w.astype(np.float32)


def pool_video_embedding(embs: np.ndarray) -> np.ndarray:
    """Mean + max pooling over (T, D) -> (2*D,) float32 video descriptor."""
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D embeddings, got {arr.shape}")
    mean_v = arr.mean(axis=0)
    max_v = arr.max(axis=0)
    return np.concatenate([mean_v, max_v], axis=0).astype(np.float32)


def debias_video_embeddings(embs: np.ndarray, beta: float = 0.7) -> np.ndarray:
    """Subtract static per-video camera/lighting background prototype before pooling (VIDE-style).

    Given (T, D) snippet embeddings:
      1. L2-normalize row-wise: u = embs / max(||embs||, 1e-8).
      2. Compute video background mean: bg = mean(u, axis=0, keepdims=True).
      3. Subtract static background: d = u - beta * bg, then L2-renormalize row-wise.
    Edge case T <= 1 returns u unchanged (no zero-division).
    """
    if not (isinstance(beta, (int, float)) and math.isfinite(float(beta)) and 0.0 <= float(beta) <= 1.0):
        raise ValueError(f"beta must be finite and in [0, 1], got {beta}")
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D embeddings, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("embeddings contain NaN or Inf")
    u = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    if u.shape[0] <= 1 or beta == 0.0:
        return u.astype(np.float32)
    bg = u.mean(axis=0, keepdims=True)
    d = u - float(beta) * bg
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
    return d.astype(np.float32)


def attention_pool_video_embedding(
    embs: np.ndarray,
    mil_probs: np.ndarray,
    temperature: float = 0.25,
) -> np.ndarray:
    """Mean + max + MIL-attention-weighted pooling over (T, D) -> (3*D,) float32 descriptor."""
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D embeddings, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("embeddings contain NaN or Inf")
    w = _mil_attention_weights(mil_probs, temperature=temperature)
    if w.shape[0] != arr.shape[0]:
        raise ValueError(f"mil_probs length {w.shape[0]} != embeddings length {arr.shape[0]}")
    mean_v = arr.mean(axis=0)
    max_v = arr.max(axis=0)
    attn_v = (w[:, None] * arr).sum(axis=0)
    return np.concatenate([mean_v, max_v, attn_v], axis=0).astype(np.float32)


def triphase_pool_video_embedding(
    embs: np.ndarray,
    mil_probs: np.ndarray,
    peak_half_width: int = 2,
) -> np.ndarray:
    """Tri-Phase [e_pre, e_peak, e_post, e_post - e_pre] pooling around argmax(mil_probs) -> (4*D,)."""
    arr = np.asarray(embs, dtype=np.float32)
    probs = np.asarray(mil_probs, dtype=np.float32).reshape(-1)
    if arr.ndim != 2 or arr.shape[0] == 0 or probs.size != arr.shape[0]:
        raise ValueError(f"Invalid shapes for triphase_pool: embs={arr.shape}, probs={probs.shape}")
    if not (np.isfinite(arr).all() and np.isfinite(probs).all()):
        raise ValueError("embs and mil_probs must be finite")
    u = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    t_len = u.shape[0]
    p_idx = int(np.argmax(probs))
    lo = max(0, p_idx - int(peak_half_width))
    hi = min(t_len, p_idx + int(peak_half_width) + 1)
    e_peak = u[lo:hi].mean(axis=0)
    e_pre = u[:lo].mean(axis=0) if lo > 0 else u[: max(1, p_idx + 1)].mean(axis=0)
    e_post = u[hi:].mean(axis=0) if hi < t_len else u[max(0, p_idx) :].mean(axis=0)
    e_diff = e_post - e_pre
    return np.concatenate([e_pre, e_peak, e_post, e_diff], axis=0).astype(np.float32)


def compute_rag_bridge_features(
    embs: np.ndarray,
    mil_probs: np.ndarray,
    rag_store: MultimodalRAGStore,
    bridge_classes: Sequence[str] = ("Burglary", "Stealing", "Fighting", "Assault"),
    top_k: int = 5,
    temperature: float = 0.25,
) -> np.ndarray:
    """Cross-dataset Vision-RAG prototype bridge: mean top-k cosine sim per UCF anomaly class."""
    arr = np.asarray(embs, dtype=np.float32)
    w = _mil_attention_weights(mil_probs, temperature=temperature)
    u = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    query = (w[:, None] * u).sum(axis=0)
    query = query / max(float(np.linalg.norm(query)), 1e-8)

    out = np.zeros(len(bridge_classes), dtype=np.float32)
    abn_idx = rag_store.abnormal_vis
    if abn_idx is None or abn_idx.ntotal == 0:
        return out
    abn_mat = np.asarray(abn_idx.reconstruct_n(0, abn_idx.ntotal), dtype=np.float32)
    by_cls: dict[str, list[int]] = defaultdict(list)
    for rec in rag_store.records:
        if 0 <= int(rec.vis_emb_idx) < len(abn_mat):
            by_cls[str(rec.class_label)].append(int(rec.vis_emb_idx))
    for i, cname in enumerate(bridge_classes):
        idxs = by_cls.get(str(cname), [])
        if not idxs:
            continue
        sub = abn_mat[idxs]
        sub_u = sub / np.maximum(np.linalg.norm(sub, axis=-1, keepdims=True), 1e-8)
        sims = sub_u @ query
        k = min(int(top_k), sims.size)
        out[i] = float(np.sort(sims)[-k:].mean())
    return out


def load_pairwise_vlm_cache(jsonl_path: str | Path) -> dict[tuple[str, tuple[str, str]], tuple[str, float]]:
    """Load pairwise VLM disambiguation JSONL -> {(video_id, (cls_a, cls_b)): (chosen, p_first)}."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Pairwise VLM cache not found: {p}")
    out: dict[tuple[str, tuple[str, str]], tuple[str, float]] = {}
    with open(p, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            vid = str(d["video_id"]).strip()
            pair_raw = d["pair"]
            pair_key = tuple(sorted((str(pair_raw[0]), str(pair_raw[1]))))
            out[(vid, (pair_key[0], pair_key[1]))] = (str(d["chosen"]), float(d["p_first"]))
    return out


def apply_pairwise_vlm_tiebreak(
    mlp_logits: np.ndarray,
    classes: Sequence[str],
    video_ids: Sequence[str],
    pairwise_cache: dict[tuple[str, tuple[str, str]], tuple[str, float]],
    margin: float = 0.25,
    base_preds: np.ndarray | None = None,
) -> np.ndarray:
    """Invoke pairwise VLM tie-break ONLY when MLP top-2 form a cached confused pair with prob margin < margin."""
    logits = np.asarray(mlp_logits, dtype=np.float64)
    probs = _softmax_rows(logits)
    preds = np.argmax(logits, axis=-1).astype(np.int64) if base_preds is None else np.asarray(base_preds, dtype=np.int64).copy()
    if logits.shape[1] < 2:
        return preds
    cls_to_idx = {str(c): i for i, c in enumerate(classes)}
    for i, vid in enumerate(video_ids):
        order = np.argsort(-probs[i])
        top1_i, top2_i = int(order[0]), int(order[1])
        if float(probs[i, top1_i] - probs[i, top2_i]) >= float(margin):
            continue
        c1, c2 = str(classes[top1_i]), str(classes[top2_i])
        pk = tuple(sorted((c1, c2)))
        hit = pairwise_cache.get((str(vid), (pk[0], pk[1])))
        if hit is not None and hit[0] in cls_to_idx:
            preds[i] = cls_to_idx[hit[0]]
    return preds


def compute_temporal_motion_features(
    embs: np.ndarray,
    mil_probs: np.ndarray,
    still_thresh: float = 0.05,
) -> np.ndarray:
    """Compute 6-D temporal motion & stillness summary vector for one video.

    Features:
      0: mean_delta — mean consecutive L2 embedding velocity ||e_t - e_{t-1}||
      1: std_delta  — std of consecutive velocity
      2: max_delta  — peak velocity
      3: still_frac — fraction of steps with velocity < still_thresh
      4: second_half_still_ratio — log1p(mean_2nd) - log1p(mean_1st)
      5: mil_peak_score — max(mil_probs)
    """
    arr = np.asarray(embs, dtype=np.float32)
    probs = np.asarray(mil_probs, dtype=np.float32).reshape(-1)
    if arr.ndim != 2 or arr.shape[0] == 0 or probs.size == 0:
        raise ValueError("embs must be non-empty 2-D and mil_probs non-empty 1-D")
    if not (np.isfinite(arr).all() and np.isfinite(probs).all()):
        raise ValueError("embs and mil_probs must be finite")

    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    unit = arr / np.maximum(norms, 1e-8)
    mil_peak = float(np.max(probs))
    if unit.shape[0] <= 1:
        return np.array([0.0, 0.0, 0.0, 1.0, 0.0, mil_peak], dtype=np.float32)

    diffs = np.linalg.norm(unit[1:] - unit[:-1], axis=-1)
    mean_d = float(np.mean(diffs))
    std_d = float(np.std(diffs))
    max_d = float(np.max(diffs))
    still_f = float(np.mean(diffs < still_thresh))
    mid = max(1, len(diffs) // 2)
    m1 = float(np.mean(diffs[:mid]))
    m2 = float(np.mean(diffs[mid:])) if mid < len(diffs) else m1
    half_ratio = float(math.log1p(m2) - math.log1p(m1))
    return np.array([mean_d, std_d, max_d, still_f, half_ratio, mil_peak], dtype=np.float32)


def compute_prototype_features(
    embs: np.ndarray,
    mil_probs: np.ndarray,
    proto_embs: np.ndarray,
    temperature: float = 0.25,
) -> np.ndarray:
    """Compute (2*C,) float32 [max_frame_cos_sim, mil_weighted_cos_sim] against class text prototypes."""
    arr = np.asarray(embs, dtype=np.float32)
    protos = np.asarray(proto_embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D embeddings, got {arr.shape}")
    if protos.ndim != 2 or protos.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D proto_embs, got {protos.shape}")
    if arr.shape[1] != protos.shape[1]:
        raise ValueError(f"Embedding dim {arr.shape[1]} != proto_embs dim {protos.shape[1]}")
    w = _mil_attention_weights(mil_probs, temperature=temperature)
    if w.shape[0] != arr.shape[0]:
        raise ValueError(f"mil_probs length {w.shape[0]} != embeddings length {arr.shape[0]}")

    arr_norm = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    proto_norm = protos / np.maximum(np.linalg.norm(protos, axis=-1, keepdims=True), 1e-8)
    sim = arr_norm @ proto_norm.T  # (T, C)
    max_sim = sim.max(axis=0)
    attn_sim = (w[:, None] * sim).sum(axis=0)
    return np.concatenate([max_sim, attn_sim], axis=0).astype(np.float32)


def build_stec_text_prototypes(
    model_id: str,
    device: torch.device | str = "cpu",
    prompts_by_class: dict[str, list[str]] | None = None,
) -> np.ndarray:
    """Encode STEC_CLASS_PROMPTS once via SigLIPEmbedder -> (C, D) L2-normalized class prototypes."""
    from vad.embed.siglip import SigLIPEmbedder

    prompt_map = prompts_by_class or STEC_CLASS_PROMPTS
    embedder = SigLIPEmbedder(model_id=model_id, device=str(device), dtype="float32")
    proto_rows: list[np.ndarray] = []
    for cls_name in sorted(prompt_map.keys()):
        vecs = embedder.embed_texts(prompt_map[cls_name])  # (K, D)
        mean_vec = vecs.mean(axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_vec))
        proto_rows.append(mean_vec / max(norm, 1e-8))
    return np.stack(proto_rows, axis=0).astype(np.float32)


def load_vlm_predictions(jsonl_path: str | Path) -> dict[str, tuple[str, float]]:
    """Load Qwen3-VL clip class predictions JSONL -> {video_id: (event_type, confidence)}."""
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"VLM predictions file not found: {p}")
    out: dict[str, tuple[str, float]] = {}
    with open(p, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            vid = str(d.get("video_id", "")).strip()
            ev = str(d.get("event_type", "")).strip()
            conf = float(d.get("confidence", 0.0))
            if not vid or not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
                raise ValueError(f"Invalid VLM prediction at {p}:{line_no}")
            out[vid] = (ev, conf)
    return out


def load_external_labels(csv_path: str | Path) -> dict[str, str]:
    """Load external video_id -> canonical S-TEC event_type overrides from CSV (UTF-8-SIG).

    Validates canonical S-TEC class names and rejects empty IDs or conflicting duplicate rows.
    """
    valid_classes = set(STEC_CLASS_PROMPTS.keys())
    out: dict[str, str] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "video_id" not in reader.fieldnames or "event_type" not in reader.fieldnames:
            raise ValueError(f"External labels CSV must have columns 'video_id,event_type', got {reader.fieldnames}")
        for line_no, row in enumerate(reader, start=2):
            vid = (row.get("video_id") or "").strip()
            ev = (row.get("event_type") or "").strip()
            if not vid:
                raise ValueError(f"Empty video_id at line {line_no} in {csv_path}")
            if ev not in valid_classes:
                raise ValueError(f"Unknown event_type {ev!r} for video_id={vid!r} at line {line_no}")
            if vid in out and out[vid] != ev:
                raise ValueError(
                    f"Conflicting duplicate labels for video_id={vid!r}: {out[vid]!r} vs {ev!r} at line {line_no}"
                )
            out[vid] = ev
    return out


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


PROTO_NORM_MODES = ("raw", "sample_zscore", "train_zscore")


def predict_with_prototype_shrinkage(
    mlp_logits: np.ndarray,
    proto_sim: np.ndarray,
    train_counts: np.ndarray,
    low_shot_threshold: int = 5,
    proto_alpha: float = 0.7,
    proto_temp: float = 0.07,
    proto_norm: str = "raw",
    train_proto_sim: np.ndarray | None = None,
) -> np.ndarray:
    """Blend MLP softmax probabilities with temperature-scaled prototype scores for low-shot classes.

    Only classes with strictly fewer than ``low_shot_threshold`` training samples are shrunk
    toward their SigLIP 2 text prototype probability; high-support classes keep pure MLP scores.

    ``proto_norm`` controls prototype similarity normalization before ``softmax(sim / proto_temp)``:
      - ``"raw"``: raw cosine similarities (legacy default)
      - ``"sample_zscore"``: per-sample z-score across classes
      - ``"train_zscore"``: per-class z-score fit strictly on ``train_proto_sim`` (removes prompt bias)
    """
    logits = np.asarray(mlp_logits, dtype=np.float64)
    psim = np.asarray(proto_sim, dtype=np.float64)
    counts = np.asarray(train_counts, dtype=np.int64).reshape(-1)
    if logits.ndim != 2 or psim.shape != logits.shape:
        raise ValueError(f"Shape mismatch: mlp_logits={logits.shape}, proto_sim={psim.shape}")
    if counts.shape[0] != logits.shape[1]:
        raise ValueError(f"train_counts length {counts.shape[0]} != num_classes {logits.shape[1]}")
    if not (np.isfinite(logits).all() and np.isfinite(psim).all()):
        raise ValueError("mlp_logits and proto_sim must be finite")
    if low_shot_threshold < 0:
        raise ValueError(f"low_shot_threshold must be >= 0, got {low_shot_threshold}")
    if not (math.isfinite(proto_alpha) and 0.0 <= proto_alpha <= 1.0):
        raise ValueError(f"proto_alpha must be in [0, 1], got {proto_alpha}")
    if not (math.isfinite(proto_temp) and proto_temp > 0.0):
        raise ValueError(f"proto_temp must be > 0, got {proto_temp}")
    if proto_norm not in PROTO_NORM_MODES:
        raise ValueError(f"proto_norm must be one of {PROTO_NORM_MODES}, got {proto_norm!r}")

    if logits.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    low_mask = counts < low_shot_threshold
    if proto_alpha == 0.0 or not low_mask.any():
        return np.argmax(logits, axis=-1).astype(np.int64)

    if proto_norm == "sample_zscore":
        row_mean = psim.mean(axis=-1, keepdims=True)
        row_std = np.maximum(psim.std(axis=-1, keepdims=True), 1e-6)
        norm_psim = (psim - row_mean) / row_std
    elif proto_norm == "train_zscore":
        if train_proto_sim is None:
            raise ValueError("proto_norm='train_zscore' requires train_proto_sim")
        tps = np.asarray(train_proto_sim, dtype=np.float64)
        if tps.ndim != 2 or tps.shape[0] == 0 or tps.shape[1] != logits.shape[1]:
            raise ValueError(f"train_proto_sim shape {tps.shape} incompatible with num_classes={logits.shape[1]}")
        if not np.isfinite(tps).all():
            raise ValueError("train_proto_sim must be finite")
        col_mean = tps.mean(axis=0, keepdims=True)
        col_std = np.maximum(tps.std(axis=0, keepdims=True), 1e-6)
        norm_psim = (psim - col_mean) / col_std
    else:
        norm_psim = psim

    p_mlp = _softmax_rows(logits)
    p_proto = _softmax_rows(norm_psim / proto_temp)
    blended = p_mlp.copy()
    blended[:, low_mask] = (1.0 - proto_alpha) * p_mlp[:, low_mask] + proto_alpha * p_proto[:, low_mask]
    return np.argmax(blended, axis=-1).astype(np.int64)


def train_datastec_multiclass_head(
    features: np.ndarray,
    labels: list[str],
    val_ratio: float = 0.2,
    epochs: int = 80,
    lr: float = 1e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
    save_path: Path | None = None,
    motion_features: np.ndarray | None = None,
    groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Train a lightweight multi-class head on pooled Data_stec embeddings (trains in < 2 min)."""
    classes = sorted(set(labels))
    if len(classes) < 2:
        return {"trained": False, "reason": f"Need >= 2 classes, got {classes}"}

    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_all = np.array([cls_to_idx[c] for c in labels], dtype=np.int64)

    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    val_idx: list[int] = []
    group_split_used = groups is not None
    if groups is not None:
        if len(groups) != len(labels):
            raise ValueError(f"groups length {len(groups)} != {len(labels)} labels")
        group_to_idxs: dict[str, list[int]] = defaultdict(list)
        for sample_i, g_raw in enumerate(groups):
            group_to_idxs[str(g_raw)].append(sample_i)
        by_maj_cls: dict[int, list[str]] = defaultdict(list)
        for g in sorted(group_to_idxs.keys()):
            g_counts = np.bincount(y_all[group_to_idxs[g]], minlength=len(classes))
            by_maj_cls[int(np.argmax(g_counts))].append(g)
        for c_idx in range(len(classes)):
            g_list = list(by_maj_cls.get(c_idx, []))
            rng.shuffle(g_list)
            n_val_g = max(1, int(round(len(g_list) * val_ratio))) if len(g_list) >= 2 else 0
            for g in g_list[:n_val_g]:
                val_idx.extend(group_to_idxs[g])
            for g in g_list[n_val_g:]:
                train_idx.extend(group_to_idxs[g])
    else:
        for c_idx in range(len(classes)):
            idxs = np.where(y_all == c_idx)[0]
            rng.shuffle(idxs)
            n_val = max(1, int(round(len(idxs) * val_ratio))) if len(idxs) >= 2 else 0
            val_idx.extend(idxs[:n_val].tolist())
            train_idx.extend(idxs[n_val:].tolist())

    if not train_idx or not val_idx:
        return {"trained": False, "reason": "Insufficient samples for stratified train/val split"}

    torch.manual_seed(seed)
    dev = torch.device(device)
    x_tr_np = np.asarray(features[train_idx], dtype=np.float32)
    x_va_np = np.asarray(features[val_idx], dtype=np.float32)
    motion_mean: np.ndarray | None = None
    motion_std: np.ndarray | None = None
    if motion_features is not None:
        m_all = np.asarray(motion_features, dtype=np.float32)
        if m_all.ndim != 2 or m_all.shape[0] != len(labels):
            raise ValueError(f"motion_features shape {m_all.shape} incompatible with {len(labels)} labels")
        motion_mean = m_all[train_idx].mean(axis=0)
        motion_std = m_all[train_idx].std(axis=0) + 1e-6
        m_tr = (m_all[train_idx] - motion_mean) / motion_std
        m_va = (m_all[val_idx] - motion_mean) / motion_std
        x_tr_np = np.concatenate([x_tr_np, m_tr], axis=1).astype(np.float32)
        x_va_np = np.concatenate([x_va_np, m_va], axis=1).astype(np.float32)

    x_tr = torch.from_numpy(x_tr_np).to(dev)
    y_tr = torch.from_numpy(y_all[train_idx]).to(dev)
    x_va = torch.from_numpy(x_va_np).to(dev)
    y_va = torch.from_numpy(y_all[val_idx]).to(dev)

    feat_dim = int(x_tr_np.shape[1])
    head = DataStecMultiClassHead(feat_dim=feat_dim, num_classes=len(classes)).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    # Inverse-frequency class weights to prevent majority-class collapse on imbalanced Data_stec
    counts = np.bincount(y_all[train_idx], minlength=len(classes)).astype(np.float32)
    inv_w = len(train_idx) / (len(classes) * np.maximum(counts, 1.0))
    inv_w = np.clip(inv_w, 0.5, 10.0)
    loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(inv_w).to(dev))

    y_va_np = y_all[val_idx]
    best_score = -1.0
    best_acc = 0.0
    best_state = None
    best_preds = None
    for _ in range(epochs):
        head.train()
        opt.zero_grad(set_to_none=True)
        logits = head(x_tr)
        loss = loss_fn(logits, y_tr)
        loss.backward()
        opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            preds_np = head(x_va).argmax(dim=-1).cpu().numpy()
            acc = float((preds_np == y_va_np).mean())
            cur_f1s = []
            for c_idx in range(len(classes)):
                sup = int((y_va_np == c_idx).sum())
                if sup == 0:
                    continue
                tp = int(((preds_np == c_idx) & (y_va_np == c_idx)).sum())
                fp = int(((preds_np == c_idx) & (y_va_np != c_idx)).sum())
                fn = int(((preds_np != c_idx) & (y_va_np == c_idx)).sum())
                pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                cur_f1s.append((2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0)
            macro_f1 = float(np.mean(cur_f1s)) if cur_f1s else acc
            if macro_f1 > best_score or (macro_f1 == best_score and acc > best_acc):
                best_score = macro_f1
                best_acc = acc
                best_preds = preds_np
                best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    # Compute final per-class metrics on validation split
    assert best_preds is not None
    f1s: list[float] = []
    per_class: dict[str, dict[str, Any]] = {}
    for c_name, c_idx in cls_to_idx.items():
        tp = int(((best_preds == c_idx) & (y_va_np == c_idx)).sum())
        fp = int(((best_preds == c_idx) & (y_va_np != c_idx)).sum())
        fn = int(((best_preds != c_idx) & (y_va_np == c_idx)).sum())
        support = int((y_va_np == c_idx).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        per_class[c_name] = {"support": support, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    if save_path is not None and best_state is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_payload: dict[str, Any] = {"state_dict": best_state, "classes": classes, "feat_dim": feat_dim}
        if motion_mean is not None and motion_std is not None:
            ckpt_payload["motion_mean"] = motion_mean.tolist()
            ckpt_payload["motion_std"] = motion_std.tolist()
        torch.save(ckpt_payload, save_path)

    return {
        "trained": True,
        "group_split_used": group_split_used,
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "classes": classes,
        "val_accuracy": round(best_acc, 4),
        "val_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
        "checkpoint": str(save_path) if save_path is not None else None,
    }


def cross_validate_datastec_head(
    features: np.ndarray,
    labels: list[str],
    n_splits: int = 5,
    epochs: int = 80,
    lr: float = 1e-3,
    seed: int = 42,
    device: torch.device | str = "cpu",
    proto_sims: np.ndarray | None = None,
    proto_classes: list[str] | None = None,
    low_shot_threshold: int = 5,
    low_shot_proto_alpha: float = 0.0,
    proto_temp: float = 0.07,
    proto_norm: str = "raw",
    motion_features: np.ndarray | None = None,
    video_ids: Sequence[str] | None = None,
    vlm_preds: dict[str, tuple[str, float]] | None = None,
    vlm_fallback_conf: float = 0.70,
    pairwise_cache: dict[tuple[str, tuple[str, str]], tuple[str, float]] | None = None,
    pairwise_margin: float = 0.25,
    groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Stratified k-fold out-of-fold evaluation for DataStecMultiClassHead.

    Handles tiny classes (support < n_splits) by assigning each class's shuffled
    indices round-robin across folds and aggregating OOF predictions globally.
    """
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[0] != len(labels):
        raise ValueError(f"features shape {feats.shape} incompatible with {len(labels)} labels")

    classes = sorted(set(labels))
    if len(classes) < 2:
        return {
            "n_splits": int(n_splits),
            "n_evaluated": 0,
            "classes": classes,
            "oof_accuracy": 0.0,
            "oof_macro_f1": 0.0,
            "oof_per_class": {},
            "reason": f"Need >= 2 classes, got {classes}",
        }

    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_all = np.array([cls_to_idx[c] for c in labels], dtype=np.int64)
    n_samples = len(labels)
    m_all: np.ndarray | None = None
    if motion_features is not None:
        m_all = np.asarray(motion_features, dtype=np.float32)
        if m_all.ndim != 2 or m_all.shape[0] != n_samples:
            raise ValueError(f"motion_features shape {m_all.shape} incompatible with {n_samples} labels")
    feat_dim = int(feats.shape[1]) + (int(m_all.shape[1]) if m_all is not None else 0)

    aligned_proto_sims: np.ndarray | None = None
    if proto_sims is not None and low_shot_proto_alpha > 0.0:
        ps = np.asarray(proto_sims, dtype=np.float32)
        p_names = proto_classes if proto_classes is not None else classes
        if ps.ndim != 2 or ps.shape[0] != n_samples or ps.shape[1] != len(p_names):
            raise ValueError(
                f"proto_sims shape {ps.shape} incompatible with n_samples={n_samples}, proto_classes={len(p_names)}"
            )
        p_idx = {name: idx for idx, name in enumerate(p_names)}
        aligned_proto_sims = np.full((n_samples, len(classes)), -1.0, dtype=np.float32)
        for c_i, c_name in enumerate(classes):
            if c_name in p_idx:
                aligned_proto_sims[:, c_i] = ps[:, p_idx[c_name]]

    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    group_cv_used = groups is not None
    n_groups = 0
    single_group_classes: list[str] = []

    if groups is not None:
        if len(groups) != n_samples:
            raise ValueError(f"groups length {len(groups)} != {n_samples} labels")
        group_to_idxs: dict[str, list[int]] = defaultdict(list)
        cls_groups_seen: dict[int, set[str]] = defaultdict(set)
        for sample_i, g_raw in enumerate(groups):
            g = str(g_raw)
            group_to_idxs[g].append(sample_i)
            cls_groups_seen[int(y_all[sample_i])].add(g)
        n_groups = len(group_to_idxs)
        single_group_classes = sorted(
            classes[c_i] for c_i in range(len(classes)) if len(cls_groups_seen.get(c_i, set())) <= 1
        )
        # Stratify groups by their majority class and assign whole groups round-robin
        by_maj_cls: dict[int, list[str]] = defaultdict(list)
        for g in sorted(group_to_idxs.keys()):
            g_counts = np.bincount(y_all[group_to_idxs[g]], minlength=len(classes))
            maj_c = int(np.argmax(g_counts))
            by_maj_cls[maj_c].append(g)
        cursor = 0
        for c_idx in range(len(classes)):
            g_list = list(by_maj_cls.get(c_idx, []))
            rng.shuffle(g_list)
            for pos, g in enumerate(g_list):
                folds[(cursor + pos) % n_splits].extend(group_to_idxs[g])
            cursor = (cursor + len(g_list)) % n_splits
    else:
        cursor = 0
        for c_idx in range(len(classes)):
            idxs = np.where(y_all == c_idx)[0]
            rng.shuffle(idxs)
            for pos, sample_idx in enumerate(idxs):
                folds[(cursor + pos) % n_splits].append(int(sample_idx))
            cursor = (cursor + len(idxs)) % n_splits

    dev = torch.device(device)
    oof_preds = np.full(n_samples, -1, dtype=np.int64)
    evaluated_mask = np.zeros(n_samples, dtype=bool)

    for fold_id in range(n_splits):
        val_idx = folds[fold_id]
        if not val_idx:
            continue
        val_set = set(val_idx)
        tr_idx = [i for i in range(n_samples) if i not in val_set]
        if not tr_idx:
            continue

        torch.manual_seed(seed + fold_id)
        x_tr_np = feats[tr_idx]
        x_va_np = feats[val_idx]
        if m_all is not None:
            m_mean = m_all[tr_idx].mean(axis=0)
            m_std = m_all[tr_idx].std(axis=0) + 1e-6
            m_tr = (m_all[tr_idx] - m_mean) / m_std
            m_va = (m_all[val_idx] - m_mean) / m_std
            x_tr_np = np.concatenate([x_tr_np, m_tr], axis=1).astype(np.float32)
            x_va_np = np.concatenate([x_va_np, m_va], axis=1).astype(np.float32)
        x_tr = torch.from_numpy(x_tr_np).to(dev)
        y_tr = torch.from_numpy(y_all[tr_idx]).to(dev)
        x_va = torch.from_numpy(x_va_np).to(dev)

        head = DataStecMultiClassHead(feat_dim=feat_dim, num_classes=len(classes)).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

        counts = np.bincount(y_all[tr_idx], minlength=len(classes)).astype(np.float32)
        inv_w = len(tr_idx) / (len(classes) * np.maximum(counts, 1.0))
        inv_w = np.clip(inv_w, 0.5, 10.0)
        loss_fn = nn.CrossEntropyLoss(weight=torch.from_numpy(inv_w).to(dev))

        head.train()
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head(x_tr), y_tr)
            loss.backward()
            opt.step()
            sched.step()

        head.eval()
        with torch.no_grad():
            logits_np = head(x_va).cpu().numpy()
        if aligned_proto_sims is not None:
            preds_np = predict_with_prototype_shrinkage(
                logits_np,
                aligned_proto_sims[val_idx],
                train_counts=counts.astype(np.int64),
                low_shot_threshold=low_shot_threshold,
                proto_alpha=low_shot_proto_alpha,
                proto_temp=proto_temp,
                proto_norm=proto_norm,
                train_proto_sim=aligned_proto_sims[tr_idx] if proto_norm == "train_zscore" else None,
            )
        else:
            preds_np = np.argmax(logits_np, axis=-1)
        if vlm_preds is not None and video_ids is not None:
            for local_i, sample_i in enumerate(val_idx):
                vid = video_ids[sample_i]
                pred_pair = vlm_preds.get(vid)
                if pred_pair is None:
                    continue
                vlm_cls, vlm_conf = pred_pair
                if vlm_conf >= vlm_fallback_conf and vlm_cls in cls_to_idx:
                    vlm_c_idx = cls_to_idx[vlm_cls]
                    if counts[vlm_c_idx] < low_shot_threshold:
                        preds_np[local_i] = vlm_c_idx
        if pairwise_cache is not None and video_ids is not None:
            val_vids = [video_ids[i] for i in val_idx]
            preds_np = apply_pairwise_vlm_tiebreak(
                logits_np,
                classes,
                val_vids,
                pairwise_cache=pairwise_cache,
                margin=pairwise_margin,
                base_preds=preds_np,
            )
        oof_preds[val_idx] = preds_np
        evaluated_mask[val_idx] = True

    eval_idx = np.where(evaluated_mask)[0]
    y_eval = y_all[eval_idx]
    p_eval = oof_preds[eval_idx]
    oof_acc = float((p_eval == y_eval).mean()) if len(eval_idx) > 0 else 0.0

    f1s: list[float] = []
    oof_per_class: dict[str, dict[str, Any]] = {}
    for c_name, c_idx in cls_to_idx.items():
        tp = int(((p_eval == c_idx) & (y_eval == c_idx)).sum())
        fp = int(((p_eval == c_idx) & (y_eval != c_idx)).sum())
        fn = int(((p_eval != c_idx) & (y_eval == c_idx)).sum())
        support = int((y_eval == c_idx).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if support > 0:
            f1s.append(f1)
        oof_per_class[c_name] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    out_cv: dict[str, Any] = {
        "n_splits": int(n_splits),
        "n_evaluated": int(len(eval_idx)),
        "classes": classes,
        "group_cv_used": group_cv_used,
        "oof_accuracy": round(oof_acc, 4),
        "oof_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "oof_per_class": oof_per_class,
    }
    if group_cv_used:
        out_cv["n_groups"] = int(n_groups)
        out_cv["single_group_classes"] = single_group_classes
    return out_cv


def compute_normal_reference_scores(
    video_embs: Sequence[np.ndarray],
    is_anomalous: Sequence[bool],
    *,
    calib_frac: float = 0.25,
    top_k_frac: float = 0.125,
    seed: int = 42,
    mil_scores: Sequence[float] | None = None,
    mil_blend: float = 0.5,
    max_bank_frames: int = 4096,
) -> dict[str, Any]:
    """Leak-free training-free + normal-reference scoring for domain-shifted cameras.

    Reserves a deterministic ``calib_frac`` subset of ``Normal`` videos as a normal-reference
    frame bank (strictly excluded from evaluation), then scores every remaining video by top-k
    mean cosine distance ``(1 - max_sim)`` to the normal bank.
    """
    if not (isinstance(calib_frac, (int, float)) and math.isfinite(float(calib_frac)) and 0.0 < float(calib_frac) < 1.0):
        raise ValueError(f"calib_frac must be finite and in (0, 1), got {calib_frac}")
    if not (isinstance(mil_blend, (int, float)) and math.isfinite(float(mil_blend)) and 0.0 <= float(mil_blend) <= 1.0):
        raise ValueError(f"mil_blend must be finite and in [0, 1], got {mil_blend}")
    if len(video_embs) != len(is_anomalous):
        raise ValueError(f"video_embs length {len(video_embs)} != is_anomalous length {len(is_anomalous)}")
    if mil_scores is not None and len(mil_scores) != len(video_embs):
        raise ValueError(f"mil_scores length {len(mil_scores)} != video_embs length {len(video_embs)}")

    normal_idxs = [i for i, flag in enumerate(is_anomalous) if not flag]
    anom_idxs = [i for i, flag in enumerate(is_anomalous) if flag]
    if len(normal_idxs) < 2 or len(anom_idxs) == 0:
        return {
            "protocol": "training_free_normal_reference",
            "calibrated": False,
            "n_calib_normal": 0,
            "n_eval_normal": len(normal_idxs),
            "n_eval_anomalous": len(anom_idxs),
            "normref_video_auc": None,
            "blended_video_auc": None,
            "raw_mil_eval_auc": None,
            "reason": "Need >= 2 Normal videos and >= 1 Anomalous video for leak-free calibration split",
        }

    rng = np.random.default_rng(seed)
    perm_norm = list(normal_idxs)
    rng.shuffle(perm_norm)
    n_calib = max(1, min(len(perm_norm) - 1, int(round(len(perm_norm) * float(calib_frac)))))
    calib_set = set(perm_norm[:n_calib])
    eval_idxs = [i for i in range(len(video_embs)) if i not in calib_set]

    bank_parts: list[np.ndarray] = []
    for idx in sorted(calib_set):
        arr = np.asarray(video_embs[idx], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid calibration embeddings at index {idx}: shape={arr.shape}")
        u = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
        bank_parts.append(u)
    bank = np.concatenate(bank_parts, axis=0)
    if bank.shape[0] > max_bank_frames:
        sel = np.linspace(0, bank.shape[0] - 1, num=max_bank_frames, dtype=np.int64)
        bank = bank[sel]
    bank_t = bank.T

    normref_scores: list[float] = []
    eval_is_anom: list[bool] = []
    for idx in eval_idxs:
        arr = np.asarray(video_embs[idx], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid evaluation embeddings at index {idx}: shape={arr.shape}")
        u = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
        sims = u @ bank_t
        dists = 1.0 - sims.max(axis=1)
        k = max(1, int(round(len(dists) * top_k_frac)))
        normref_scores.append(float(np.sort(dists)[-k:].mean()))
        eval_is_anom.append(bool(is_anomalous[idx]))

    nr_auc_raw = roc_auc(normref_scores, eval_is_anom)
    nr_auc = None if math.isnan(nr_auc_raw) else round(float(nr_auc_raw), 4)

    raw_mil_eval_auc: float | None = None
    blended_auc: float | None = None
    if mil_scores is not None:
        eval_mil = np.asarray([float(mil_scores[i]) for i in eval_idxs], dtype=np.float64)
        eval_nr = np.asarray(normref_scores, dtype=np.float64)
        m_auc_raw = roc_auc(eval_mil, eval_is_anom)
        raw_mil_eval_auc = None if math.isnan(m_auc_raw) else round(float(m_auc_raw), 4)
        # Mid-rank normalization on eval_idxs (average rank per tie group -> order-invariant on ties)
        def _rank01(x: np.ndarray) -> np.ndarray:
            if x.size <= 1 or float(x.max() - x.min()) <= 1e-12:
                return np.full_like(x, 0.5, dtype=np.float64)
            order = np.argsort(x, kind="mergesort")
            ordered = x[order]
            mid_ranks = np.empty(ordered.size, dtype=np.float64)
            i = 0
            while i < ordered.size:
                j = i
                while j + 1 < ordered.size and ordered[j + 1] == ordered[i]:
                    j += 1
                mid_ranks[i : j + 1] = 0.5 * (i + j)
                i = j + 1
            out = np.empty_like(x, dtype=np.float64)
            out[order] = mid_ranks / float(ordered.size - 1)
            return out

        blend = (1.0 - float(mil_blend)) * _rank01(eval_nr) + float(mil_blend) * _rank01(eval_mil)
        b_auc_raw = roc_auc(blend, eval_is_anom)
        blended_auc = None if math.isnan(b_auc_raw) else round(float(b_auc_raw), 4)

    return {
        "protocol": "training_free_normal_reference",
        "calibrated": True,
        "calib_frac": float(calib_frac),
        "n_calib_normal": int(n_calib),
        "n_eval_normal": int(len(normal_idxs) - n_calib),
        "n_eval_anomalous": int(len(anom_idxs)),
        "bank_frames": int(bank.shape[0]),
        "normref_video_auc": nr_auc,
        "blended_video_auc": blended_auc,
        "raw_mil_eval_auc": raw_mil_eval_auc,
        "reason": None,
    }


def evaluate_datastec(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    model_id: str | None = None,
    sample_fps: float | None = None,
    debias_beta: float | None = None,
    top_k_frac: float = 0.125,
    threshold: float = 0.5,
    train_head: bool = False,
    head_out: Path | None = None,
    use_text_prototypes: bool = False,
    use_motion_features: bool = False,
    debias_video_bg: bool = False,
    debias_video_bg_beta: float = 0.7,
    dual_stream_bg: bool = False,
    triphase_pool: bool = False,
    pose_physics_dir: str | Path | None = None,
    rag_bridge_dir: str | Path | None = None,
    pairwise_vlm_cache_path: str | Path | None = None,
    pairwise_margin: float = 0.25,
    proto_embs: np.ndarray | None = None,
    cv_folds: int = 5,
    exclude_unknown: bool = False,
    external_labels_path: str | Path | None = None,
    vlm_fallback_preds_path: str | Path | None = None,
    vlm_fallback_conf: float = 0.70,
    low_shot_proto_alpha: float = 0.0,
    low_shot_threshold: int = 5,
    proto_temp: float = 0.07,
    proto_norm: str = "raw",
    deduplicate: bool = False,
    domain_filter: str | None = None,
    strict_guard_policy: bool = False,
    group_cv: bool = False,
    calibrate_normal_proto: bool = False,
    normal_calib_frac: float = 0.25,
    device: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run zero-shot TemporalMIL + S-TEC GraphRAG mapping on Data_stec, plus optional multi-class head."""
    t0 = time.time()
    if not (math.isfinite(low_shot_proto_alpha) and 0.0 <= low_shot_proto_alpha <= 1.0):
        raise ValueError(f"low_shot_proto_alpha must be in [0, 1], got {low_shot_proto_alpha}")
    if domain_filter is not None and domain_filter != "all" and domain_filter not in SOURCE_DOMAINS:
        raise ValueError(f"domain_filter must be None, 'all', or one of {SOURCE_DOMAINS}, got {domain_filter!r}")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ckpt_cfg = load_mil_checkpoint(checkpoint_path, device=dev)
    mid = model_id or str(ckpt_cfg.get("model_id", "google/siglip2-so400m-patch14-384"))
    fps = sample_fps if sample_fps is not None else float(ckpt_cfg.get("fps", 2.0))
    beta = debias_beta if debias_beta is not None else float(ckpt_cfg.get("debias_beta", 0.5))

    active_protos: np.ndarray | None = proto_embs
    if active_protos is None and use_text_prototypes:
        active_protos = build_stec_text_prototypes(model_id=mid, device=dev)
    if low_shot_proto_alpha > 0.0 and active_protos is None:
        raise ValueError("low_shot_proto_alpha > 0 requires use_text_prototypes=True or proto_embs")

    ext_labels = load_external_labels(external_labels_path) if external_labels_path is not None else {}
    vlm_preds = load_vlm_predictions(vlm_fallback_preds_path) if vlm_fallback_preds_path is not None else None
    pairwise_cache = load_pairwise_vlm_cache(pairwise_vlm_cache_path) if pairwise_vlm_cache_path is not None else None
    rag_bridge_store = MultimodalRAGStore.load(rag_bridge_dir) if rag_bridge_dir is not None else None
    proto_names = sorted(STEC_CLASS_PROMPTS.keys())

    grag = SurveillanceGraphRAG()
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        raw_rows = list(csv.DictReader(f))

    pre_records: list[dict[str, Any]] = []
    for r in raw_rows:
        vid = r["video_id"]
        raw_folder = r.get("split") or r.get("path", "")
        if vid in ext_labels:
            ev_label = ext_labels[vid]
            is_anom = ev_label != "Normal"
            lbl_source = "external_gt"
        else:
            ev_label, is_anom = map_datastec_folder_to_event(
                raw_folder, strict_guard_policy=strict_guard_policy
            )
            lbl_source = "unknown" if ev_label == "Unknown" else "folder"
        pre_records.append(
            {
                "video_id": vid,
                "path": r.get("path", ""),
                "split": raw_folder,
                "event_type": ev_label,
                "is_anom": is_anom,
                "label_source": lbl_source,
                "source_domain": classify_source_domain(vid, r.get("path", ""), raw_folder),
                "cv_group": extract_cv_group(vid, r.get("path", ""), raw_folder),
            }
        )

    n_duplicates_removed = 0
    n_label_conflicts = 0
    if deduplicate:
        pre_records, dropped_dupes = deduplicate_datastec_records(pre_records)
        n_duplicates_removed = len(dropped_dupes)
        n_label_conflicts = sum(1 for d in dropped_dupes if d["label_conflict"])

    if domain_filter is not None and domain_filter != "all":
        pre_records = [r for r in pre_records if r["source_domain"] == domain_filter]

    video_scores: list[float] = []
    video_is_anom: list[bool] = []
    per_category_scores: dict[str, list[float]] = defaultdict(list)
    pooled_feats: list[np.ndarray] = []
    motion_feats_list: list[np.ndarray] = []
    proto_attn_sims: list[np.ndarray] = []
    mapped_labels: list[str] = []
    evaluated_vids: list[str] = []
    evaluated_domains: list[str] = []
    evaluated_groups: list[str] = []
    evaluated_raw_embs: list[np.ndarray] = []
    unknown_folders: Counter[str] = Counter()
    external_labels_applied = 0
    flagged_count = 0
    skipped = 0

    for r in pre_records:
        vid = r["video_id"]
        if not has_cached(mid, vid, fps, cache_dir):
            skipped += 1
            continue
        embs = load_embeddings(mid, vid, fps, cache_dir).astype(np.float32)
        probs = score_embeddings_mil(model, embs, device=dev, debias_beta=beta, return_aligned=False)
        assert isinstance(probs, np.ndarray)
        k = max(1, int(round(len(probs) * top_k_frac)))
        vid_score = float(np.sort(probs)[-k:].mean())

        raw_folder = r["split"]
        ev_label = r["event_type"]
        is_anom = bool(r["is_anom"])
        if r["label_source"] == "external_gt":
            external_labels_applied += 1
        if ev_label == "Unknown":
            unknown_folders[raw_folder] += 1
        video_scores.append(vid_score)
        video_is_anom.append(is_anom)
        per_category_scores[ev_label].append(vid_score)
        if dual_stream_bg:
            raw_mean = embs.mean(axis=0).astype(np.float32)
            embs_deb = debias_video_embeddings(embs, beta=debias_video_bg_beta)
            feat_parts = [raw_mean, attention_pool_video_embedding(embs_deb, probs)]
            if triphase_pool:
                feat_parts.append(triphase_pool_video_embedding(embs_deb, probs))
            feat = np.concatenate(feat_parts, axis=0).astype(np.float32)
        else:
            embs_head = debias_video_embeddings(embs, beta=debias_video_bg_beta) if debias_video_bg else embs
            feat = attention_pool_video_embedding(embs_head, probs)
            if triphase_pool:
                feat = np.concatenate([feat, triphase_pool_video_embedding(embs_head, probs)], axis=0).astype(np.float32)
        if active_protos is not None:
            pfeat = compute_prototype_features(embs, probs, active_protos)
            feat = np.concatenate([feat, pfeat], axis=0).astype(np.float32)
            proto_attn_sims.append(pfeat[len(proto_names):])
        pooled_feats.append(feat)
        aux_parts: list[np.ndarray] = []
        if use_motion_features:
            aux_parts.append(compute_temporal_motion_features(embs, probs))
        if pose_physics_dir is not None:
            pvec = load_pose_physics(vid, pose_physics_dir)
            aux_parts.append(pvec if pvec is not None else np.zeros(POSE_PHYSICS_DIM, dtype=np.float32))
        if rag_bridge_store is not None:
            aux_parts.append(compute_rag_bridge_features(embs, probs, rag_bridge_store))
        if aux_parts:
            motion_feats_list.append(np.concatenate(aux_parts, axis=0).astype(np.float32))
        mapped_labels.append(ev_label)
        evaluated_vids.append(vid)
        evaluated_domains.append(r["source_domain"])
        evaluated_groups.append(r["cv_group"])
        if calibrate_normal_proto:
            evaluated_raw_embs.append(embs)
        if vid_score >= threshold:
            flagged_count += 1

    if not video_scores:
        raise RuntimeError(f"No cached Data_stec embeddings found for manifest={manifest_path}, model={mid}, fps={fps}")

    raw_auc_all = roc_auc(video_scores, video_is_anom)
    vid_auc_all = None if math.isnan(raw_auc_all) else round(float(raw_auc_all), 4)

    labelled_idx = [i for i, lbl in enumerate(mapped_labels) if lbl != "Unknown"]
    labelled_scores = [video_scores[i] for i in labelled_idx]
    labelled_is_anom = [video_is_anom[i] for i in labelled_idx]
    raw_auc_labelled = roc_auc(labelled_scores, labelled_is_anom) if labelled_scores else float("nan")
    vid_auc_labelled = None if math.isnan(raw_auc_labelled) else round(float(raw_auc_labelled), 4)

    if exclude_unknown:
        n_unknown_excluded = len(video_scores) - len(labelled_scores)
        n_anomalous_out = int(sum(labelled_is_anom))
        n_normal_out = int(len(labelled_is_anom) - n_anomalous_out)
        flagged_out = int(sum(s >= threshold for s in labelled_scores))
        vid_auc = vid_auc_labelled
    else:
        n_unknown_excluded = 0
        n_anomalous_out = int(sum(video_is_anom))
        n_normal_out = int(len(video_is_anom) - n_anomalous_out)
        flagged_out = flagged_count
        vid_auc = vid_auc_all

    category_summary = {}
    for cat, scs in sorted(per_category_scores.items()):
        has_sop = ("event", cat) in grag.graph or cat == "Normal"
        category_summary[cat] = {
            "count": len(scs),
            "mean_mil_score": round(float(np.mean(scs)), 4),
            "pct_above_threshold": round(float(np.mean([s >= threshold for s in scs])), 4),
            "graphrag_sop_mapped": has_sop,
        }

    domain_breakdown: dict[str, dict[str, Any]] = {}
    for dom in sorted(set(evaluated_domains)):
        dom_all = [i for i, d in enumerate(evaluated_domains) if d == dom]
        dom_eval = [i for i in dom_all if (not exclude_unknown or mapped_labels[i] != "Unknown")]
        d_norm_s = [video_scores[i] for i in dom_eval if not video_is_anom[i]]
        d_anom_s = [video_scores[i] for i in dom_eval if video_is_anom[i]]
        d_auc_raw = (
            roc_auc([video_scores[i] for i in dom_eval], [video_is_anom[i] for i in dom_eval])
            if (d_norm_s and d_anom_s)
            else float("nan")
        )
        domain_breakdown[dom] = {
            "n_total": len(dom_all),
            "n_labelled": sum(1 for i in dom_all if mapped_labels[i] != "Unknown"),
            "n_normal": len(d_norm_s),
            "n_anomalous": len(d_anom_s),
            "mean_mil_normal": round(float(np.mean(d_norm_s)), 4) if d_norm_s else None,
            "mean_mil_anomalous": round(float(np.mean(d_anom_s)), 4) if d_anom_s else None,
            "zero_shot_video_auc": None if math.isnan(d_auc_raw) else round(float(d_auc_raw), 4),
        }

    head_res = None
    if train_head:
        feat_mat = np.stack(pooled_feats, axis=0)
        motion_mat = np.stack(motion_feats_list, axis=0) if motion_feats_list else None
        proto_mat = np.stack(proto_attn_sims, axis=0) if proto_attn_sims else None
        head_labels = mapped_labels
        head_vids = evaluated_vids
        head_groups = evaluated_groups
        if exclude_unknown:
            keep_idx = [i for i, lbl in enumerate(mapped_labels) if lbl != "Unknown"]
            feat_mat = feat_mat[keep_idx]
            if motion_mat is not None:
                motion_mat = motion_mat[keep_idx]
            if proto_mat is not None:
                proto_mat = proto_mat[keep_idx]
            head_labels = [mapped_labels[i] for i in keep_idx]
            head_vids = [evaluated_vids[i] for i in keep_idx]
            head_groups = [evaluated_groups[i] for i in keep_idx]
        if len(head_labels) == 0:
            head_res = {"trained": False, "reason": "No labelled samples remaining after excluding Unknown"}
        else:
            head_res = train_datastec_multiclass_head(
                feat_mat, head_labels, seed=seed, device=dev, save_path=head_out,
                motion_features=motion_mat,
                groups=head_groups if group_cv else None,
            )
            if cv_folds >= 2:
                cv_res = cross_validate_datastec_head(
                    feat_mat,
                    head_labels,
                    n_splits=cv_folds,
                    seed=seed,
                    device=dev,
                    proto_sims=proto_mat,
                    proto_classes=proto_names if proto_mat is not None else None,
                    low_shot_threshold=low_shot_threshold,
                    low_shot_proto_alpha=low_shot_proto_alpha,
                    proto_temp=proto_temp,
                    proto_norm=proto_norm,
                    motion_features=motion_mat,
                    video_ids=head_vids,
                    vlm_preds=vlm_preds,
                    vlm_fallback_conf=vlm_fallback_conf,
                    pairwise_cache=pairwise_cache,
                    pairwise_margin=pairwise_margin,
                    groups=head_groups if group_cv else None,
                )
                head_res[f"cv_{cv_folds}fold"] = cv_res

    normref_res = None
    if calibrate_normal_proto:
        nr_idx = labelled_idx if exclude_unknown else list(range(len(video_scores)))
        normref_res = compute_normal_reference_scores(
            [evaluated_raw_embs[i] for i in nr_idx],
            [video_is_anom[i] for i in nr_idx],
            calib_frac=normal_calib_frac,
            top_k_frac=top_k_frac,
            seed=seed,
            mil_scores=[video_scores[i] for i in nr_idx],
        )

    return {
        "dataset": "Data_stec",
        "manifest": str(manifest_path),
        "checkpoint": str(checkpoint_path),
        "n_evaluated": len(video_scores),
        "n_skipped": skipped,
        "n_unknown_excluded": n_unknown_excluded,
        "n_anomalous": n_anomalous_out,
        "n_normal": n_normal_out,
        "deduplicate": bool(deduplicate),
        "n_duplicates_removed": int(n_duplicates_removed),
        "n_label_conflicts": int(n_label_conflicts),
        "domain_filter": domain_filter,
        "strict_guard_policy": bool(strict_guard_policy),
        "group_cv": bool(group_cv),
        "zero_shot_video_auc": vid_auc,
        "zero_shot_video_auc_labelled": vid_auc_labelled,
        "zero_shot_video_auc_all_incl_unknown": vid_auc_all,
        "domain_breakdown": domain_breakdown,
        "normal_reference_calibration": normref_res,
        "threshold": threshold,
        "use_text_prototypes": bool(active_protos is not None),
        "use_motion_features": bool(use_motion_features),
        "debias_video_bg": bool(debias_video_bg),
        "debias_video_bg_beta": float(debias_video_bg_beta),
        "exclude_unknown": bool(exclude_unknown),
        "external_labels_applied": external_labels_applied,
        "low_shot_proto_alpha": float(low_shot_proto_alpha),
        "proto_temp": float(proto_temp),
        "proto_norm": str(proto_norm),
        "flagged_above_threshold": flagged_out,
        "category_counts": dict(Counter(mapped_labels)),
        "unknown_folder_breakdown": dict(unknown_folders.most_common(50)),
        "category_summary": category_summary,
        "multiclass_head": head_res,
        "elapsed_s": round(time.time() - t0, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="manifests/datastec_videos.csv")
    p.add_argument("--checkpoint", default="checkpoints/temporal_mil_so400m.pt")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--model", default=None)
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--debias-beta", type=float, default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--train-head", action="store_true")
    p.add_argument("--use-text-prototypes", action="store_true")
    p.add_argument("--use-motion-features", action="store_true", help="Append fold-standardized 6-D temporal motion & stillness features")
    p.add_argument("--debias-video-bg", action="store_true", help="Subtract per-video background mean from embeddings before multiclass head pooling")
    p.add_argument("--debias-video-bg-beta", type=float, default=0.7, help="Background subtraction strength in [0, 1] for --debias-video-bg")
    p.add_argument("--dual-stream-bg", action="store_true", help="Keep raw mean + debiased attention-pooled descriptors (preserves static Sleeping while debiasing night Stealing/Unauth)")
    p.add_argument("--triphase-pool", action="store_true", help="Append Tri-Phase [e_pre, e_peak, e_post, e_post - e_pre] state-change descriptor")
    p.add_argument("--pose-physics-dir", default=None, help="Optional dir of cached 6-D pose physics .npy vectors")
    p.add_argument("--rag-bridge-dir", default=None, help="Optional UCF Vision-RAG FAISS KB dir for cross-dataset prototype bridge")
    p.add_argument("--pairwise-vlm-cache", default=None, help="Optional JSONL of pairwise GraphRAG VLM tie-breaks")
    p.add_argument("--pairwise-margin", type=float, default=0.25, help="Max MLP top1-top2 prob margin to trigger pairwise VLM tie-break")
    p.add_argument("--cv-folds", type=int, default=5, help="Stratified k-fold CV (0 disables CV)")
    p.add_argument(
        "--exclude-unknown",
        action="store_true",
        help="Exclude unlabelled Unknown videos from binary zero-shot AUC and multi-class head training/CV",
    )
    p.add_argument(
        "--external-labels",
        default=None,
        help="Optional CSV (video_id,event_type) overriding folder-derived labels (e.g. SmartHome Bench LLM)",
    )
    p.add_argument(
        "--vlm-fallback-preds",
        default=None,
        help="Optional Qwen3-VL JSONL predictions used as low-shot fallback (<5 train samples per fold)",
    )
    p.add_argument(
        "--vlm-fallback-conf",
        type=float,
        default=0.70,
        help="Minimum VLM confidence to trigger low-shot fallback override",
    )
    p.add_argument(
        "--low-shot-proto-alpha",
        type=float,
        default=0.0,
        help="Prototype shrinkage weight in [0, 1] for ultra-low-shot classes (<5 train samples per fold)",
    )
    p.add_argument(
        "--proto-temp",
        type=float,
        default=0.07,
        help="Softmax temperature for text-prototype similarity scaling",
    )
    p.add_argument(
        "--proto-norm",
        default="raw",
        choices=list(PROTO_NORM_MODES),
        help="Normalization applied to prototype similarities before softmax (raw, sample_zscore, train_zscore)",
    )
    p.add_argument(
        "--deduplicate",
        action="store_true",
        help="Deduplicate clips by canonical stem before AUC/CV (prefers external_gt > folder > unknown)",
    )
    p.add_argument(
        "--domain-filter",
        default=None,
        choices=["all", *SOURCE_DOMAINS],
        help="Restrict evaluation to a single physical camera/source domain",
    )
    p.add_argument(
        "--strict-guard-policy",
        action="store_true",
        help="Map guard policy violation folders (smoking/posture/motorbike) to Guard_Policy_Violation instead of Normal",
    )
    p.add_argument(
        "--group-cv",
        action="store_true",
        help="Group-aware stratified CV so staged consecutive slices never split across train and val",
    )
    p.add_argument(
        "--calibrate-normal-proto",
        action="store_true",
        help="Evaluate training-free + normal-reference AUC using a leak-free normal video bank",
    )
    p.add_argument(
        "--normal-calib-frac",
        type=float,
        default=0.25,
        help="Fraction of Normal videos reserved as the normal-reference bank (excluded from AUC)",
    )
    p.add_argument("--head-out", default="checkpoints/datastec_multiclass_head.pt")
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    res = evaluate_datastec(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        cache_dir=args.cache_dir,
        model_id=args.model,
        sample_fps=args.fps,
        debias_beta=args.debias_beta,
        threshold=args.threshold,
        train_head=args.train_head,
        head_out=Path(args.head_out) if args.train_head else None,
        use_text_prototypes=args.use_text_prototypes,
        use_motion_features=args.use_motion_features,
        debias_video_bg=args.debias_video_bg,
        debias_video_bg_beta=args.debias_video_bg_beta,
        dual_stream_bg=args.dual_stream_bg,
        triphase_pool=args.triphase_pool,
        pose_physics_dir=args.pose_physics_dir,
        rag_bridge_dir=args.rag_bridge_dir,
        pairwise_vlm_cache_path=args.pairwise_vlm_cache,
        pairwise_margin=args.pairwise_margin,
        cv_folds=args.cv_folds,
        exclude_unknown=args.exclude_unknown,
        external_labels_path=args.external_labels,
        vlm_fallback_preds_path=args.vlm_fallback_preds,
        vlm_fallback_conf=args.vlm_fallback_conf,
        low_shot_proto_alpha=args.low_shot_proto_alpha,
        proto_temp=args.proto_temp,
        proto_norm=args.proto_norm,
        deduplicate=args.deduplicate,
        domain_filter=args.domain_filter,
        strict_guard_policy=args.strict_guard_policy,
        group_cv=args.group_cv,
        calibrate_normal_proto=args.calibrate_normal_proto,
        normal_calib_frac=args.normal_calib_frac,
        device=args.device,
        seed=args.seed,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, out_path)
    print(
        f"Data_stec D1: evaluated={res['n_evaluated']} (skipped={res['n_skipped']}) | "
        f"zero_shot_video_auc={res['zero_shot_video_auc']} | "
        f"head={res['multiclass_head']['val_accuracy'] if res['multiclass_head'] and res['multiclass_head'].get('trained') else 'off'} -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
