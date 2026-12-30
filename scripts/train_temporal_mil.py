# -*- coding: utf-8 -*-
"""Train Lightweight Temporal MIL Head (Phase 2.1 / Joint UCF+XD) on cached SigLIP 2 embeddings.

Usage:
    python scripts/train_temporal_mil.py \
        --model google/siglip2-so400m-patch14-384 --fps 2 \
        --train-manifest manifests/ucf_train_kb.csv,manifests/xd_train_kb.csv \
        --val-manifest manifests/ucf_val_tune.csv \
        --extra-val-manifest manifests/xd_val_tune.csv \
        --balance-datasets --multiscale --text-align-weight 0.2 \
        --out checkpoints/temporal_mil_joint_so400m.pt
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.datasets.xd_violence import (  # noqa: E402
    UNIFIED_CLASS_TO_IDX,
    UNIFIED_CLASSES,
    is_xd_normal,
    parse_xd_filename_labels,
)
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.eval.metrics import average_precision, roc_auc  # noqa: E402
from vad.models.temporal_mil import (  # noqa: E402
    TemporalMILModel,
    align_aux_sequence,
    class_balanced_pseudo_distill_loss,
    fit_aux_standardization_stats,
    infer_feature_dir_dim,
    load_aligned_aux_features,
    load_aligned_person_features,
    mil_bce_loss,
    moe_load_balance_loss,
    multilabel_mil_align_text_loss,
    multiscale_mil_bce_loss,
    pseudo_label_distill_loss,
    semantic_moe_routing_loss,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOP_YAML = ROOT / "configs" / "graphrag_sop.yaml"
UCF_CLASSES = UNIFIED_CLASSES[:14]
UCF_CLASS_TO_IDX = {c: i for i, c in enumerate(UCF_CLASSES)}

_FALLBACK_SOP_PROMPTS: dict[str, str] = {
    "Normal": "a normal everyday surveillance scene with routine walking, traffic, or shopping and no criminal or dangerous incident",
    "Riot": "surveillance footage of riot: chaotic crowd throwing objects, clashing with police, burning barricades, or violent mob disturbance",
}


def build_sop_class_prompts(
    classes: Sequence[str],
    sop_yaml_path: str | Path = DEFAULT_SOP_YAML,
) -> list[str]:
    """Build behavior-rich A-Branch text prompts from configs/graphrag_sop.yaml (training only)."""
    sop_path = Path(sop_yaml_path)
    events: dict[str, dict] = {}
    if sop_path.exists():
        with open(sop_path, encoding="utf-8-sig") as f:
            sop = yaml.safe_load(f) or {}
        events = sop.get("events") or {}

    prompts: list[str] = []
    for cls_name in classes:
        if cls_name == "Normal":
            prompts.append(_FALLBACK_SOP_PROMPTS["Normal"])
            continue
        ev = events.get(cls_name)
        if isinstance(ev, dict):
            cues = [
                str(c).replace("_", " ").strip()
                for c in (ev.get("visual_cues") or [])
                if str(c).strip()
            ]
            diff = ""
            confused = ev.get("confused_with") or []
            if confused and isinstance(confused[0], dict):
                diff = str(confused[0].get("differentiator") or "").strip()
            cue_text = ", ".join(cues) if cues else cls_name.replace("_", " ").lower()
            prompt = f"surveillance footage of {cls_name.lower()}: {cue_text}"
            if diff:
                prompt = f"{prompt}. {diff}"
            prompts.append(prompt)
        elif cls_name in _FALLBACK_SOP_PROMPTS:
            prompts.append(_FALLBACK_SOP_PROMPTS[cls_name])
        else:
            prompts.append(
                f"surveillance footage showing a {cls_name.replace('_', ' ').lower()} security anomaly incident"
            )
    return prompts


def _is_normal_video(video_id: str, path: str, dataset: str = "ucf_crime") -> bool:
    if dataset == "xd_violence":
        return is_xd_normal(video_id)
    return "Normal" in video_id or "Normal" in Path(path).parts


def _infer_class_multihot(row: dict[str, str]) -> np.ndarray:
    vec = np.zeros(len(UNIFIED_CLASSES), dtype=np.float32)
    vid = row["video_id"]
    path = row.get("path", "")
    dataset = row.get("dataset", "ucf_crime") or "ucf_crime"
    if dataset == "xd_violence":
        raw_labels = (row.get("labels") or "").strip()
        names = [x.strip() for x in raw_labels.split("|") if x.strip()] if raw_labels else list(parse_xd_filename_labels(vid))
        for name in names:
            idx = UNIFIED_CLASS_TO_IDX.get(name, -1)
            if idx >= 0:
                vec[idx] = 1.0
        return vec

    if _is_normal_video(vid, path, dataset):
        vec[0] = 1.0
        return vec
    m = re.match(r"^([A-Za-z]+)", vid)
    if m:
        idx = UNIFIED_CLASS_TO_IDX.get(m.group(1), -1)
        if idx >= 0:
            vec[idx] = 1.0
    return vec


def _scene_debias(embs: np.ndarray, beta: float) -> np.ndarray:
    if beta <= 0.0 or len(embs) == 0:
        return embs
    med = np.median(embs, axis=0, keepdims=True)
    out = embs - beta * med
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-8)


def _parse_dataset_weights(spec: str | None) -> dict[str, float] | None:
    if not spec:
        return None
    out: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Expected dataset=weight, got {part!r}")
        k, v = part.split("=", 1)
        w = float(v)
        if w <= 0.0:
            raise ValueError(f"Dataset weight must be > 0, got {part!r}")
        out[k.strip()] = w
    return out or None


def build_dataset_sampler(
    datasets: Sequence[str],
    dataset_weights: dict[str, float] | None = None,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Create a deterministic WeightedRandomSampler balancing datasets (50/50 by default)."""
    if not datasets:
        raise ValueError("Cannot build sampler for empty dataset list")
    counts = Counter(datasets)
    unique_ds = sorted(counts.keys())
    if dataset_weights:
        target_share = {d: float(dataset_weights.get(d, 1.0)) for d in unique_ds}
    else:
        target_share = {d: 1.0 / len(unique_ds) for d in unique_ds}
    sample_weights = [target_share[d] / counts[d] for d in datasets]
    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(datasets),
        replacement=True,
        generator=gen,
    )


def build_class_balanced_sampler(
    datasets: Sequence[str],
    multihots: Sequence[np.ndarray],
    dataset_weights: dict[str, float] | None = None,
    class_power: float = 0.5,
    normal_share: float = 0.5,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Inverse-power per-class sampler inside each dataset, preserving dataset & Normal shares.

    Within each dataset, Normal videos (only class index 0 active) keep `normal_share` (default 50%)
    of that dataset's probability mass, and abnormal videos share the remaining `1 - normal_share`
    weighted by inverse-power class frequency. Prevents Normal starvation and FA/hr inflation.
    """
    if not datasets:
        raise ValueError("Cannot build sampler for empty dataset list")
    if len(datasets) != len(multihots):
        raise ValueError(f"Length mismatch: datasets={len(datasets)} vs multihots={len(multihots)}")
    if not np.isfinite(class_power) or class_power < 0.0:
        raise ValueError(f"class_power must be finite and >= 0, got {class_power}")
    if not (0.0 < normal_share < 1.0):
        raise ValueError(f"normal_share must be in (0, 1), got {normal_share}")

    unique_ds = sorted(set(datasets))
    if dataset_weights:
        raw_share = {d: float(dataset_weights.get(d, 1.0)) for d in unique_ds}
        share_sum = sum(raw_share.values())
        target_share = {d: v / share_sum for d, v in raw_share.items()}
    else:
        target_share = {d: 1.0 / len(unique_ds) for d in unique_ds}

    ds_cls_counts: dict[tuple[str, int], int] = Counter()
    is_normal_item = np.zeros(len(datasets), dtype=bool)
    for i, (d, mh) in enumerate(zip(datasets, multihots)):
        active = np.flatnonzero(np.asarray(mh) > 0.0)
        abn_active = [int(c) for c in active if int(c) != 0]
        if not abn_active and (len(active) == 1 and int(active[0]) == 0):
            is_normal_item[i] = True
        else:
            for c in abn_active:
                ds_cls_counts[(d, c)] += 1

    raw_weights = np.zeros(len(datasets), dtype=np.float64)
    for i, (d, mh) in enumerate(zip(datasets, multihots)):
        if is_normal_item[i]:
            raw_weights[i] = 1.0
            continue
        abn_active = [int(c) for c in np.flatnonzero(np.asarray(mh) > 0.0) if int(c) != 0]
        if not abn_active or class_power == 0.0:
            raw_weights[i] = 1.0
        else:
            # Multi-label abnormal videos take the rarest active abnormal class's weight
            raw_weights[i] = max(float(ds_cls_counts[(d, c)]) ** (-class_power) for c in abn_active)

    # Normalize Normal and Abnormal pools separately inside each dataset
    norm_mass: dict[str, float] = {d: 0.0 for d in unique_ds}
    abn_mass: dict[str, float] = {d: 0.0 for d in unique_ds}
    for i, (d, w) in enumerate(zip(datasets, raw_weights)):
        if is_normal_item[i]:
            norm_mass[d] += float(w)
        else:
            abn_mass[d] += float(w)

    sample_weights: list[float] = []
    for i, (d, w) in enumerate(zip(datasets, raw_weights)):
        has_norm = norm_mass[d] > 0.0
        has_abn = abn_mass[d] > 0.0
        if has_norm and has_abn:
            if is_normal_item[i]:
                sample_weights.append(target_share[d] * normal_share * (float(w) / norm_mass[d]))
            else:
                sample_weights.append(target_share[d] * (1.0 - normal_share) * (float(w) / abn_mass[d]))
        else:
            total_m = norm_mass[d] + abn_mass[d]
            sample_weights.append(target_share[d] * (float(w) / max(total_m, 1e-12)))

    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(datasets),
        replacement=True,
        generator=gen,
    )


class CachedVideoDataset(Dataset):
    """Loads cached fp16 embeddings for one or more manifests, sampling up to max_len snippets."""

    def __init__(
        self,
        manifest_paths: Path | Sequence[Path],
        model_id: str,
        fps: float,
        cache_dir: Path,
        max_len: int = 256,
        debias_beta: float = 0.0,
        xd_debias_beta: float | None = None,
        training: bool = True,
        pseudo_label_dir: Path | None = None,
        crop_mode: str = "uniform",
        aux_dirs: Sequence[Path] | None = None,
        aux_dims: Sequence[int] | None = None,
        aux_mean: np.ndarray | None = None,
        aux_std: np.ndarray | None = None,
        person_crop_dir: Path | None = None,
        person_crop_dim: int = 0,
    ):
        if crop_mode not in ("uniform", "pseudo_peak"):
            raise ValueError(f"crop_mode must be 'uniform' or 'pseudo_peak', got {crop_mode!r}")
        self.model_id = model_id
        self.fps = fps
        self.cache_dir = cache_dir
        self.max_len = max_len
        self.debias_beta = debias_beta
        self.xd_debias_beta = debias_beta if xd_debias_beta is None else xd_debias_beta
        self.training = training
        self.pseudo_label_dir = Path(pseudo_label_dir) if pseudo_label_dir is not None else None
        self.crop_mode = crop_mode
        self.aux_dirs = [Path(d) for d in (aux_dirs or ())]
        self.aux_dims = [int(c) for c in (aux_dims or ())]
        self.aux_mean = np.asarray(aux_mean, dtype=np.float32) if aux_mean is not None else None
        self.aux_std = np.asarray(aux_std, dtype=np.float32) if aux_std is not None else None
        self.person_crop_dir = Path(person_crop_dir) if person_crop_dir is not None else None
        self.person_crop_dim = int(person_crop_dim)
        self.items: list[tuple[str, float, np.ndarray, str]] = []

        paths = [manifest_paths] if isinstance(manifest_paths, (str, Path)) else list(manifest_paths)
        for mpath in paths:
            with open(mpath, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    vid = row["video_id"]
                    dataset = (row.get("dataset") or "ucf_crime").strip()
                    if has_cached(model_id, vid, fps, cache_dir):
                        label = 0.0 if _is_normal_video(vid, row.get("path", ""), dataset) else 1.0
                        multihot = _infer_class_multihot(row)
                        self.items.append((vid, label, multihot, dataset))

        if not self.items:
            raise RuntimeError(
                f"No cached embeddings found for manifests={paths}, model={model_id}, fps={fps}"
            )

    @property
    def datasets(self) -> list[str]:
        return [it[3] for it in self.items]

    @property
    def multihots(self) -> list[np.ndarray]:
        return [it[2] for it in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, torch.Tensor, str, str, torch.Tensor, bool]:
        vid, label, multihot, dataset = self.items[idx]
        embs = load_embeddings(self.model_id, vid, self.fps, self.cache_dir).astype(np.float32)
        beta = self.xd_debias_beta if dataset == "xd_violence" else self.debias_beta
        if beta > 0.0:
            embs = _scene_debias(embs, beta)

        n = len(embs)
        has_pseudo = False
        pseudo_arr = np.full(n, 0.5, dtype=np.float32)
        if self.pseudo_label_dir is not None:
            p_file = self.pseudo_label_dir / f"{vid}.npy"
            if p_file.is_file():
                loaded = np.load(p_file).astype(np.float32)
                if loaded.ndim == 1 and len(loaded) == n and np.isfinite(loaded).all():
                    pseudo_arr = np.clip(loaded, 0.0, 1.0)
                    has_pseudo = True

        aux_arr: np.ndarray | None = None
        if self.aux_dirs:
            aux_arr = load_aligned_aux_features(
                vid, n, self.aux_dirs, self.aux_dims, aux_mean=self.aux_mean, aux_std=self.aux_std
            )
        person_arr: np.ndarray | None = None
        if self.person_crop_dir is not None and self.person_crop_dim > 0:
            person_arr = load_aligned_person_features(vid, n, self.person_crop_dir, self.person_crop_dim)

        if n > self.max_len:
            if self.training:
                if self.crop_mode == "pseudo_peak":
                    peak_idxs = np.flatnonzero(pseudo_arr >= 0.7) if has_pseudo else np.empty(0, dtype=int)
                    contiguous_crop = False
                    if peak_idxs.size > 0 and np.random.random() < 0.75:
                        anchor = int(np.random.choice(peak_idxs))
                        jitter = int(np.random.randint(-self.max_len // 4, self.max_len // 4 + 1))
                        start = max(0, min(n - self.max_len, anchor - self.max_len // 2 + jitter))
                        sel = np.arange(start, start + self.max_len, dtype=int)
                        contiguous_crop = True
                    elif np.random.random() < 0.5 or peak_idxs.size > 0:
                        start = int(np.random.randint(0, n - self.max_len + 1))
                        sel = np.arange(start, start + self.max_len, dtype=int)
                        contiguous_crop = True
                    else:
                        bins = np.linspace(0, n, self.max_len + 1, dtype=int)
                        sel = [
                            np.random.randint(bins[i], max(bins[i] + 1, bins[i + 1]))
                            for i in range(self.max_len)
                        ]
                    if contiguous_crop and has_pseudo and label > 0.5 and not bool((pseudo_arr[sel] >= 0.5).any()):
                        label = 0.0
                else:
                    bins = np.linspace(0, n, self.max_len + 1, dtype=int)
                    sel = [
                        np.random.randint(bins[i], max(bins[i] + 1, bins[i + 1]))
                        for i in range(self.max_len)
                    ]
                embs = embs[sel]
                pseudo_arr = pseudo_arr[sel]
                if aux_arr is not None:
                    aux_arr = aux_arr[sel]
                if person_arr is not None:
                    person_arr = person_arr[sel]
            else:
                sel = np.linspace(0, n - 1, self.max_len, dtype=int)
                embs = embs[sel]
                pseudo_arr = pseudo_arr[sel]
                if aux_arr is not None:
                    aux_arr = aux_arr[sel]
                if person_arr is not None:
                    person_arr = person_arr[sel]

        base_item = (
            torch.from_numpy(embs),
            label,
            torch.from_numpy(multihot),
            vid,
            dataset,
            torch.from_numpy(pseudo_arr),
            has_pseudo,
        )
        if not self.aux_dirs and self.person_crop_dir is None:
            return base_item
        return (
            *base_item,
            torch.from_numpy(aux_arr) if aux_arr is not None else None,
            torch.from_numpy(person_arr) if person_arr is not None else None,
        )


def collate_padded(batch):
    has_multistream_cols = len(batch[0]) >= 9
    has_pseudo_cols = len(batch[0]) >= 7
    if has_multistream_cols:
        seqs, labels, multihots, vids, datasets, pseudo_seqs, has_pseudos, aux_seqs, person_seqs = zip(*batch)
    elif has_pseudo_cols:
        seqs, labels, multihots, vids, datasets, pseudo_seqs, has_pseudos = zip(*batch)
        aux_seqs = None
        person_seqs = None
    else:
        seqs, labels, multihots, vids, datasets = zip(*batch)
        pseudo_seqs = None
        has_pseudos = None
        aux_seqs = None
        person_seqs = None

    max_t = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    x = torch.zeros(len(seqs), max_t, dim, dtype=torch.float32)
    mask = torch.zeros(len(seqs), max_t, dtype=torch.bool)
    pseudo_y = torch.full((len(seqs), max_t), 0.5, dtype=torch.float32)
    pseudo_mask = torch.zeros(len(seqs), max_t, dtype=torch.bool)

    aux_t: torch.Tensor | None = None
    if aux_seqs is not None and aux_seqs[0] is not None:
        aux_t = torch.zeros(len(seqs), max_t, aux_seqs[0].shape[1], dtype=torch.float32)
    person_t: torch.Tensor | None = None
    if person_seqs is not None and person_seqs[0] is not None:
        person_t = torch.zeros(len(seqs), max_t, person_seqs[0].shape[1], dtype=torch.float32)

    for i, s in enumerate(seqs):
        t = s.shape[0]
        x[i, :t] = s
        mask[i, :t] = True
        if has_pseudo_cols and has_pseudos is not None and has_pseudos[i]:
            pseudo_y[i, :t] = pseudo_seqs[i]
            pseudo_mask[i, :t] = True
        if aux_t is not None and aux_seqs is not None and aux_seqs[i] is not None:
            aux_t[i, :t] = aux_seqs[i]
        if person_t is not None and person_seqs is not None and person_seqs[i] is not None:
            person_t[i, :t] = person_seqs[i]

    base_out = (
        x,
        mask,
        torch.tensor(labels, dtype=torch.float32),
        torch.stack(multihots, dim=0),
        list(vids),
        list(datasets),
        pseudo_y,
        pseudo_mask,
    )
    if not has_multistream_cols:
        return base_out
    return (*base_out, aux_t, person_t)


_OPTIONAL_WARMSTART_PREFIXES = (
    "delta_proj.",
    "delta_gate",
    "bg_proj.",
    "bg_gate",
    "accel_proj.",
    "accel_gate",
    "normal_memory",
    "mem_proj.",
    "mem_gate",
    "domain_gamma.",
    "domain_beta.",
    "aux_proj.",
    "aux_gate",
    "person_proj.",
    "person_gate",
)


def load_init_checkpoint_weights(model: TemporalMILModel, ckpt: dict) -> None:
    """Warm-start weights from a checkpoint, allowing newly enabled optional modules only.

    Raises RuntimeError if unexpected keys exist (which would silently drop trained modules)
    or if any core trunk/head parameter is missing.
    """
    res = model.load_state_dict(ckpt["state_dict"], strict=False)
    if res.unexpected_keys:
        raise RuntimeError(
            f"Refusing warm-start: checkpoint has unexpected keys that would be dropped: {res.unexpected_keys}"
        )
    disallowed_missing = [
        k for k in res.missing_keys
        if not any(k == p or k.startswith(p) for p in _OPTIONAL_WARMSTART_PREFIXES)
    ]
    if disallowed_missing:
        raise RuntimeError(f"Refusing warm-start: missing required keys: {disallowed_missing}")


@torch.no_grad()
def eval_video_metric(
    model: TemporalMILModel,
    loader: DataLoader,
    device: torch.device,
    top_k_frac: float,
    metric: str = "auc",
    domain_to_idx: dict[str, int] | None = None,
) -> float:
    model.eval()
    scores, labels = [], []
    for batch in loader:
        x, mask, y, _, _, ds_batch = batch[:6]
        aux_feats = batch[8] if len(batch) > 8 else None
        person_feats = batch[9] if len(batch) > 9 else None
        x, mask = x.to(device), mask.to(device)
        if aux_feats is not None:
            aux_feats = aux_feats.to(device)
        if person_feats is not None:
            person_feats = person_feats.to(device)
        dom_ids = None
        if getattr(model, "num_domains", 0) > 0:
            dom_map = domain_to_idx or {}
            dom_ids = torch.tensor(
                [int(dom_map.get(d, 0)) for d in ds_batch],
                dtype=torch.long,
                device=device,
            )
        logits, _ = model(x, mask=mask, domain_ids=dom_ids, aux_feats=aux_feats, person_feats=person_feats)
        probs = torch.sigmoid(logits)
        for i in range(x.shape[0]):
            pi = probs[i, mask[i]]
            k = max(1, int(round(pi.numel() * top_k_frac)))
            topk_mean = torch.topk(pi, k=k).values.mean().item()
            scores.append(topk_mean)
            labels.append(float(y[i].item()))
    bool_labels = [y > 0.5 for y in labels]
    if metric == "ap":
        return float(average_precision(scores, bool_labels))
    return float(roc_auc(scores, bool_labels))


def eval_video_auc(model: TemporalMILModel, loader: DataLoader, device: torch.device, top_k_frac: float) -> float:
    return eval_video_metric(model, loader, device, top_k_frac, metric="auc")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument(
        "--train-manifest",
        default="manifests/ucf_train_kb.csv",
        help="Single manifest or comma-separated list of manifests",
    )
    p.add_argument("--val-manifest", default="manifests/ucf_val_tune.csv")
    p.add_argument("--extra-val-manifest", default=None, help="Optional secondary val manifest (e.g. xd_val_tune.csv)")
    p.add_argument("--out", default="checkpoints/temporal_mil_so400m.pt")
    p.add_argument("--init-checkpoint", default=None, help="Optional checkpoint to warm-start from (Stage-2 replay)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--top-k-frac", type=float, default=0.125)
    p.add_argument("--debias-beta", type=float, default=0.0)
    p.add_argument("--xd-debias-beta", type=float, default=0.0, help="Scene-debias beta for xd_violence videos")
    p.add_argument("--balance-datasets", action="store_true", help="50/50 dataset-balanced sampling across manifests")
    p.add_argument("--dataset-weights", default=None, help="Custom sampling weights e.g. ucf_crime=0.8,xd_violence=0.2")
    p.add_argument("--balance-classes", action="store_true", help="Inverse-power per-class balanced sampling within each dataset")
    p.add_argument("--class-balance-power", type=float, default=0.5, help="Exponent for inverse-frequency class weights (0.5 = sqrt)")
    p.add_argument("--use-motion-delta", action="store_true", help="Fuse first-order temporal feature deltas (e_t - e_{t-1})")
    p.add_argument("--use-bg-delta", action="store_true", help="Fuse masked video-background deviation (e_t - mean(e))")
    p.add_argument("--use-accel-delta", action="store_true", help="Fuse second-order temporal acceleration (e_{t+1} - 2e_t + e_{t-1})")
    p.add_argument("--num-normal-memory", type=int, default=0, help="UR-DMU learned normal memory bank slots (0 = off)")
    p.add_argument("--normal-memory-weight", type=float, default=0.1, help="Weight for normal memory loss when --num-normal-memory > 0")
    p.add_argument("--domain-film", action="store_true", help="Enable dataset-conditional FiLM modulation before C-head")
    p.add_argument("--multiscale", action="store_true", help="Use multi-scale Top-K MIL BCE")
    p.add_argument("--top-k-fracs", default="0.03,0.0625,0.125,0.25", help="Comma-separated top-k fractions when --multiscale is set")
    p.add_argument("--num-experts", type=int, default=1, help="Number of MoE experts in C-Branch (1 = single head)")
    p.add_argument("--moe-balance-weight", type=float, default=0.05, help="Switch load-balancing loss weight when --num-experts > 1")
    p.add_argument("--semantic-moe-weight", type=float, default=0.0, help="Weak 4-regime semantic MoE routing weight (training only)")
    p.add_argument("--text-align-weight", type=float, default=0.0, help="A-Branch MIL-Align contrastive weight")
    p.add_argument("--sop-text-prompts", action="store_true", help="Anchor A-Branch text prototypes to SOP behavioral cues (training only)")
    p.add_argument("--sop-yaml", default=str(DEFAULT_SOP_YAML), help="Path to graphrag_sop.yaml for --sop-text-prompts")
    p.add_argument("--pseudo-label-dir", default=None, help="Optional dir of <video_id>.npy VLM temporal pseudo-labels (train_kb only)")
    p.add_argument("--pseudo-weight", type=float, default=0.5, help="Weight for confidence-masked VLM pseudo-label distillation loss")
    p.add_argument("--pseudo-conf-margin", type=float, default=0.2, help="Confidence margin |y - 0.5| >= margin for pseudo-label supervision")
    p.add_argument("--pseudo-class-balance", action="store_true", help="Apply inverse-sqrt per-class weights to pseudo-label distillation loss")
    p.add_argument("--crop-mode", choices=("uniform", "pseudo_peak"), default="uniform", help="Long-video sampling mode during training")
    p.add_argument(
        "--aux-feature-dirs",
        default=None,
        help="Optional comma-separated dirs of 2-D (T, C) auxiliary feature .npy caches (fast_kinematics, person_kin, audio_cues)",
    )
    p.add_argument(
        "--person-crop-dir",
        default=None,
        help="Optional dir of 2-D (T, D) person-crop embedding .npy caches",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_manifests = [Path(s.strip()) for s in args.train_manifest.split(",") if s.strip()]
    aux_dirs = [Path(s.strip()) for s in (args.aux_feature_dirs or "").split(",") if s.strip()]
    person_crop_dir = Path(args.person_crop_dir) if args.person_crop_dir else None

    train_ds = CachedVideoDataset(
        train_manifests,
        args.model,
        args.fps,
        Path(args.cache_dir),
        max_len=args.max_len,
        debias_beta=args.debias_beta,
        xd_debias_beta=args.xd_debias_beta,
        training=True,
        pseudo_label_dir=Path(args.pseudo_label_dir) if args.pseudo_label_dir else None,
        crop_mode=args.crop_mode,
    )

    train_video_ids = [it[0] for it in train_ds.items]
    aux_dims: list[int] = []
    aux_mean: np.ndarray | None = None
    aux_std: np.ndarray | None = None
    if aux_dirs:
        aux_dims = [infer_feature_dir_dim(d, train_video_ids, allow_kin_suffix=True) for d in aux_dirs]
        # Strict zero-leakage: standardization stats fit exclusively on train_kb
        aux_mean, aux_std = fit_aux_standardization_stats(train_video_ids, aux_dirs, aux_dims)
        train_ds.aux_dirs = aux_dirs
        train_ds.aux_dims = aux_dims
        train_ds.aux_mean = aux_mean
        train_ds.aux_std = aux_std
    aux_dim = int(sum(aux_dims))

    person_crop_dim = 0
    if person_crop_dir is not None:
        person_crop_dim = infer_feature_dir_dim(person_crop_dir, train_video_ids, allow_kin_suffix=False)
        train_ds.person_crop_dir = person_crop_dir
        train_ds.person_crop_dim = person_crop_dim

    val_ds = CachedVideoDataset(
        Path(args.val_manifest),
        args.model,
        args.fps,
        Path(args.cache_dir),
        max_len=args.max_len,
        debias_beta=args.debias_beta,
        xd_debias_beta=args.xd_debias_beta,
        training=False,
        aux_dirs=aux_dirs,
        aux_dims=aux_dims,
        aux_mean=aux_mean,
        aux_std=aux_std,
        person_crop_dir=person_crop_dir,
        person_crop_dim=person_crop_dim,
    )
    extra_val_loader: DataLoader | None = None
    extra_val_metric = "auc"
    if args.extra_val_manifest:
        extra_val_ds = CachedVideoDataset(
            Path(args.extra_val_manifest),
            args.model,
            args.fps,
            Path(args.cache_dir),
            max_len=args.max_len,
            debias_beta=args.debias_beta,
            xd_debias_beta=args.xd_debias_beta,
            training=False,
            aux_dirs=aux_dirs,
            aux_dims=aux_dims,
            aux_mean=aux_mean,
            aux_std=aux_std,
            person_crop_dir=person_crop_dir,
            person_crop_dim=person_crop_dim,
        )
        if all(d == "xd_violence" for d in extra_val_ds.datasets):
            extra_val_metric = "ap"
        extra_val_loader = DataLoader(extra_val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_padded)

    in_dim = train_ds[0][0].shape[1]
    ds_weights = _parse_dataset_weights(args.dataset_weights)
    use_sampler = args.balance_datasets or args.balance_classes or (ds_weights is not None)
    if args.balance_classes:
        sampler = build_class_balanced_sampler(
            train_ds.datasets,
            train_ds.multihots,
            dataset_weights=ds_weights,
            class_power=args.class_balance_power,
            seed=args.seed,
        )
    elif use_sampler:
        sampler = build_dataset_sampler(train_ds.datasets, dataset_weights=ds_weights, seed=args.seed)
    else:
        sampler = None
    print(
        f"Loaded train={len(train_ds)} ({dict(Counter(train_ds.datasets))}), "
        f"val={len(val_ds)}, dim={in_dim}, device={device}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=collate_padded,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_padded)

    domain_to_idx: dict[str, int] = {"ucf_crime": 0, "xd_violence": 1} if args.domain_film else {}
    num_domains = len(domain_to_idx)
    top_k_fracs = tuple(float(s.strip()) for s in args.top_k_fracs.split(",") if s.strip())
    if not top_k_fracs:
        raise ValueError("--top-k-fracs must specify at least one fraction")

    model = TemporalMILModel(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        use_motion_delta=args.use_motion_delta,
        use_bg_delta=args.use_bg_delta,
        use_accel_delta=args.use_accel_delta,
        num_normal_memory=args.num_normal_memory,
        num_domains=num_domains,
        num_experts=args.num_experts,
        aux_dim=aux_dim,
        person_crop_dim=person_crop_dim,
    ).to(device)
    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        load_init_checkpoint_weights(model, ckpt)
        print(f"Warm-started weights from {args.init_checkpoint}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TemporalMILModel params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    text_embs: torch.Tensor | None = None
    if args.text_align_weight > 0.0:
        from vad.embed.siglip import SigLIPEmbedder

        if args.sop_text_prompts:
            prompts = build_sop_class_prompts(UNIFIED_CLASSES, sop_yaml_path=args.sop_yaml)
        else:
            prompts = [
                "a normal everyday scene with no violent or anomalous incident"
                if c == "Normal"
                else f"a video showing {c.lower()} incident"
                for c in UNIFIED_CLASSES
            ]
        emb_model = SigLIPEmbedder(model_id=args.model, device=str(device))
        t_arr = np.asarray(emb_model.embed_texts(prompts), dtype=np.float32)
        t_arr = t_arr / np.maximum(np.linalg.norm(t_arr, axis=-1, keepdims=True), 1e-8)
        text_embs = torch.from_numpy(t_arr).to(device)
        del emb_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    debias_by_ds = {"ucf_crime": args.debias_beta, "xd_violence": args.xd_debias_beta}

    # Precompute inverse-sqrt class weights for --pseudo-class-balance
    pseudo_cls_weight_vec: torch.Tensor | None = None
    if args.pseudo_class_balance:
        cls_counts = np.zeros(len(UNIFIED_CLASSES), dtype=np.float64)
        for mh in train_ds.multihots:
            cls_counts += (np.asarray(mh) > 0.0).astype(np.float64)
        abn_counts = cls_counts[1:]
        pos_counts = abn_counts[abn_counts > 0]
        ref_count = float(np.median(pos_counts)) if pos_counts.size > 0 else 1.0
        w_vec = np.ones(len(UNIFIED_CLASSES), dtype=np.float32)
        for c_idx in range(1, len(UNIFIED_CLASSES)):
            if cls_counts[c_idx] > 0:
                w_vec[c_idx] = float(np.clip((ref_count / cls_counts[c_idx]) ** 0.5, 0.5, 3.0))
        pseudo_cls_weight_vec = torch.from_numpy(w_vec).to(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            x, mask, y, multihot, _, ds_batch, pseudo_y, pseudo_mask = batch[:8]
            aux_feats = batch[8] if len(batch) > 8 else None
            person_feats = batch[9] if len(batch) > 9 else None
            x, mask, y, multihot = x.to(device), mask.to(device), y.to(device), multihot.to(device)
            pseudo_y, pseudo_mask = pseudo_y.to(device), pseudo_mask.to(device)
            if aux_feats is not None:
                aux_feats = aux_feats.to(device)
            if person_feats is not None:
                person_feats = person_feats.to(device)
            dom_ids = (
                torch.tensor([int(domain_to_idx.get(d, 0)) for d in ds_batch], dtype=torch.long, device=device)
                if num_domains > 0
                else None
            )
            opt.zero_grad(set_to_none=True)
            logits, aligned = model(
                x, mask=mask, domain_ids=dom_ids, aux_feats=aux_feats, person_feats=person_feats
            )
            if args.multiscale:
                loss = multiscale_mil_bce_loss(logits, y, mask=mask, top_k_fracs=top_k_fracs)
            else:
                loss = mil_bce_loss(logits, y, mask=mask, top_k_frac=args.top_k_frac)
            if args.num_experts > 1 and args.moe_balance_weight > 0.0 and model._last_moe_gates is not None:
                loss = loss + args.moe_balance_weight * moe_load_balance_loss(model._last_moe_gates, mask=mask)
            if args.num_experts == 4 and args.semantic_moe_weight > 0.0 and model._last_moe_gates is not None:
                loss = loss + args.semantic_moe_weight * semantic_moe_routing_loss(
                    model._last_moe_gates, multihot, UNIFIED_CLASSES, mask=mask, logits=logits
                )
            if args.num_normal_memory > 0 and args.normal_memory_weight > 0.0:
                loss = loss + args.normal_memory_weight * model.normal_memory_loss(x, y, mask=mask)
            if text_embs is not None and args.text_align_weight > 0.0:
                loss = loss + args.text_align_weight * multilabel_mil_align_text_loss(
                    logits, aligned, multihot, text_embs, mask=mask, top_k_frac=args.top_k_frac
                )
            if args.pseudo_label_dir and args.pseudo_weight > 0.0:
                if pseudo_cls_weight_vec is not None:
                    # Per-sample weight = max weight across active abnormal classes
                    abn_mask = (multihot[:, 1:] > 0.0).to(dtype=logits.dtype)
                    sw = (abn_mask * pseudo_cls_weight_vec[1:].unsqueeze(0)).max(dim=-1).values
                    sw = torch.where(sw > 0.0, sw, torch.ones_like(sw))
                    loss = loss + args.pseudo_weight * class_balanced_pseudo_distill_loss(
                        logits, pseudo_y, pseudo_mask, sample_weights=sw, conf_margin=args.pseudo_conf_margin
                    )
                else:
                    loss = loss + args.pseudo_weight * pseudo_label_distill_loss(
                        logits, pseudo_y, pseudo_mask, conf_margin=args.pseudo_conf_margin
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        sched.step()

        val_auc = eval_video_metric(
            model, val_loader, device, args.top_k_frac, metric="auc", domain_to_idx=domain_to_idx
        )
        extra_str = ""
        if extra_val_loader is not None:
            extra_val = eval_video_metric(
                model, extra_val_loader, device, args.top_k_frac, metric=extra_val_metric, domain_to_idx=domain_to_idx
            )
            sel_score = 0.5 * val_auc + 0.5 * extra_val
            extra_str = f" | extra_val_{extra_val_metric}={extra_val:.4f}"
        else:
            sel_score = val_auc

        marker = ""
        if sel_score > best_score:
            best_score = sel_score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "in_dim": in_dim,
                        "hidden_dim": args.hidden_dim,
                        "dropout": args.dropout,
                        "use_motion_delta": bool(args.use_motion_delta),
                        "use_bg_delta": bool(args.use_bg_delta),
                        "use_accel_delta": bool(args.use_accel_delta),
                        "num_normal_memory": int(args.num_normal_memory),
                        "num_domains": int(num_domains),
                        "num_experts": int(args.num_experts),
                        "aux_dim": int(aux_dim),
                        "aux_dims": [int(c) for c in aux_dims],
                        "aux_mean": aux_mean.tolist() if aux_mean is not None else None,
                        "aux_std": aux_std.tolist() if aux_std is not None else None,
                        "person_crop_dim": int(person_crop_dim),
                        "domain_to_idx": dict(domain_to_idx),
                        "model_id": args.model,
                        "fps": args.fps,
                        "debias_beta": args.debias_beta,
                        "debias_beta_by_dataset": debias_by_ds,
                        "top_k_frac": args.top_k_frac,
                        "top_k_fracs": list(top_k_fracs),
                        "classes": list(UNIFIED_CLASSES),
                    },
                    "best_val_video_auc": val_auc,
                    "best_selection_score": best_score,
                    "epoch": epoch,
                },
                out_path,
            )
            marker = " *best*"
        print(
            f"epoch {epoch:02d}/{args.epochs} | loss={total_loss / max(steps, 1):.4f} | "
            f"val_video_auc={val_auc:.4f}{extra_str} | elapsed={time.time() - t0:.1f}s{marker}",
            flush=True,
        )

    print(f"Done. Best selection score = {best_score:.4f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
