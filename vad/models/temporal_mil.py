# -*- coding: utf-8 -*-
"""Lightweight Weakly-Supervised Temporal MIL + Text-Align Head (Phase 2.1).

Operates on frozen SigLIP 2-SO400M snippet embeddings (T, D):
  - Local-Global Temporal Encoder: multi-scale dilated 1D conv + Transformer encoder layer.
  - C-Branch (Binary Anomaly): per-snippet anomaly logit/probability trained with Top-K MIL BCE
    + temporal smoothness + sparsity regularization.
  - A-Branch (Text-Aligned Query): residual projection back into SigLIP 2 embedding space,
    L2-normalized so it remains compatible with SigLIP 2 text & FAISS RAG retrieval.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEMANTIC_REGIME_MAP: dict[str, int] = {
    # Regime 0: Violent / High-Motion
    "Fighting": 0,
    "Assault": 0,
    "Abuse": 0,
    "Riot": 0,
    "Shooting": 0,
    "Robbery": 0,
    # Regime 1: Covert / Property
    "Shoplifting": 1,
    "Stealing": 1,
    "Burglary": 1,
    "Vandalism": 1,
    # Regime 2: Hazard / Flash
    "Arson": 2,
    "Explosion": 2,
    # Regime 3: Kinematic Burst / Prolonged
    "RoadAccidents": 3,
    "Arrest": 3,
}


def _safe_video_id(video_id: str) -> str:
    vid = str(video_id).strip()
    if not vid or "/" in vid or "\\" in vid or ".." in vid:
        raise ValueError(f"Invalid video_id for cache lookup: {video_id!r}")
    return vid


def align_aux_sequence(aux: np.ndarray, target_len: int) -> np.ndarray:
    """Align a 2-D ``(T_aux, C)`` auxiliary/person feature sequence to ``target_len``.

    Handles ±1–2 frame decoder drift via tail truncation / edge-repeat without shifting
    timestamps, and larger length mismatches via vectorized linear interpolation.
    Rejects non-2D, empty, non-positive target_len, and NaN/Inf inputs with ValueError.
    """
    if not isinstance(target_len, (int, np.integer)) or int(target_len) < 1:
        raise ValueError(f"target_len must be >= 1, got {target_len!r}")
    tgt = int(target_len)
    arr = np.asarray(aux, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2-D array (T>=1, C>=1), got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Auxiliary sequence contains NaN or Inf values")

    src = arr.shape[0]
    if src == tgt:
        return arr.copy()
    if src > tgt:
        if src - tgt <= 2:
            return arr[:tgt].copy()
        pos = np.linspace(0.0, float(src - 1), tgt, dtype=np.float64)
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, src - 1)
        frac = (pos - lo).astype(np.float32)[:, None]
        return (arr[lo] * (1.0 - frac) + arr[hi] * frac).astype(np.float32, copy=False)

    # src < tgt
    if tgt - src <= 2:
        pad = np.repeat(arr[-1:], tgt - src, axis=0)
        return np.concatenate([arr, pad], axis=0).astype(np.float32, copy=False)
    if src == 1:
        return np.repeat(arr, tgt, axis=0).astype(np.float32, copy=False)
    pos = np.linspace(0.0, float(src - 1), tgt, dtype=np.float64)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, src - 1)
    frac = (pos - lo).astype(np.float32)[:, None]
    return (arr[lo] * (1.0 - frac) + arr[hi] * frac).astype(np.float32, copy=False)


def resolve_aux_file(
    cache_dir: str | Path,
    video_id: str,
    allow_kin_suffix: bool = True,
) -> Path | None:
    """Resolve ``<cache_dir>/<video_id>.npy`` or nested ``embeddings/`` / ``kinematics/`` layouts."""
    vid = _safe_video_id(video_id)
    base = Path(cache_dir)
    if allow_kin_suffix:
        candidates = (
            base / f"{vid}.npy",
            base / f"{vid}_kin.npy",
            base / "kinematics" / f"{vid}.npy",
            base / "kinematics" / f"{vid}_kin.npy",
        )
    else:
        candidates = (
            base / f"{vid}.npy",
            base / "embeddings" / f"{vid}.npy",
        )
    for p in candidates:
        if p.is_file():
            return p
    return None


def infer_feature_dir_dim(
    cache_dir: str | Path,
    video_ids: Sequence[str] | None = None,
    allow_kin_suffix: bool = True,
) -> int:
    """Infer channel width C from a feature cache directory of 2-D ``(T, C)`` ``.npy`` files."""
    base = Path(cache_dir)
    if not base.is_dir():
        raise RuntimeError(f"Feature cache directory does not exist: {base}")
    candidates: list[Path] = []
    if video_ids:
        for vid in video_ids:
            p = resolve_aux_file(base, vid, allow_kin_suffix=allow_kin_suffix)
            if p is not None:
                candidates.append(p)
                break
    if not candidates:
        search_dirs = [base, base / ("kinematics" if allow_kin_suffix else "embeddings")]
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            for p in sorted(sdir.glob("*.npy")):
                if not allow_kin_suffix and p.name.endswith("_kin.npy"):
                    continue
                candidates.append(p)
                break
            if candidates:
                break
    if not candidates:
        raise RuntimeError(f"No .npy feature files found in {base}")
    arr = np.load(candidates[0])
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Invalid feature file {candidates[0]}: expected 2-D (T>=1, C>=1), got {arr.shape}")
    return int(arr.shape[1])


def fit_aux_standardization_stats(
    video_ids: Sequence[str],
    aux_dirs: Sequence[str | Path],
    aux_dims: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (mean, std) strictly on the given ``train_kb`` video_ids.

    Pure binary indicator channels (every observed value in ``{0.0, 1.0}``, such as
    ``has_audio_flag``) are kept unstandardized (``mean=0.0, std=1.0``) so present ``1.0``
    never collapses onto absent/silent ``0.0``.
    """
    if len(aux_dirs) != len(aux_dims):
        raise ValueError(f"aux_dirs ({len(aux_dirs)}) and aux_dims ({len(aux_dims)}) length mismatch")
    means: list[np.ndarray] = []
    stds: list[np.ndarray] = []
    for d, c_dim in zip(aux_dirs, aux_dims):
        sum_x = np.zeros(int(c_dim), dtype=np.float64)
        sum_x2 = np.zeros(int(c_dim), dtype=np.float64)
        is_binary = np.ones(int(c_dim), dtype=bool)
        count = 0
        for vid in video_ids:
            p = resolve_aux_file(d, vid, allow_kin_suffix=True)
            if p is None:
                continue
            arr = np.load(p).astype(np.float64)
            if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != int(c_dim):
                raise ValueError(f"Aux feature {p} expected width {c_dim}, got shape {arr.shape}")
            if not np.isfinite(arr).all():
                raise ValueError(f"Aux feature {p} contains NaN or Inf")
            is_binary &= np.all((arr == 0.0) | (arr == 1.0), axis=0)
            sum_x += arr.sum(axis=0)
            sum_x2 += (arr * arr).sum(axis=0)
            count += int(arr.shape[0])
        if count > 0:
            mean = sum_x / float(count)
            var = np.maximum(sum_x2 / float(count) - mean * mean, 0.0)
            std = np.sqrt(var)
            std = np.where(std < 1e-6, 1.0, std)
            mean = np.where(is_binary, 0.0, mean)
            std = np.where(is_binary, 1.0, std)
        else:
            mean = np.zeros(int(c_dim), dtype=np.float64)
            std = np.ones(int(c_dim), dtype=np.float64)
        means.append(mean.astype(np.float32))
        stds.append(std.astype(np.float32))
    return np.concatenate(means, axis=0), np.concatenate(stds, axis=0)


def load_aligned_aux_features(
    video_id: str,
    target_len: int,
    aux_dirs: Sequence[str | Path],
    aux_dims: Sequence[int],
    aux_mean: np.ndarray | Sequence[float] | None = None,
    aux_std: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Load, align, concatenate, and standardize auxiliary streams; missing files fall back to zeros."""
    if len(aux_dirs) != len(aux_dims):
        raise ValueError(f"aux_dirs ({len(aux_dirs)}) and aux_dims ({len(aux_dims)}) length mismatch")
    total_dim = int(sum(int(c) for c in aux_dims))
    parts: list[np.ndarray] = []
    present_mask = np.zeros(total_dim, dtype=bool)
    offset = 0
    for d, c_dim in zip(aux_dirs, aux_dims):
        c = int(c_dim)
        p = resolve_aux_file(d, video_id, allow_kin_suffix=True)
        if p is not None:
            arr = np.load(p).astype(np.float32)
            if arr.ndim != 2 or arr.shape[1] != c:
                raise ValueError(f"Aux feature {p} expected width {c}, got shape {arr.shape}")
            aligned = align_aux_sequence(arr, target_len)
            parts.append(aligned)
            present_mask[offset : offset + c] = True
        else:
            parts.append(np.zeros((int(target_len), c), dtype=np.float32))
        offset += c

    out = np.concatenate(parts, axis=-1).astype(np.float32, copy=False)
    if aux_mean is not None and aux_std is not None:
        mean = np.asarray(aux_mean, dtype=np.float32)
        std = np.asarray(aux_std, dtype=np.float32)
        if mean.shape != (total_dim,) or std.shape != (total_dim,):
            raise ValueError(
                f"aux_mean/aux_std shape mismatch: expected ({total_dim},), got {mean.shape} / {std.shape}"
            )
        safe_std = np.where(std < 1e-6, 1.0, std)
        out = (out - mean[None, :]) / safe_std[None, :]
        if not present_mask.all():
            out[:, ~present_mask] = 0.0
    return out.astype(np.float32, copy=False)


def load_aligned_person_features(
    video_id: str,
    target_len: int,
    person_crop_dir: str | Path,
    person_crop_dim: int,
) -> np.ndarray:
    """Load and align ``(T, D)`` person-crop embeddings; missing file falls back to zeros."""
    c = int(person_crop_dim)
    p = resolve_aux_file(person_crop_dir, video_id, allow_kin_suffix=False)
    if p is None:
        return np.zeros((int(target_len), c), dtype=np.float32)
    arr = np.load(p).astype(np.float32)
    if arr.ndim != 2 or arr.shape[1] != c:
        raise ValueError(f"Person-crop feature {p} expected width {c}, got shape {arr.shape}")
    return align_aux_sequence(arr, target_len)


class LocalGlobalTemporalBlock(nn.Module):
    """Multi-scale 1D dilated conv (local motion) + self-attention (global context)."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, H)
        xt = x.transpose(1, 2)
        local_feat = F.gelu(self.conv1(xt)) + F.gelu(self.conv2(xt))
        x = self.norm1(x + self.dropout(local_feat.transpose(1, 2)))
        attn_out, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.norm2(x + self.dropout(attn_out))
        x = self.norm3(x + self.ffn(x))
        return x


class TemporalMILModel(nn.Module):
    """Dual-branch Temporal MIL + SigLIP-Aligned Query Encoder."""

    def __init__(
        self,
        in_dim: int = 1152,
        hidden_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.5,
        use_motion_delta: bool = False,
        use_bg_delta: bool = False,
        use_accel_delta: bool = False,
        num_normal_memory: int = 0,
        num_domains: int = 0,
        num_experts: int = 1,
        aux_dim: int = 0,
        person_crop_dim: int = 0,
    ):
        super().__init__()
        if int(num_experts) < 1:
            raise ValueError(f"num_experts must be >= 1, got {num_experts}")
        if int(num_normal_memory) < 0:
            raise ValueError(f"num_normal_memory must be >= 0, got {num_normal_memory}")
        if int(aux_dim) < 0:
            raise ValueError(f"aux_dim must be >= 0, got {aux_dim}")
        if int(person_crop_dim) < 0:
            raise ValueError(f"person_crop_dim must be >= 0, got {person_crop_dim}")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.use_motion_delta = bool(use_motion_delta)
        self.use_bg_delta = bool(use_bg_delta)
        self.use_accel_delta = bool(use_accel_delta)
        self.num_normal_memory = int(num_normal_memory)
        self.num_domains = int(num_domains)
        self.num_experts = int(num_experts)
        self.aux_dim = int(aux_dim)
        self.person_crop_dim = int(person_crop_dim)
        self._last_moe_gates: torch.Tensor | None = None

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.aux_dim > 0:
            self.aux_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.aux_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.aux_gate: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.aux_proj = None
            self.aux_gate = None

        if self.person_crop_dim > 0:
            self.person_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.person_crop_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )
            self.person_gate: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.person_proj = None
            self.person_gate = None
        if self.use_motion_delta:
            self.delta_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.delta_gate = nn.Parameter(torch.tensor(0.2))
        else:
            self.delta_proj = None
            self.delta_gate = None

        if self.use_bg_delta:
            self.bg_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.bg_gate = nn.Parameter(torch.tensor(0.2))
        else:
            self.bg_proj = None
            self.bg_gate = None

        if self.use_accel_delta:
            self.accel_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.accel_gate = nn.Parameter(torch.tensor(0.15))
        else:
            self.accel_proj = None
            self.accel_gate = None

        if self.num_normal_memory > 0:
            self.normal_memory = nn.Parameter(F.normalize(torch.randn(self.num_normal_memory, in_dim), p=2, dim=-1))
            self.mem_proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.mem_gate = nn.Parameter(torch.tensor(0.2))
        else:
            self.normal_memory = None
            self.mem_proj = None
            self.mem_gate = None

        self.blocks = nn.ModuleList(
            [LocalGlobalTemporalBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        if self.num_domains > 0:
            self.domain_gamma = nn.Embedding(self.num_domains, hidden_dim)
            self.domain_beta = nn.Embedding(self.num_domains, hidden_dim)
            nn.init.zeros_(self.domain_gamma.weight)
            nn.init.zeros_(self.domain_beta.weight)
        else:
            self.domain_gamma = None
            self.domain_beta = None

        # C-Branch: binary anomaly logit per snippet (single head or Mixture-of-Experts)
        if self.num_experts > 1:
            expert_mid = max(1, hidden_dim // 2)
            self.moe_router: nn.Linear | None = nn.Linear(hidden_dim, self.num_experts)
            self.moe_experts: nn.ModuleList | None = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, expert_mid),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(expert_mid, 1),
                    )
                    for _ in range(self.num_experts)
                ]
            )
            self.c_head: nn.Sequential | None = None
        else:
            self.moe_router = None
            self.moe_experts = None
            self.c_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        # A-Branch: residual projection back to SigLIP 2 embedding space
        self.a_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, in_dim),
        )
        # Learnable residual gate initialized small so A-Branch starts near frozen SigLIP 2
        self.a_gate = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        domain_ids: torch.Tensor | None = None,
        aux_feats: torch.Tensor | None = None,
        person_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: (B, T, D) L2-normalized SigLIP 2 embeddings.
            mask: (B, T) bool tensor, True for valid tokens, False for padding.
            domain_ids: optional (B,) long tensor of domain indices in [0, num_domains).
            aux_feats: optional (B, T, aux_dim) standardized auxiliary features.
            person_feats: optional (B, T, person_crop_dim) person-crop embeddings.

        Returns:
            logits: (B, T) per-snippet anomaly logits.
            aligned: (B, T, D) L2-normalized temporally enriched SigLIP embeddings.
        """
        key_padding_mask = (~mask) if mask is not None else None
        h = self.in_proj(x)
        if self.aux_dim > 0 and self.aux_proj is not None and self.aux_gate is not None and aux_feats is not None:
            if (
                aux_feats.ndim != 3
                or aux_feats.shape[0] != x.shape[0]
                or aux_feats.shape[1] != x.shape[1]
                or aux_feats.shape[2] != self.aux_dim
            ):
                raise ValueError(
                    f"Expected aux_feats shape ({x.shape[0]}, {x.shape[1]}, {self.aux_dim}), got {tuple(aux_feats.shape)}"
                )
            aux_h = torch.tanh(self.aux_gate) * self.aux_proj(aux_feats.to(device=x.device, dtype=x.dtype))
            if mask is not None:
                aux_h = aux_h * mask.unsqueeze(-1).to(dtype=x.dtype)
            h = h + aux_h
        if (
            self.person_crop_dim > 0
            and self.person_proj is not None
            and self.person_gate is not None
            and person_feats is not None
        ):
            if (
                person_feats.ndim != 3
                or person_feats.shape[0] != x.shape[0]
                or person_feats.shape[1] != x.shape[1]
                or person_feats.shape[2] != self.person_crop_dim
            ):
                raise ValueError(
                    f"Expected person_feats shape ({x.shape[0]}, {x.shape[1]}, {self.person_crop_dim}), "
                    f"got {tuple(person_feats.shape)}"
                )
            pc_h = torch.tanh(self.person_gate) * self.person_proj(person_feats.to(device=x.device, dtype=x.dtype))
            if mask is not None:
                pc_h = pc_h * mask.unsqueeze(-1).to(dtype=x.dtype)
            h = h + pc_h
        if self.use_motion_delta and self.delta_proj is not None and self.delta_gate is not None:
            delta = torch.zeros_like(x)
            if x.shape[1] > 1:
                delta[:, 1:] = x[:, 1:] - x[:, :-1]
            h = h + self.delta_gate * self.delta_proj(delta)
        if self.use_bg_delta and self.bg_proj is not None and self.bg_gate is not None:
            if mask is not None:
                w = mask.unsqueeze(-1).to(dtype=x.dtype)
                bg = (x * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
                bg_diff = (x - bg) * w
                h = (h + self.bg_gate * self.bg_proj(bg_diff)) * w
            else:
                bg = x.mean(dim=1, keepdim=True)
                bg_diff = x - bg
                h = h + self.bg_gate * self.bg_proj(bg_diff)
        if self.use_accel_delta and self.accel_proj is not None and self.accel_gate is not None:
            accel = torch.zeros_like(x)
            if x.shape[1] > 2:
                raw_accel = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
                if mask is not None:
                    valid_tri = (mask[:, 2:] & mask[:, 1:-1] & mask[:, :-2]).unsqueeze(-1).to(dtype=x.dtype)
                    accel[:, 1:-1] = raw_accel * valid_tri
                else:
                    accel[:, 1:-1] = raw_accel
            if mask is not None:
                w = mask.unsqueeze(-1).to(dtype=x.dtype)
                h = (h + self.accel_gate * self.accel_proj(accel)) * w
            else:
                h = h + self.accel_gate * self.accel_proj(accel)
        if self.num_normal_memory > 0 and self.normal_memory is not None and self.mem_proj is not None and self.mem_gate is not None:
            mem_dev = self.compute_normal_memory_deviation(x)
            if mask is not None:
                w = mask.unsqueeze(-1).to(dtype=x.dtype)
                h = (h + self.mem_gate * self.mem_proj(mem_dev * w)) * w
            else:
                h = h + self.mem_gate * self.mem_proj(mem_dev)
        for blk in self.blocks:
            h = blk(h, key_padding_mask=key_padding_mask)
        h_cls = h
        if self.num_domains > 0 and domain_ids is not None and self.domain_gamma is not None and self.domain_beta is not None:
            d_ids = domain_ids.to(device=x.device, dtype=torch.long)
            if int(d_ids.min().item()) < 0 or int(d_ids.max().item()) >= self.num_domains:
                raise ValueError(
                    f"domain_ids out of range [0, {self.num_domains}): min={int(d_ids.min().item())}, max={int(d_ids.max().item())}"
                )
            gamma = self.domain_gamma(d_ids).unsqueeze(1)
            beta = self.domain_beta(d_ids).unsqueeze(1)
            h_cls = h * (1.0 + gamma) + beta
        if self.num_experts > 1 and self.moe_router is not None and self.moe_experts is not None:
            gates = F.softmax(self.moe_router(h_cls), dim=-1)  # (B, T, E)
            exp_logits = torch.cat([exp(h_cls) for exp in self.moe_experts], dim=-1)  # (B, T, E)
            logits = (gates * exp_logits).sum(dim=-1)
            self._last_moe_gates = gates
        else:
            self._last_moe_gates = None
            assert self.c_head is not None
            logits = self.c_head(h_cls).squeeze(-1)
        aligned = F.normalize(x + self.a_gate * self.a_head(h), p=2, dim=-1)
        return logits, aligned

    def compute_normal_memory_deviation(self, x: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
        """Compute deviation (x - normal_recon) against learned normal memory prototypes (UR-DMU style)."""
        if self.normal_memory is None:
            raise RuntimeError("compute_normal_memory_deviation called with num_normal_memory=0")
        m = F.normalize(self.normal_memory, p=2, dim=-1)
        x_unit = F.normalize(x, p=2, dim=-1)
        attn = F.softmax((x_unit @ m.T) / float(temperature), dim=-1)
        recon = attn @ m
        return x_unit - recon

    def normal_memory_loss(
        self,
        x: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor | None = None,
        temperature: float = 0.1,
        margin: float = 0.3,
        diversity_weight: float = 0.05,
    ) -> torch.Tensor:
        """UR-DMU normal memory loss: reconstruct normal videos closely, push abnormal peaks away."""
        if self.normal_memory is None:
            return x.sum() * 0.0
        m = F.normalize(self.normal_memory, p=2, dim=-1)
        x_unit = F.normalize(x, p=2, dim=-1)
        attn = F.softmax((x_unit @ m.T) / float(temperature), dim=-1)
        recon = F.normalize(attn @ m, p=2, dim=-1)
        cos_sim = (x_unit * recon).sum(dim=-1)  # (B, T)

        norm_terms: list[torch.Tensor] = []
        abn_terms: list[torch.Tensor] = []
        for i in range(x.shape[0]):
            ci = cos_sim[i, mask[i]] if mask is not None else cos_sim[i]
            if ci.numel() == 0:
                continue
            if float(labels[i].item()) < 0.5:
                norm_terms.append((1.0 - ci).mean())
            else:
                k = max(1, int(round(ci.numel() * 0.1)))
                # Lowest-similarity tokens (most anomalous) should stay below `margin`
                low_vals, _ = torch.topk(ci, k=k, largest=False)
                abn_terms.append(F.relu(low_vals - float(margin)).mean())

        loss = x.new_tensor(0.0)
        if norm_terms:
            loss = loss + torch.stack(norm_terms).mean()
        if abn_terms:
            loss = loss + 0.5 * torch.stack(abn_terms).mean()
        if m.shape[0] > 1 and diversity_weight > 0.0:
            gram = m @ m.T
            eye = torch.eye(m.shape[0], device=m.device, dtype=m.dtype)
            loss = loss + float(diversity_weight) * ((gram - eye) ** 2).mean()
        return loss


def moe_load_balance_loss(
    gates: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Switch-style MoE load-balancing loss: E * sum_i(f_i * P_i).

    Minimum is 1.0 under uniform routing across all E experts; reaches E under single-expert collapse.
    """
    if gates.ndim != 3:
        raise ValueError(f"Expected 3-D gates (B, T, E), got shape {tuple(gates.shape)}")
    num_experts = gates.shape[-1]
    if mask is not None:
        valid_gates = gates[mask]
    else:
        valid_gates = gates.reshape(-1, num_experts)
    if valid_gates.numel() == 0:
        return gates.sum() * 0.0
    p_mean = valid_gates.mean(dim=0)
    top1 = valid_gates.argmax(dim=-1)
    f_frac = F.one_hot(top1, num_classes=num_experts).to(dtype=valid_gates.dtype).mean(dim=0)
    return float(num_experts) * (f_frac * p_mean).sum()


def mil_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None = None,
    top_k_frac: float = 0.125,
    smooth_weight: float = 8e-5,
    sparse_weight: float = 8e-5,
) -> torch.Tensor:
    """Top-K Multiple Instance Learning BCE + temporal smoothness + sparsity loss.

    Args:
        logits: (B, T) per-snippet logits.
        labels: (B,) float tensor in {0.0, 1.0} (video-level normal/abnormal).
        mask: (B, T) bool tensor (True = valid snippet).
    """
    bsz, seq_len = logits.shape
    probs = torch.sigmoid(logits)
    video_logits = []
    smooth_terms = []
    sparse_terms = []

    for i in range(bsz):
        if mask is not None:
            valid = mask[i]
            li = logits[i, valid]
            pi = probs[i, valid]
        else:
            li = logits[i]
            pi = probs[i]

        n = li.numel()
        if n == 0:
            continue
        k = max(1, int(round(n * top_k_frac)))
        topk_vals, _ = torch.topk(li, k=k)
        video_logits.append(topk_vals.mean())

        if n > 1:
            smooth_terms.append(torch.mean((pi[1:] - pi[:-1]) ** 2))
        if labels[i] > 0.5:
            sparse_terms.append(torch.mean(pi))

    if not video_logits:
        return logits.sum() * 0.0

    vid_logit_tensor = torch.stack(video_logits)
    bce = F.binary_cross_entropy_with_logits(vid_logit_tensor, labels[: len(video_logits)])
    smooth = torch.stack(smooth_terms).mean() if smooth_terms else logits.new_tensor(0.0)
    sparse = torch.stack(sparse_terms).mean() if sparse_terms else logits.new_tensor(0.0)
    return bce + smooth_weight * smooth + sparse_weight * sparse


def multiscale_mil_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor | None = None,
    top_k_fracs: tuple[float, ...] = (0.03, 0.0625, 0.125, 0.25),
    smooth_weight: float = 8e-5,
    sparse_weight: float = 8e-5,
) -> torch.Tensor:
    """Multi-scale Top-K MIL BCE covering short bursts (3%) through long events (25%)."""
    losses = [
        mil_bce_loss(
            logits, labels, mask=mask, top_k_frac=frac,
            smooth_weight=smooth_weight if i == 0 else 0.0,
            sparse_weight=sparse_weight if i == 0 else 0.0,
        )
        for i, frac in enumerate(top_k_fracs)
    ]
    return torch.stack(losses).mean()


def mil_align_text_loss(
    logits: torch.Tensor,
    aligned: torch.Tensor,
    class_indices: torch.Tensor,
    text_embs: torch.Tensor,
    mask: torch.Tensor | None = None,
    top_k_frac: float = 0.125,
    temperature: float = 0.07,
) -> torch.Tensor:
    """A-Branch MIL-Align contrastive loss: align top-K snippet embeddings to class text prototypes."""
    bsz = logits.shape[0]
    pooled_list = []
    valid_cls = []

    for i in range(bsz):
        if class_indices[i].item() < 0:
            continue
        if mask is not None:
            valid = mask[i]
            li = logits[i, valid]
            ai = aligned[i, valid]
        else:
            li = logits[i]
            ai = aligned[i]
        n = li.numel()
        if n == 0:
            continue
        k = max(1, int(round(n * top_k_frac)))
        _, top_idx = torch.topk(li, k=k)
        pooled = F.normalize(ai[top_idx].mean(dim=0), p=2, dim=-1)
        pooled_list.append(pooled)
        valid_cls.append(class_indices[i])

    if not pooled_list:
        return logits.sum() * 0.0

    vid_embs = torch.stack(pooled_list, dim=0)  # (N, D)
    targets = torch.stack(valid_cls, dim=0)     # (N,)
    sim = (vid_embs @ text_embs.T) / temperature
    return F.cross_entropy(sim, targets)


def multilabel_mil_align_text_loss(
    logits: torch.Tensor,
    aligned: torch.Tensor,
    class_multihot: torch.Tensor,
    text_embs: torch.Tensor,
    mask: torch.Tensor | None = None,
    top_k_frac: float = 0.125,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Multi-positive A-Branch MIL-Align contrastive loss for single- and multi-label videos.

    Reduces identically to `mil_align_text_loss` when each row of `class_multihot` has one 1.0,
    and distributes target probability mass evenly across active classes for multi-label videos.
    """
    bsz = logits.shape[0]
    pooled_list = []
    target_list = []

    for i in range(bsz):
        row = class_multihot[i].to(dtype=logits.dtype)
        row_sum = float(row.sum().item())
        if row_sum <= 0.0:
            continue
        if mask is not None:
            valid = mask[i]
            li = logits[i, valid]
            ai = aligned[i, valid]
        else:
            li = logits[i]
            ai = aligned[i]
        n = li.numel()
        if n == 0:
            continue
        k = max(1, int(round(n * top_k_frac)))
        _, top_idx = torch.topk(li, k=k)
        pooled = F.normalize(ai[top_idx].mean(dim=0), p=2, dim=-1)
        pooled_list.append(pooled)
        target_list.append(row / row_sum)

    if not pooled_list:
        return logits.sum() * 0.0

    vid_embs = torch.stack(pooled_list, dim=0)  # (N, D)
    targets = torch.stack(target_list, dim=0)   # (N, C)
    sim = (vid_embs @ text_embs.T) / temperature
    log_probs = F.log_softmax(sim, dim=-1)
    return -(targets * log_probs).sum(dim=-1).mean()


def pseudo_label_distill_loss(
    logits: torch.Tensor,
    pseudo_targets: torch.Tensor,
    pseudo_mask: torch.Tensor,
    conf_margin: float = 0.2,
) -> torch.Tensor:
    """Confidence-masked BCE distillation loss against VLM temporal pseudo-labels (Pillar 2b).

    Trains only on valid pseudo-labeled snippets whose target deviates from 0.5 by at least
    `conf_margin` (e.g. >= 0.7 positive or <= 0.3 negative), ignoring uncertain 0.5 snippets.
    """
    if not (isinstance(conf_margin, (int, float)) and torch.isfinite(torch.tensor(float(conf_margin)))):
        raise ValueError(f"conf_margin must be finite, got {conf_margin}")
    if conf_margin < 0.0 or conf_margin >= 0.5:
        raise ValueError(f"conf_margin must be in [0, 0.5), got {conf_margin}")
    if logits.shape != pseudo_targets.shape or logits.shape != pseudo_mask.shape:
        raise ValueError(
            f"Shape mismatch: logits={tuple(logits.shape)}, "
            f"pseudo_targets={tuple(pseudo_targets.shape)}, pseudo_mask={tuple(pseudo_mask.shape)}"
        )

    active = pseudo_mask.bool() & ((pseudo_targets - 0.5).abs() >= float(conf_margin))
    if not bool(active.any().item()):
        return logits.sum() * 0.0
    targets = pseudo_targets[active].to(dtype=logits.dtype).clamp(0.0, 1.0)
    return F.binary_cross_entropy_with_logits(logits[active], targets)


def semantic_moe_routing_loss(
    gates: torch.Tensor,
    class_multihot: torch.Tensor,
    class_names: Sequence[str],
    mask: torch.Tensor | None = None,
    logits: torch.Tensor | None = None,
    top_k_frac: float = 0.25,
) -> torch.Tensor:
    """Weakly guide 4-expert MoE router into 4 semantic anomaly regimes on train_kb (training only)."""
    if gates.ndim != 3:
        raise ValueError(f"Expected 3-D gates (B, T, E), got shape {tuple(gates.shape)}")
    num_experts = int(gates.shape[-1])
    if num_experts != 4:
        return gates.sum() * 0.0

    regime_by_idx = [SEMANTIC_REGIME_MAP.get(str(c), -1) for c in class_names]
    losses: list[torch.Tensor] = []
    eps = 1e-6

    for i in range(gates.shape[0]):
        active_cls = torch.nonzero(class_multihot[i] > 0.0, as_tuple=False).reshape(-1).tolist()
        regimes = sorted({regime_by_idx[c] for c in active_cls if 0 <= c < len(regime_by_idx) and regime_by_idx[c] >= 0})
        if not regimes:
            continue
        gi = gates[i, mask[i]] if mask is not None else gates[i]
        if gi.shape[0] == 0:
            continue
        if logits is not None:
            li = logits[i, mask[i]] if mask is not None else logits[i]
            k = max(1, int(round(li.numel() * float(top_k_frac))))
            _, top_idx = torch.topk(li, k=k)
            pooled = gi[top_idx].mean(dim=0)
        else:
            pooled = gi.mean(dim=0)
        target = gates.new_zeros(num_experts)
        for r in regimes:
            target[r] = 1.0 / float(len(regimes))
        log_p = torch.log(pooled.clamp_min(eps))
        losses.append(-(target * log_p).sum())

    if not losses:
        return gates.sum() * 0.0
    return torch.stack(losses).mean()


def class_balanced_pseudo_distill_loss(
    logits: torch.Tensor,
    pseudo_targets: torch.Tensor,
    pseudo_mask: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    conf_margin: float = 0.2,
) -> torch.Tensor:
    """Per-sample class-weighted confidence-masked BCE distillation loss."""
    if not (isinstance(conf_margin, (int, float)) and torch.isfinite(torch.tensor(float(conf_margin)))):
        raise ValueError(f"conf_margin must be finite, got {conf_margin}")
    if conf_margin < 0.0 or conf_margin >= 0.5:
        raise ValueError(f"conf_margin must be in [0, 0.5), got {conf_margin}")
    if logits.shape != pseudo_targets.shape or logits.shape != pseudo_mask.shape:
        raise ValueError(
            f"Shape mismatch: logits={tuple(logits.shape)}, "
            f"pseudo_targets={tuple(pseudo_targets.shape)}, pseudo_mask={tuple(pseudo_mask.shape)}"
        )
    if sample_weights is None:
        return pseudo_label_distill_loss(logits, pseudo_targets, pseudo_mask, conf_margin=conf_margin)
    if sample_weights.ndim != 1 or sample_weights.shape[0] != logits.shape[0]:
        raise ValueError(f"sample_weights must have shape ({logits.shape[0]},), got {tuple(sample_weights.shape)}")

    active = pseudo_mask.bool() & ((pseudo_targets - 0.5).abs() >= float(conf_margin))
    if not bool(active.any().item()):
        return logits.sum() * 0.0

    per_tok = F.binary_cross_entropy_with_logits(
        logits, pseudo_targets.to(dtype=logits.dtype).clamp(0.0, 1.0), reduction="none"
    )
    sw = sample_weights.to(device=logits.device, dtype=logits.dtype).clamp_min(0.0).unsqueeze(1)
    weights = active.to(dtype=logits.dtype) * sw
    denom = weights.sum().clamp_min(1e-8)
    return (per_tok * weights).sum() / denom
