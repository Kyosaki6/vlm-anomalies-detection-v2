# -*- coding: utf-8 -*-
"""Clean Anomaly-Mined Multimodal RAG Index (FAISS) & Contrastive Scorer (Phase 2.2).

Stores three L2-normalized IndexFlatIP indexes built strictly from train_kb:
  - abnormal_vis.faiss: ~1,600-2,000 peak-mined anomaly key-snippet embeddings.
  - abnormal_txt.faiss: optional SigLIP text embeddings of [class_label + caption].
  - normal_vis.faiss:   K-Means diverse normal prototypes + top hard-normal snippets.

Contrastive RAG anomaly score:
    S_rag(t) = TopKMean_k(sim(q_t, D_abn)) - alpha * TopKMean_k(sim(q_t, D_norm))
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import faiss
import numpy as np


@dataclass(frozen=True)
class PastEventRecord:
    """Metadata for one mined historical anomaly event stored in the RAG index."""

    past_event_id: str
    video_id: str
    class_label: str
    t_start: float
    t_end: float
    mil_score: float
    vis_emb_idx: int
    caption_en: str = ""
    caption_vi: str = ""
    source: str = "ucf_train_kb"


@dataclass(frozen=True)
class PastEventMatch:
    """Single retrieval hit returned by MultimodalRAGStore.retrieve_precedents."""

    record: PastEventRecord
    similarity: float
    modality: str = "visual"


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    """Validate finite 2-D float32 array and L2-normalize rows."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D array, got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Embeddings contain NaN or Inf")
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.ascontiguousarray(x / np.maximum(norms, 1e-8), dtype=np.float32)


def mine_peak_windows(
    scores: np.ndarray,
    sample_fps: float,
    max_peaks: int = 3,
    window_s: float = 6.0,
    min_score: float = 0.0,
) -> list[tuple[int, int, float]]:
    """Extract up to `max_peaks` non-overlapping peak temporal windows via greedy NMS.

    Returns list of (start_idx, end_idx_exclusive, peak_score) sorted by peak_score desc.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    if not np.isfinite(s).all():
        raise ValueError("scores contain NaN or Inf")
    if sample_fps <= 0 or max_peaks < 1 or window_s <= 0:
        raise ValueError("sample_fps, max_peaks, and window_s must be positive")

    n = s.size
    win_len = max(1, int(round(window_s * sample_fps)))
    half = win_len // 2
    occupied = np.zeros(n, dtype=bool)
    order = np.argsort(s)[::-1]
    selected: list[tuple[int, int, float]] = []

    for idx in order:
        if len(selected) >= max_peaks:
            break
        peak_val = float(s[idx])
        if peak_val < min_score:
            break
        if occupied[idx]:
            continue
        start = max(0, int(idx) - half)
        end = min(n, start + win_len)
        start = max(0, end - win_len)
        if occupied[start:end].any():
            continue
        occupied[start:end] = True
        selected.append((start, end, peak_val))

    return selected


class MultimodalRAGStore:
    """FAISS-backed multimodal anomaly & normal prototype store."""

    def __init__(
        self,
        dim: int,
        abnormal_vis: faiss.IndexFlatIP | None = None,
        normal_vis: faiss.IndexFlatIP | None = None,
        abnormal_txt: faiss.IndexFlatIP | None = None,
        records: list[PastEventRecord] | None = None,
        normal_sources: list[str] | None = None,
    ):
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        self.dim = int(dim)
        self.abnormal_vis = abnormal_vis if abnormal_vis is not None else faiss.IndexFlatIP(self.dim)
        self.normal_vis = normal_vis if normal_vis is not None else faiss.IndexFlatIP(self.dim)
        self.abnormal_txt = abnormal_txt
        self.records: list[PastEventRecord] = list(records) if records is not None else []
        if normal_sources is None:
            self.normal_sources: list[str] = ["ucf_train_kb"] * self.normal_vis.ntotal
        else:
            self.normal_sources = list(normal_sources)
        if self.abnormal_vis.ntotal != len(self.records):
            raise ValueError(
                f"abnormal_vis.ntotal ({self.abnormal_vis.ntotal}) != len(records) ({len(self.records)})"
            )
        if self.normal_vis.ntotal != len(self.normal_sources):
            raise ValueError(
                f"normal_vis.ntotal ({self.normal_vis.ntotal}) != len(normal_sources) ({len(self.normal_sources)})"
            )
        if self.abnormal_txt is not None and self.abnormal_txt.ntotal != len(self.records):
            raise ValueError(
                f"abnormal_txt.ntotal ({self.abnormal_txt.ntotal}) != len(records) ({len(self.records)})"
            )

    @classmethod
    def build(
        cls,
        abnormal_vis_embs: np.ndarray,
        records: Sequence[PastEventRecord],
        normal_vis_embs: np.ndarray,
        abnormal_txt_embs: np.ndarray | None = None,
        forbidden_video_ids: Iterable[str] = (),
        normal_sources: Sequence[str] | None = None,
    ) -> "MultimodalRAGStore":
        """Build a new store from numpy arrays with optional anti-leakage check."""
        abn_v = l2_normalize(abnormal_vis_embs)
        norm_v = l2_normalize(normal_vis_embs)
        if abn_v.shape[0] != len(records):
            raise ValueError(f"Mismatch: {abn_v.shape[0]} abnormal embeddings vs {len(records)} records")
        if abn_v.shape[1] != norm_v.shape[1]:
            raise ValueError(f"Dim mismatch: abnormal={abn_v.shape[1]} vs normal={norm_v.shape[1]}")

        forbidden = set(forbidden_video_ids)
        if forbidden:
            leaked = sorted({r.video_id for r in records if r.video_id in forbidden})
            if leaked:
                raise ValueError(f"Data leakage detected: {len(leaked)} forbidden video_ids in RAG KB: {leaked[:10]}")

        dim = abn_v.shape[1]
        idx_abn_v = faiss.IndexFlatIP(dim)
        idx_abn_v.add(abn_v)

        idx_norm_v = faiss.IndexFlatIP(dim)
        idx_norm_v.add(norm_v)

        idx_abn_t = None
        if abnormal_txt_embs is not None:
            abn_t = l2_normalize(abnormal_txt_embs)
            if abn_t.shape != abn_v.shape:
                raise ValueError(f"abnormal_txt shape {abn_t.shape} != abnormal_vis shape {abn_v.shape}")
            idx_abn_t = faiss.IndexFlatIP(dim)
            idx_abn_t.add(abn_t)

        return cls(
            dim=dim,
            abnormal_vis=idx_abn_v,
            normal_vis=idx_norm_v,
            abnormal_txt=idx_abn_t,
            records=list(records),
            normal_sources=list(normal_sources) if normal_sources is not None else None,
        )

    def assert_no_leakage(self, forbidden_video_ids: Iterable[str]) -> None:
        forbidden = set(forbidden_video_ids)
        leaked = sorted({r.video_id for r in self.records if r.video_id in forbidden})
        if leaked:
            raise ValueError(f"Leakage detected: {len(leaked)} forbidden video_ids in store: {leaked[:10]}")

    def _filtered_topk_mean(
        self,
        index: faiss.IndexFlatIP,
        q: np.ndarray,
        k: int,
        keep_indices: list[int],
    ) -> np.ndarray:
        if not keep_indices:
            raise ValueError("allowed_sources filtered out all vectors from RAG index")
        all_vecs = index.reconstruct_n(0, index.ntotal)
        sub_vecs = all_vecs[keep_indices]
        sims = q @ sub_vecs.T  # (T, M)
        kk = min(max(1, k), sub_vecs.shape[0])
        if kk == sub_vecs.shape[0]:
            return sims.mean(axis=1)
        part = np.partition(sims, sims.shape[1] - kk, axis=1)[:, -kk:]
        return part.mean(axis=1)

    def score_contrastive(
        self,
        queries: np.ndarray,
        k: int = 5,
        alpha: float = 1.0,
        txt_weight: float = 0.0,
        allowed_sources: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Compute S_rag(t) = TopKMean(sim(q_t, D_abn)) - alpha * TopKMean(sim(q_t, D_norm))."""
        if self.abnormal_vis.ntotal == 0 or self.normal_vis.ntotal == 0:
            raise RuntimeError("RAG store must contain both abnormal and normal embeddings to score")
        q = l2_normalize(queries)
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dim {q.shape[1]} != index dim {self.dim}")

        if allowed_sources is not None:
            allowed = set(allowed_sources)
            abn_keep = [i for i, r in enumerate(self.records) if r.source in allowed]
            norm_keep = [i for i, s in enumerate(self.normal_sources) if s in allowed]
            abn_score = self._filtered_topk_mean(self.abnormal_vis, q, k, abn_keep)
            if txt_weight > 0.0 and self.abnormal_txt is not None and self.abnormal_txt.ntotal > 0:
                txt_score = self._filtered_topk_mean(self.abnormal_txt, q, k, abn_keep)
                abn_score = (1.0 - txt_weight) * abn_score + txt_weight * txt_score
            norm_score = self._filtered_topk_mean(self.normal_vis, q, k, norm_keep)
            return (abn_score - alpha * norm_score).astype(np.float64)

        k_abn = min(max(1, k), self.abnormal_vis.ntotal)
        k_norm = min(max(1, k), self.normal_vis.ntotal)

        abn_sims, _ = self.abnormal_vis.search(q, k_abn)
        abn_score = abn_sims.mean(axis=1)

        if txt_weight > 0.0 and self.abnormal_txt is not None and self.abnormal_txt.ntotal > 0:
            k_txt = min(max(1, k), self.abnormal_txt.ntotal)
            txt_sims, _ = self.abnormal_txt.search(q, k_txt)
            txt_score = txt_sims.mean(axis=1)
            abn_score = (1.0 - txt_weight) * abn_score + txt_weight * txt_score

        norm_sims, _ = self.normal_vis.search(q, k_norm)
        norm_score = norm_sims.mean(axis=1)
        return (abn_score - alpha * norm_score).astype(np.float64)

    def retrieve_precedents(
        self,
        query: np.ndarray,
        top_k: int = 5,
        use_text: bool = False,
        allowed_sources: Sequence[str] | None = None,
    ) -> list[PastEventMatch]:
        """Retrieve Top-K historical PastEvent precedents for a single query embedding (D,) or (1, D)."""
        if self.abnormal_vis.ntotal == 0:
            return []
        q = l2_normalize(query)
        if q.shape[0] != 1:
            q = l2_normalize(q.mean(axis=0, keepdims=True))
        if q.shape[1] != self.dim:
            raise ValueError(f"Query dim {q.shape[1]} != index dim {self.dim}")

        index = self.abnormal_txt if (use_text and self.abnormal_txt is not None) else self.abnormal_vis
        modality = "text" if (use_text and self.abnormal_txt is not None) else "visual"

        if allowed_sources is not None:
            allowed = set(allowed_sources)
            keep = [i for i, r in enumerate(self.records) if r.source in allowed]
            if not keep:
                return []
            all_vecs = index.reconstruct_n(0, index.ntotal)
            sims = (q @ all_vecs[keep].T)[0]
            order = np.argsort(sims)[::-1][: min(max(1, top_k), len(keep))]
            return [
                PastEventMatch(record=self.records[keep[int(pos)]], similarity=float(sims[int(pos)]), modality=modality)
                for pos in order
            ]

        k = min(max(1, top_k), index.ntotal)
        sims, idxs = index.search(q, k)

        matches: list[PastEventMatch] = []
        for sim, idx in zip(sims[0], idxs[0]):
            if idx < 0 or idx >= len(self.records):
                continue
            matches.append(PastEventMatch(record=self.records[int(idx)], similarity=float(sim), modality=modality))
        return matches

    def add_event(
        self,
        vis_emb: np.ndarray,
        record: PastEventRecord,
        txt_emb: np.ndarray | None = None,
    ) -> int:
        """Online memory feedback: append a newly confirmed incident to the RAG store."""
        v = l2_normalize(vis_emb)
        if v.shape != (1, self.dim):
            raise ValueError(f"Expected vis_emb shape (1, {self.dim}), got {v.shape}")
        if self.abnormal_txt is not None:
            if txt_emb is None:
                raise ValueError("Store has abnormal_txt index; txt_emb must be provided")
            t = l2_normalize(txt_emb)
            if t.shape != (1, self.dim):
                raise ValueError(f"Expected txt_emb shape (1, {self.dim}), got {t.shape}")
            self.abnormal_txt.add(t)

        new_idx = self.abnormal_vis.ntotal
        self.abnormal_vis.add(v)
        updated = PastEventRecord(
            past_event_id=record.past_event_id,
            video_id=record.video_id,
            class_label=record.class_label,
            t_start=record.t_start,
            t_end=record.t_end,
            mil_score=record.mil_score,
            vis_emb_idx=new_idx,
            caption_en=record.caption_en,
            caption_vi=record.caption_vi,
            source=record.source,
        )
        self.records.append(updated)
        return new_idx

    def save(self, out_dir: str | Path) -> Path:
        """Atomically save FAISS indexes and metadata JSONL to out_dir."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)

        def _write_idx(index: faiss.Index, path: Path) -> None:
            tmp = path.with_name(path.name + ".tmp")
            faiss.write_index(index, str(tmp))
            os.replace(tmp, path)

        _write_idx(self.abnormal_vis, d / "abnormal_vis.faiss")
        _write_idx(self.normal_vis, d / "normal_vis.faiss")
        if self.abnormal_txt is not None:
            _write_idx(self.abnormal_txt, d / "abnormal_txt.faiss")

        meta_path = d / "metadata.jsonl"
        tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        os.replace(tmp_meta, meta_path)

        ns_path = d / "normal_sources.json"
        tmp_ns = ns_path.with_name(ns_path.name + ".tmp")
        with open(tmp_ns, "w", encoding="utf-8") as f:
            json.dump(self.normal_sources, f, ensure_ascii=False)
        os.replace(tmp_ns, ns_path)
        return d

    @classmethod
    def load(cls, in_dir: str | Path) -> "MultimodalRAGStore":
        """Load FAISS indexes and metadata JSONL from in_dir."""
        d = Path(in_dir)
        abn_vis = faiss.read_index(str(d / "abnormal_vis.faiss"))
        norm_vis = faiss.read_index(str(d / "normal_vis.faiss"))
        txt_path = d / "abnormal_txt.faiss"
        abn_txt = faiss.read_index(str(txt_path)) if txt_path.is_file() else None

        records: list[PastEventRecord] = []
        with open(d / "metadata.jsonl", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(PastEventRecord(**json.loads(line)))

        ns_path = d / "normal_sources.json"
        if ns_path.is_file():
            with open(ns_path, encoding="utf-8-sig") as f:
                normal_sources = list(json.load(f))
        else:
            normal_sources = ["ucf_train_kb"] * norm_vis.ntotal

        return cls(
            dim=abn_vis.d,
            abnormal_vis=abn_vis,
            normal_vis=norm_vis,
            abnormal_txt=abn_txt,
            records=records,
            normal_sources=normal_sources,
        )


def fuse_temp_rag(
    s_temp: np.ndarray,
    s_rag: np.ndarray,
    w1: float = 0.7,
    w2: float = 0.3,
    rag_temp: float = 0.1,
) -> np.ndarray:
    """Calibrated continuous fusion of TemporalMIL probability S_temp and contrastive S_rag.

    Maps S_rag through sigmoid(s_rag / rag_temp) into (0, 1) so both branches share scale.
    """
    st = np.asarray(s_temp, dtype=np.float64)
    sr = np.asarray(s_rag, dtype=np.float64)
    if st.shape != sr.shape:
        raise ValueError(f"Shape mismatch: s_temp={st.shape} vs s_rag={sr.shape}")
    if not (np.isfinite(st).all() and np.isfinite(sr).all()):
        raise ValueError("s_temp or s_rag contains NaN/Inf")
    if rag_temp <= 0:
        raise ValueError("rag_temp must be > 0")
    sr_prob = 1.0 / (1.0 + np.exp(-np.clip(sr / rag_temp, -60.0, 60.0)))
    denom = w1 + w2
    if denom <= 0:
        raise ValueError("w1 + w2 must be > 0")
    return (w1 * st + w2 * sr_prob) / denom
