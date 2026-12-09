# -*- coding: utf-8 -*-
"""Unit tests for vad/rag/store.py and scripts/mine_rag_kb.py (CPU-only)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.mine_rag_kb import mine_rag_knowledge_base
from vad.embed.cache import save_embeddings
from vad.models.temporal_mil import TemporalMILModel
from vad.rag.store import (
    MultimodalRAGStore,
    PastEventRecord,
    fuse_temp_rag,
    mine_peak_windows,
)


def test_mine_peak_windows_non_overlapping():
    scores = np.array([0.1, 0.9, 0.85, 0.2, 0.1, 0.8, 0.75, 0.1, 0.1, 0.6])
    peaks = mine_peak_windows(scores, sample_fps=1.0, max_peaks=3, window_s=3.0, min_score=0.5)
    assert len(peaks) >= 2
    # Check non-overlap
    for i in range(len(peaks)):
        for j in range(i + 1, len(peaks)):
            s1, e1, _ = peaks[i]
            s2, e2, _ = peaks[j]
            assert e1 <= s2 or e2 <= s1


def test_rag_store_contrastive_scoring_and_save_load(tmp_path: Path):
    dim = 16
    abn_dir = np.zeros(dim, dtype=np.float32)
    abn_dir[0] = 1.0
    norm_dir = np.zeros(dim, dtype=np.float32)
    norm_dir[1] = 1.0

    rng = np.random.default_rng(0)
    abn_embs = abn_dir[None, :] + 0.05 * rng.normal(size=(6, dim)).astype(np.float32)
    norm_embs = norm_dir[None, :] + 0.05 * rng.normal(size=(10, dim)).astype(np.float32)
    txt_embs = abn_dir[None, :] + 0.05 * rng.normal(size=(6, dim)).astype(np.float32)

    records = [
        PastEventRecord(
            past_event_id=f"Robbery00{i}_p0",
            video_id=f"Robbery00{i}",
            class_label="Robbery",
            t_start=1.0,
            t_end=7.0,
            mil_score=0.9,
            vis_emb_idx=i,
            caption_en="Armed robbery at counter",
            caption_vi="Cướp có vũ trang tại quầy",
        )
        for i in range(6)
    ]

    store = MultimodalRAGStore.build(abn_embs, records, norm_embs, abnormal_txt_embs=txt_embs)
    store.save(tmp_path / "rag")
    loaded = MultimodalRAGStore.load(tmp_path / "rag")

    queries = np.stack([abn_dir, norm_dir], axis=0)
    s_rag = loaded.score_contrastive(queries, k=3, alpha=1.0, txt_weight=0.3)
    assert s_rag[0] > 0.5
    assert s_rag[1] < -0.5

    hits = loaded.retrieve_precedents(abn_dir, top_k=3)
    assert len(hits) == 3
    assert hits[0].record.class_label == "Robbery"
    assert hits[0].similarity > 0.9

    # Online feedback add_event
    new_rec = PastEventRecord("Live001_p0", "Live001", "Fighting", 0.0, 5.0, 0.95, -1, "Fight", "Đánh nhau", "live")
    new_idx = loaded.add_event(abn_dir, new_rec, txt_emb=abn_dir)
    assert new_idx == 6
    assert len(loaded.records) == 7


def test_rag_store_rejects_leakage_and_nan():
    embs = np.eye(4, dtype=np.float32)
    recs = [PastEventRecord(f"v{i}", f"TestVid{i}", "Arson", 0.0, 4.0, 0.8, i) for i in range(4)]
    with pytest.raises(ValueError, match="leakage|Leakage"):
        MultimodalRAGStore.build(embs, recs, embs, forbidden_video_ids={"TestVid2"})

    bad = embs.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        MultimodalRAGStore.build(bad, recs, embs)


def test_fuse_temp_rag_bounds():
    st = np.array([0.2, 0.8])
    sr = np.array([-0.5, 0.5])
    fused = fuse_temp_rag(st, sr, w1=0.7, w2=0.3, rag_temp=0.1)
    assert fused.shape == (2,)
    assert 0.0 <= fused[0] < fused[1] <= 1.0


def test_mine_rag_kb_end_to_end(tmp_path: Path):
    dim = 16
    model = TemporalMILModel(in_dim=dim, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    ckpt = tmp_path / "mil.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"in_dim": dim, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0,
                       "model_id": "fake/siglip2", "fps": 2.0, "debias_beta": 0.5},
        },
        ckpt,
    )
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(7)
    save_embeddings(rng.normal(size=(20, dim)).astype(np.float32), "fake/siglip2", "Arson001", 2.0, cache_dir)
    save_embeddings(rng.normal(size=(20, dim)).astype(np.float32), "fake/siglip2", "Normal001", 2.0, cache_dir)

    kb_csv = tmp_path / "train_kb.csv"
    with open(kb_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerow({"video_id": "Arson001", "path": "Arson/Arson001.mp4", "dataset": "ucf", "split": "train_kb", "n_frames": 300, "fps": 30.0})
        w.writerow({"video_id": "Normal001", "path": "Normal/Normal001.mp4", "dataset": "ucf", "split": "train_kb", "n_frames": 300, "fps": 30.0})

    test_csv = tmp_path / "test.csv"
    with open(test_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path"])
        w.writeheader()
        w.writerow({"video_id": "OtherTest001", "path": "x.mp4"})

    store = mine_rag_knowledge_base(
        checkpoint_path=ckpt,
        train_kb_manifest=kb_csv,
        test_manifest=test_csv,
        cache_dir=cache_dir,
        out_dir=tmp_path / "rag_out",
        max_peaks_per_video=2,
        window_s=3.0,
        n_normal_clusters=4,
        n_hard_normals=3,
        device="cpu",
    )
    assert store.abnormal_vis.ntotal >= 1
    assert store.normal_vis.ntotal == 7  # 4 clusters + 3 hard normals
    assert (tmp_path / "rag_out" / "abnormal_vis.faiss").is_file()
    assert (tmp_path / "rag_out" / "normal_vis.faiss").is_file()
    assert (tmp_path / "rag_out" / "metadata.jsonl").is_file()
