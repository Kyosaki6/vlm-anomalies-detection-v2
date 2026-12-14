# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pytest

from vad.graph.graphrag import SurveillanceGraphRAG
from vad.rag.store import MultimodalRAGStore, PastEventMatch, PastEventRecord


def test_graphrag_has_riot_sop_and_cues():
    g = SurveillanceGraphRAG()
    assert ("event", "Riot") in g.graph
    assert g.verify_sop_coverage() == []
    rec = PastEventRecord("x1", "xd_label_B4-0-0", "Riot", 0.0, 6.0, 0.9, 0, source="xd_train_kb")
    pkt = g.build_context_packet([PastEventMatch(record=rec, similarity=0.95)], zone="default", hour=12)
    assert "Riot" in pkt.top_event_types
    assert len(pkt.visual_cues) >= 3
    assert len(pkt.handling_sop_en) >= 1 and len(pkt.handling_sop_vi) >= 1


def test_rag_store_allowed_sources_filters_both_abn_and_norm_and_legacy_load(tmp_path):
    abn = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    norm = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    recs = [
        PastEventRecord("u1", "Fight001", "Fighting", 0.0, 6.0, 0.9, 0, source="ucf_train_kb"),
        PastEventRecord("x1", "xd_label_B4-0-0", "Riot", 0.0, 6.0, 0.9, 1, source="xd_train_kb"),
    ]
    store = MultimodalRAGStore.build(
        abnormal_vis_embs=abn,
        records=recs,
        normal_vis_embs=norm,
        normal_sources=["ucf_train_kb", "xd_train_kb"],
    )
    store.save(tmp_path / "rag")
    loaded = MultimodalRAGStore.load(tmp_path / "rag")
    assert loaded.normal_sources == ["ucf_train_kb", "xd_train_kb"]

    q = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)  # exact match to XD abnormal
    hits_xd = loaded.retrieve_precedents(q, top_k=5, allowed_sources=["xd_train_kb"])
    assert [h.record.past_event_id for h in hits_xd] == ["x1"]

    s_ucf = loaded.score_contrastive(q, k=1, alpha=1.0, allowed_sources=["ucf_train_kb"])
    s_xd = loaded.score_contrastive(q, k=1, alpha=1.0, allowed_sources=["xd_train_kb"])
    assert s_xd[0] > s_ucf[0]

    with pytest.raises(ValueError):
        loaded.score_contrastive(q, k=1, allowed_sources=["nonexistent_source"])

    # Legacy index without normal_sources.json loads cleanly
    (tmp_path / "rag" / "normal_sources.json").unlink()
    legacy = MultimodalRAGStore.load(tmp_path / "rag")
    assert legacy.normal_sources == ["ucf_train_kb", "ucf_train_kb"]
