# -*- coding: utf-8 -*-
"""Unit tests for vad/io/stream.py live ring-buffer & single-image mode (CPU-only)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from vad.graph.graphrag import SurveillanceGraphRAG
from vad.io.stream import LiveStreamEngine, OnlineRingBuffer
from vad.models.temporal_mil import TemporalMILModel
from vad.rag.store import MultimodalRAGStore, PastEventRecord
from vad.verify.qwen3_soft import Qwen3SoftVerifier


def test_online_ring_buffer_capacity_and_debias():
    buf = OnlineRingBuffer(max_len=4, dim=8)
    for i in range(6):
        v = np.ones(8, dtype=np.float32) * (i + 1)
        v[0] += 0.5 * i
        buf.push(timestamp_s=i * 0.5, embedding=v, frame=f"f{i}")
    assert len(buf) == 4
    debiased = buf.debiased_embeddings(beta=0.5)
    assert debiased.shape == (4, 8)
    assert np.allclose(np.linalg.norm(debiased, axis=-1), 1.0, atol=1e-5)
    assert buf.recent_frames(2) == ["f2", "f5"]


def test_live_stream_engine_triggers_vlm_with_cooldown_and_single_image():
    dim = 16
    torch.manual_seed(0)
    model = TemporalMILModel(in_dim=dim, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    model.eval()

    abn = np.zeros((4, dim), dtype=np.float32)
    abn[:, 0] = 1.0
    norm = np.zeros((4, dim), dtype=np.float32)
    norm[:, 1] = 1.0
    recs = [PastEventRecord(f"Robbery00{i}_p0", f"Robbery00{i}", "Robbery", 1.0, 7.0, 0.9, i) for i in range(4)]
    rag = MultimodalRAGStore.build(abn, recs, norm)
    grag = SurveillanceGraphRAG()
    grag.add_past_events(recs)

    vlm_calls = {"logits": 0, "json": 0}

    def mock_logits(s, u, frames):
        vlm_calls["logits"] += 1
        return 2.5, -1.5

    def mock_json(s, u, frames):
        vlm_calls["json"] += 1
        return json.dumps({
            "event_type": "Robbery",
            "caption": "Suspect threatens clerk at counter.",
            "matched_past_events": ["Robbery000_p0"],
            "visual_cues_confirmed": ["weapon_pointed_at_clerk_or_victim"],
            "handling_plan": ["Trigger silent police alarm"],
        })

    verifier = Qwen3SoftVerifier(logit_runner=mock_logits, json_runner=mock_json)
    engine = LiveStreamEngine(
        mil_model=model,
        rag_store=rag,
        graphrag=grag,
        vlm_verifier=verifier,
        trigger_threshold=0.0,  # force trigger to test full pipeline + cooldown
        cooldown_s=5.0,
        zone="market",
        hour=23,
    )

    r1 = engine.process_frame(timestamp_s=1.0, frame="img1", embedding=abn[0])
    assert r1.triggered_vlm is True
    assert r1.p_vlm is not None and r1.p_vlm > 0.9
    assert r1.context_packet is not None
    assert r1.explanation is not None and r1.explanation.event_type.value == "Robbery"
    assert vlm_calls["logits"] == 1

    # Within cooldown (t=3.0s < 1.0 + 5.0) -> should NOT re-trigger VLM
    r2 = engine.process_frame(timestamp_s=3.0, frame="img2", embedding=abn[0])
    assert r2.triggered_vlm is False
    assert vlm_calls["logits"] == 1

    # Single image mode works statelessly
    r_img = engine.score_single_image(image="snap.jpg", embedding=abn[0])
    assert r_img.triggered_vlm is True
    assert vlm_calls["logits"] == 2
