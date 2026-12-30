# -*- coding: utf-8 -*-
"""Offline CPU unit tests for scripts/eval_c3_soft_vlm.py (adaptive burst zoom & cache fingerprint)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eval_c3_soft_vlm import evaluate_c3_soft_vlm
from vad.datasets.ucf_crime import Annotation
from vad.embed.cache import save_embeddings
from vad.graph.graphrag import SurveillanceGraphRAG
from vad.rag.store import MultimodalRAGStore, PastEventRecord
from vad.verify.qwen3_soft import Qwen3SoftVerifier


class _FixedScoreModel(torch.nn.Module):
    def __init__(self, probs: np.ndarray):
        super().__init__()
        p = np.clip(probs, 1e-5, 1.0 - 1e-5)
        self._logits = torch.tensor(np.log(p / (1.0 - p)), dtype=torch.float32)

    def forward(self, x: torch.Tensor, mask=None, domain_ids=None, **kwargs):
        b, t, _ = x.shape
        logits = self._logits[:t].unsqueeze(0).expand(b, -1).to(x.device)
        return logits, x


def _make_fixture(tmp_path: Path):
    # 60 snippets @ 2 fps = 30 s video with a clear peak around 15.0 s (idx 30)
    probs = np.full(60, 0.05, dtype=np.float32)
    probs[20:44] = 0.65
    probs[30] = 0.95

    cache_dir = tmp_path / "cache"
    embs = np.ones((len(probs), 8), dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    save_embeddings(embs, "test-model", "Assault001_x264", 2.0, cache_dir=cache_dir)

    rag = MultimodalRAGStore.build(
        embs[:1],
        [PastEventRecord("Train001_p0", "Train001", "Assault", 0.0, 2.0, 0.9, 0)],
        embs[:1],
    )
    grag = SurveillanceGraphRAG()
    grag.add_past_events(rag.records)

    verifier = Qwen3SoftVerifier(logit_runner=lambda s, u, f: (2.0, -2.0), prompt_domain="cctv")
    model = _FixedScoreModel(probs)
    test_rows = [{"video_id": "Assault001_x264", "n_frames": len(probs) * 15, "fps": 30.0}]
    video_paths = {"Assault001_x264": str(tmp_path / "fake.mp4")}
    annotations = {
        "Assault001_x264": Annotation(
            video_id="Assault001_x264",
            label="Assault",
            segments=((300, 600),),
        )
    }
    return model, rag, grag, verifier, test_rows, video_paths, annotations, cache_dir


def test_adaptive_burst_zoom_cache_fingerprint_mismatch_and_sampling(tmp_path: Path):
    model, rag, grag, verifier, rows, vpaths, anns, cache_dir = _make_fixture(tmp_path)
    cache_uniform = tmp_path / "verdicts_uniform.jsonl"
    seen_uniform: list[tuple[float, ...]] = []

    res_u = evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag,
        graphrag=grag,
        verifier=verifier,
        test_rows=rows,
        video_paths=vpaths,
        annotations=anns,
        model_id="test-model",
        sample_fps=2.0,
        cache_dir=cache_dir,
        verdict_cache_path=cache_uniform,
        weights=(0.8, 0.0, 0.2),
        trigger_threshold=0.5,
        adaptive_burst_zoom=False,
        clip_loader=lambda vp, ts: (seen_uniform.append(ts) or ["f"] * len(ts)),
        n_bootstraps=10,
    )
    assert res_u["clips_evaluated"] >= 1
    assert len(seen_uniform) >= 1

    meta_u = json.loads(cache_uniform.with_name(cache_uniform.name + ".meta.json").read_text(encoding="utf-8-sig"))
    assert meta_u["adaptive_burst_zoom"] is False

    # Reusing the uniform cache with adaptive_burst_zoom=True MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="adaptive_burst_zoom"):
        evaluate_c3_soft_vlm(
            model=model,
            rag_store=rag,
            graphrag=grag,
            verifier=verifier,
            test_rows=rows,
            video_paths=vpaths,
            annotations=anns,
            model_id="test-model",
            sample_fps=2.0,
            cache_dir=cache_dir,
            verdict_cache_path=cache_uniform,
            weights=(0.8, 0.0, 0.2),
            trigger_threshold=0.5,
            adaptive_burst_zoom=True,
            clip_loader=lambda vp, ts: ["f"] * len(ts),
            n_bootstraps=10,
        )

    # Fresh cache with adaptive_burst_zoom=True concentrates timestamps around peak (~15.25s)
    cache_burst = tmp_path / "verdicts_burst.jsonl"
    seen_burst: list[tuple[float, ...]] = []
    res_b = evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag,
        graphrag=grag,
        verifier=verifier,
        test_rows=rows,
        video_paths=vpaths,
        annotations=anns,
        model_id="test-model",
        sample_fps=2.0,
        cache_dir=cache_dir,
        verdict_cache_path=cache_burst,
        weights=(0.8, 0.0, 0.2),
        trigger_threshold=0.5,
        adaptive_burst_zoom=True,
        clip_loader=lambda vp, ts: (seen_burst.append(ts) or ["f"] * len(ts)),
        n_bootstraps=10,
    )
    assert res_b["clips_evaluated"] >= 1
    assert len(seen_burst) >= 1
    assert seen_burst[0] != seen_uniform[0]
    assert len(seen_burst[0]) == len(seen_uniform[0])
    assert list(seen_burst[0]) == sorted(seen_burst[0])

    meta_b = json.loads(cache_burst.with_name(cache_burst.name + ".meta.json").read_text(encoding="utf-8-sig"))
    assert meta_b["adaptive_burst_zoom"] is True

    # Reverse mismatch: reusing burst cache with adaptive_burst_zoom=False MUST also fail
    with pytest.raises(RuntimeError, match="adaptive_burst_zoom"):
        evaluate_c3_soft_vlm(
            model=model,
            rag_store=rag,
            graphrag=grag,
            verifier=verifier,
            test_rows=rows,
            video_paths=vpaths,
            annotations=anns,
            model_id="test-model",
            sample_fps=2.0,
            cache_dir=cache_dir,
            verdict_cache_path=cache_burst,
            weights=(0.8, 0.0, 0.2),
            trigger_threshold=0.5,
            adaptive_burst_zoom=False,
            clip_loader=lambda vp, ts: ["f"] * len(ts),
            n_bootstraps=10,
        )


def test_c3_soft_vlm_forwards_aux_and_person_features_for_v8_multistream(tmp_path: Path):
    """Important #2: evaluate_c3_soft_vlm must forward aux_feats and person_feats to multi-stream v8 models."""
    from vad.models.temporal_mil import TemporalMILModel
    from vad.embed.cache import save_embeddings

    cache_dir = tmp_path / "cache"
    aux_dir = tmp_path / "aux"
    pc_dir = tmp_path / "pc"
    aux_dir.mkdir(); pc_dir.mkdir()

    vid = "Arson001_x264"
    save_embeddings(np.ones((10, 8), dtype=np.float32), "test-model", vid, 2.0, cache_dir)
    np.save(aux_dir / f"{vid}.npy", np.ones((10, 4), dtype=np.float32))
    np.save(pc_dir / f"{vid}.npy", np.ones((10, 6), dtype=np.float32))

    seen_shapes: list[tuple[tuple[int, ...] | None, tuple[int, ...] | None]] = []

    class _SpyV8Model(TemporalMILModel):
        def forward(self, x, *args, aux_feats=None, person_feats=None, **kwargs):
            seen_shapes.append((
                tuple(aux_feats.shape) if aux_feats is not None else None,
                tuple(person_feats.shape) if person_feats is not None else None,
            ))
            return super().forward(x, *args, aux_feats=aux_feats, person_feats=person_feats, **kwargs)

    model = _SpyV8Model(in_dim=8, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, aux_dim=4, person_crop_dim=6)
    embs = np.ones((10, 8), dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    rag = MultimodalRAGStore.build(
        embs[:1],
        [PastEventRecord("Train001_p0", "Train001", "Arson", 0.0, 2.0, 0.9, 0)],
        embs[:1],
    )
    grag = SurveillanceGraphRAG()
    grag.add_past_events(rag.records)
    verifier = Qwen3SoftVerifier(logit_runner=lambda s, u, f: (3.0, -3.0), prompt_domain="cctv")
    rows = [{"video_id": vid, "n_frames": 150, "fps": 30.0}]
    vpaths = {vid: str(tmp_path / f"{vid}.mp4")}
    anns = {vid: Annotation(video_id=vid, label="Arson", segments=((30, 90),))}

    evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag,
        graphrag=grag,
        verifier=verifier,
        test_rows=rows,
        video_paths=vpaths,
        annotations=anns,
        model_id="test-model",
        sample_fps=2.0,
        cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_v8.jsonl",
        weights=(0.8, 0.0, 0.2),
        trigger_threshold=0.99,
        aux_feature_dirs=[aux_dir],
        aux_dims=[4],
        person_crop_dir=pc_dir,
        person_crop_dim=6,
        clip_loader=lambda vp, ts: ["f"] * len(ts),
        n_bootstraps=10,
    )
    assert seen_shapes == [((1, 10, 4), (1, 10, 6))]

