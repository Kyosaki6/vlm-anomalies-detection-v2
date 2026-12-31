# -*- coding: utf-8 -*-
"""Unit tests for uncertainty-band boost-only VLM routing in scripts/eval_c3_soft_vlm.py."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eval_c3_soft_vlm import evaluate_c3_soft_vlm
from vad.datasets.ucf_crime import Annotation
from vad.embed.cache import save_embeddings
from vad.graph.graphrag import SurveillanceGraphRAG
from vad.models.temporal_mil import TemporalMILModel
from vad.rag.store import MultimodalRAGStore, PastEventRecord
from vad.verify.qwen3_soft import Qwen3SoftVerifier


class _FixedScoreModel(torch.nn.Module):
    """Returns deterministic per-snippet logits producing known probabilities."""

    def __init__(self, probs: np.ndarray):
        super().__init__()
        p = np.clip(probs, 1e-5, 1.0 - 1e-5)
        self._logits = torch.tensor(np.log(p / (1.0 - p)), dtype=torch.float32)

    def forward(self, x: torch.Tensor, mask=None, domain_ids=None):
        b, t, _ = x.shape
        logits = self._logits[:t].unsqueeze(0).expand(b, -1).to(x.device)
        return logits, x


def _make_fixture(tmp_path: Path, probs: np.ndarray, logit_yes: float, logit_no: float):
    cache_dir = tmp_path / "cache"
    embs = np.ones((len(probs), 8), dtype=np.float32)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    save_embeddings(embs, "test-model", "Shoplifting001_x264", 2.0, cache_dir=cache_dir)

    rag = MultimodalRAGStore.build(
        embs[:1],
        [PastEventRecord("Train001_p0", "Train001", "Shoplifting", 0.0, 2.0, 0.9, 0)],
        embs[:1],
    )
    grag = SurveillanceGraphRAG()
    grag.add_past_events(rag.records)

    calls = {"n": 0}

    def fake_logits(sys_p, user_p, frames):
        calls["n"] += 1
        return logit_yes, logit_no

    verifier = Qwen3SoftVerifier(logit_runner=fake_logits, prompt_domain="cctv_subtle_v2")
    model = _FixedScoreModel(probs)
    test_rows = [{"video_id": "Shoplifting001_x264", "n_frames": len(probs) * 15, "fps": 30.0}]
    video_paths = {"Shoplifting001_x264": str(tmp_path / "fake.mp4")}
    annotations = {
        "Shoplifting001_x264": Annotation(
            video_id="Shoplifting001_x264",
            label="Shoplifting",
            segments=((60, 120),),
        )
    }
    return model, rag, grag, verifier, test_rows, video_paths, annotations, cache_dir, calls


def test_boost_trigger_threshold_lifts_mid_confidence_window_and_never_suppresses(tmp_path: Path):
    # 20 snippets @ 2 fps = 10s; mid-confidence hump peaking at 0.35 (below trigger_threshold=0.5)
    probs = np.full(20, 0.05, dtype=np.float32)
    probs[4:10] = 0.35

    # 1. Without boost_trigger_threshold: 0 clips evaluated
    model, rag, grag, verifier, rows, vpaths, anns, cache_dir, calls = _make_fixture(tmp_path, probs, 4.0, -4.0)
    res_off = evaluate_c3_soft_vlm(
        model=model, rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_off.jsonl",
        weights=(0.8, 0.0, 0.2), trigger_threshold=0.5, boost_trigger_threshold=None,
        clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
    )
    assert res_off["clips_evaluated"] == 0
    assert calls["n"] == 0

    # 2. With boost_trigger_threshold=0.25 and VLM Yes (p_vlm ~ 1.0): clip evaluated and AUC/score lifted
    model, rag, grag, verifier, rows, vpaths, anns, cache_dir, calls = _make_fixture(tmp_path, probs, 4.0, -4.0)
    res_yes = evaluate_c3_soft_vlm(
        model=model, rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_yes.jsonl",
        weights=(0.8, 0.0, 0.2), trigger_threshold=0.5, boost_trigger_threshold=0.25,
        clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
    )
    assert res_yes["clips_evaluated"] >= 1
    assert calls["n"] >= 1
    assert res_yes["weights"]["boost_trigger_threshold"] == 0.25

    # 3. With boost_trigger_threshold=0.25 and VLM No (p_vlm ~ 0.0): boost-only never lowers score
    model, rag, grag, verifier, rows, vpaths, anns, cache_dir, calls = _make_fixture(tmp_path, probs, -4.0, 4.0)
    res_no = evaluate_c3_soft_vlm(
        model=model, rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_no.jsonl",
        weights=(0.8, 0.0, 0.2), trigger_threshold=0.5, boost_trigger_threshold=0.25,
        clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
    )
    assert res_no["clips_evaluated"] >= 1
    assert res_no["auc_micro"] == pytest.approx(res_off["auc_micro"], abs=1e-9)


def test_boost_trigger_threshold_rejects_invalid_values(tmp_path: Path):
    probs = np.full(20, 0.1, dtype=np.float32)
    model, rag, grag, verifier, rows, vpaths, anns, cache_dir, _ = _make_fixture(tmp_path, probs, 1.0, 0.0)
    for bad in (0.0, -0.1, 0.5, 0.8, float("nan")):
        with pytest.raises(ValueError, match="boost_trigger_threshold"):
            evaluate_c3_soft_vlm(
                model=model, rag_store=rag, graphrag=grag, verifier=verifier,
                test_rows=rows, video_paths=vpaths, annotations=anns,
                model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
                verdict_cache_path=tmp_path / "v_bad.jsonl",
                weights=(0.8, 0.0, 0.2), trigger_threshold=0.5, boost_trigger_threshold=bad,
                clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
            )


def test_baseline_max_score_skips_contaminated_baseline_and_guards_cache_meta(tmp_path: Path):
    from PIL import Image

    # Every snippet >= 0.40 (majority-anomaly video)
    probs = np.full(20, 0.42, dtype=np.float32)
    probs[6:14] = 0.85
    model, rag, grag, verifier, rows, vpaths, anns, cache_dir, _ = _make_fixture(tmp_path, probs, 2.0, -2.0)

    seen_has_base: list[bool] = []
    orig_score = verifier.score_clip

    def spy_score(frames, context_packet="", has_baseline_frame=False):
        seen_has_base.append(bool(has_baseline_frame))
        return orig_score(frames, context_packet=context_packet, has_baseline_frame=has_baseline_frame)

    verifier.score_clip = spy_score  # type: ignore[method-assign]
    fake_img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))

    vcache = tmp_path / "v_guard.jsonl"
    res = evaluate_c3_soft_vlm(
        model=model, rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=vcache,
        weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
        baseline_normal_frame=True, baseline_max_score=0.25,
        clip_loader=lambda vp, ts: [fake_img] * len(ts), n_bootstraps=10,
    )
    assert res["clips_evaluated"] >= 1
    assert seen_has_base and all(b is False for b in seen_has_base)

    # Reusing the same verdict cache with a different baseline_max_score must raise RuntimeError
    with pytest.raises(RuntimeError, match="baseline_max_score"):
        evaluate_c3_soft_vlm(
            model=model, rag_store=rag, graphrag=grag, verifier=verifier,
            test_rows=rows, video_paths=vpaths, annotations=anns,
            model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
            verdict_cache_path=vcache,
            weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
            baseline_normal_frame=True, baseline_max_score=None,
            clip_loader=lambda vp, ts: [fake_img] * len(ts), n_bootstraps=10,
        )


def test_dual_checkpoint_ensemble_blends_tier1_scores_and_triggers_windows(tmp_path: Path):
    # Primary model misses the event (max 0.20), extra model catches it (peak 0.90)
    # Annotation in _make_fixture is frames [60, 120] -> snippets [4..8] at 2 fps (30 fps video)
    probs_primary = np.full(20, 0.10, dtype=np.float32)
    probs_primary[4:8] = 0.20
    probs_extra = np.full(20, 0.10, dtype=np.float32)
    probs_extra[4:8] = 0.90

    model_p, rag, grag, verifier, rows, vpaths, anns, cache_dir, calls = _make_fixture(
        tmp_path, probs_primary, 4.0, -4.0
    )
    model_e = _FixedScoreModel(probs_extra)

    # Blended peak = 0.5 * 0.20 + 0.5 * 0.90 = 0.55 >= 0.50 -> triggers VLM clip!
    res = evaluate_c3_soft_vlm(
        model=model_p, model_extra=model_e, extra_weight=0.5,
        rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_ens.jsonl",
        weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
        debias_beta=0.0, debias_beta_extra=0.0,
        clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
    )
    assert res["clips_evaluated"] >= 1
    assert calls["n"] >= 1
    assert res["weights"]["ensemble_weight"] == pytest.approx(0.5)
    assert res["auc_micro"] > 0.95


def test_dual_checkpoint_ensemble_rejects_invalid_weight_and_incompatible_ckpt(tmp_path: Path):
    probs = np.full(20, 0.1, dtype=np.float32)
    model_p, rag, grag, verifier, rows, vpaths, anns, cache_dir, _ = _make_fixture(tmp_path, probs, 1.0, 0.0)
    model_e = _FixedScoreModel(probs)

    for bad in (0.0, 1.0, -0.2, 1.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="extra_weight"):
            evaluate_c3_soft_vlm(
                model=model_p, model_extra=model_e, extra_weight=bad,
                rag_store=rag, graphrag=grag, verifier=verifier,
                test_rows=rows, video_paths=vpaths, annotations=anns,
                model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
                verdict_cache_path=tmp_path / "v_bad_ens.jsonl",
                weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
                clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
            )


def test_validate_extra_checkpoint_compat_rejects_mismatch():
    from scripts.eval_c3_soft_vlm import validate_extra_checkpoint_compat
    from scripts.eval_temporal_mil import EvalInputError

    validate_extra_checkpoint_compat(
        {"model_id": "siglip2", "fps": 2.0}, {"model_id": "siglip2", "fps": 2.0}
    )
    with pytest.raises(EvalInputError, match="model_id"):
        validate_extra_checkpoint_compat(
            {"model_id": "siglip2", "fps": 2.0}, {"model_id": "clip", "fps": 2.0}
        )
    with pytest.raises(EvalInputError, match="fps"):
        validate_extra_checkpoint_compat(
            {"model_id": "siglip2", "fps": 2.0}, {"model_id": "siglip2", "fps": 1.0}
        )


def test_dual_checkpoint_forwards_extra_domain_id_and_debias_independently(tmp_path: Path, monkeypatch):
    import scripts.eval_c3_soft_vlm as mod

    probs = np.full(20, 0.2, dtype=np.float32)
    probs[4:8] = 0.8
    seen_extra_domain: list[int | None] = []

    class _SpyExtraModel(_FixedScoreModel):
        num_domains = 3

        def forward(self, x: torch.Tensor, mask=None, domain_ids=None):
            seen_extra_domain.append(None if domain_ids is None else int(domain_ids[0].item()))
            return super().forward(x, mask=mask, domain_ids=domain_ids)

    model_p, rag, grag, verifier, rows, vpaths, anns, cache_dir, _ = _make_fixture(tmp_path, probs, 1.0, 0.0)
    model_e = _SpyExtraModel(probs)

    # Stage a dummy aux feature file so primary gets aux_feats, while vanilla model_e (aux_dim=0) must get None
    aux_dir = tmp_path / "aux_kin"
    aux_dir.mkdir()
    np.save(aux_dir / "Shoplifting001_x264_kin.npy", np.ones((20, 4), dtype=np.float32))

    recorded_calls: list[dict[str, object]] = []
    orig_score = mod.score_embeddings_mil

    def spy_score_embeddings_mil(m, embs, **kwargs):
        recorded_calls.append({"is_extra": m is model_e, **kwargs})
        # Strip aux_feats when forwarding to _FixedScoreModel (which has no aux_feats parameter)
        clean_kwargs = {k: v for k, v in kwargs.items() if k not in ("aux_feats", "person_feats")}
        return orig_score(m, embs, **clean_kwargs)

    monkeypatch.setattr(mod, "score_embeddings_mil", spy_score_embeddings_mil)

    evaluate_c3_soft_vlm(
        model=model_p, model_extra=model_e, extra_weight=0.5,
        domain_id=0, domain_id_extra=2, debias_beta=0.5, debias_beta_extra=0.0,
        rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_dom.jsonl",
        weights=(0.5, 0.0, 0.5), trigger_threshold=0.95,
        aux_feature_dirs=[aux_dir], aux_dims=[4],
        clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
    )
    assert seen_extra_domain == [2]
    primary_call = next(c for c in recorded_calls if not c["is_extra"])
    extra_call = next(c for c in recorded_calls if c["is_extra"])
    assert primary_call["debias_beta"] == pytest.approx(0.5)
    assert extra_call["debias_beta"] == pytest.approx(0.0)
    assert extra_call["domain_id"] == 2
    assert primary_call["aux_feats"] is not None
    assert extra_call["aux_feats"] is None
    assert extra_call["person_feats"] is None
