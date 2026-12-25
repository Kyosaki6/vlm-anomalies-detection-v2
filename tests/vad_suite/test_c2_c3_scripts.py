# -*- coding: utf-8 -*-
"""Unit tests for scripts/caption_rag_kb.py, eval_c2_rag.py, and eval_c3_soft_vlm.py (CPU-only)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.caption_rag_kb import caption_and_index_rag_kb, parse_english_caption
from scripts.eval_c2_rag import main as eval_c2_main
from scripts.eval_c3_soft_vlm import evaluate_c3_soft_vlm
from vad.datasets.ucf_crime import Annotation
from vad.embed.cache import save_embeddings
from vad.graph.graphrag import SurveillanceGraphRAG
from vad.models.temporal_mil import TemporalMILModel
from vad.rag.store import MultimodalRAGStore, PastEventRecord
from vad.verify.qwen3_soft import Qwen3SoftVerifier


def _setup_mini_pipeline(tmp_path: Path, dim: int = 16):
    torch.manual_seed(0)
    model = TemporalMILModel(in_dim=dim, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    model.eval()
    ckpt = tmp_path / "mil.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {"in_dim": dim, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0,
                       "model_id": "fake/siglip2", "fps": 2.0, "debias_beta": 0.5},
        },
        ckpt,
    )

    abn = np.zeros((4, dim), dtype=np.float32)
    abn[:, 0] = 1.0
    norm = np.zeros((4, dim), dtype=np.float32)
    norm[:, 1] = 1.0
    recs = [PastEventRecord(f"TrainAbn{i}_p0", f"TrainAbn{i}", "Robbery", 1.0, 5.0, 0.9, i) for i in range(4)]
    rag_dir = tmp_path / "rag"
    MultimodalRAGStore.build(abn, recs, norm).save(rag_dir)

    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(7)
    for vid, base in [("ValAbn1", abn[0]), ("ValNorm1", norm[0]), ("TestAbn1", abn[0]), ("TestNorm1", norm[0])]:
        e = base[None, :] + 0.1 * rng.normal(size=(10, dim)).astype(np.float32)
        save_embeddings(e, "fake/siglip2", vid, 2.0, cache_dir)

    val_csv = tmp_path / "val.csv"
    with open(val_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerow({"video_id": "ValAbn1", "path": "Robbery/ValAbn1.mp4", "dataset": "ucf", "split": "val_tune", "n_frames": 150, "fps": 30.0})
        w.writerow({"video_id": "ValNorm1", "path": "Normal/ValNorm1.mp4", "dataset": "ucf", "split": "val_tune", "n_frames": 150, "fps": 30.0})

    test_csv = tmp_path / "test.csv"
    with open(test_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerow({"video_id": "TestAbn1", "path": "Robbery/TestAbn1.mp4", "dataset": "ucf", "split": "test", "n_frames": 150, "fps": 30.0})
        w.writerow({"video_id": "TestNorm1", "path": "Normal/TestNorm1.mp4", "dataset": "ucf", "split": "test", "n_frames": 150, "fps": 30.0})

    ann = tmp_path / "ann.txt"
    ann.write_text("TestAbn1.mp4 Robbery 30 89 -1 -1\nTestNorm1.mp4 Normal -1 -1 -1 -1\n", encoding="utf-8")

    kb_csv = tmp_path / "kb.csv"
    with open(kb_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path"])
        w.writeheader()
        for i in range(4):
            w.writerow({"video_id": f"TrainAbn{i}", "path": f"fake_{i}.mp4"})

    return model, ckpt, rag_dir, cache_dir, val_csv, test_csv, ann, kb_csv


def test_caption_rag_kb_resumable_and_builds_txt_index(tmp_path: Path):
    _, _, rag_dir, _, _, _, _, kb_csv = _setup_mini_pipeline(tmp_path)
    en = parse_english_caption('```json\n{"caption_en": "Armed robbery."}\n```')
    assert en == "Armed robbery."

    calls = {"n": 0}

    def mock_caption(cls_label, frames):
        calls["n"] += 1
        return f"Suspect commits {cls_label}"

    store = caption_and_index_rag_kb(
        rag_dir=rag_dir,
        train_kb_manifest=kb_csv,
        caption_runner=mock_caption,
        frame_loader=lambda p, s, e, n: ["f1", "f2"],
        text_embedder=lambda txts: np.ones((len(txts), 16), dtype=np.float32),
    )
    assert calls["n"] == 4
    assert store.abnormal_txt is not None and store.abnormal_txt.ntotal == 4

    # Re-running skips already-captioned records (resumable!)
    caption_and_index_rag_kb(
        rag_dir=rag_dir,
        train_kb_manifest=kb_csv,
        caption_runner=mock_caption,
        frame_loader=lambda p, s, e, n: ["f1", "f2"],
        text_embedder=lambda txts: np.ones((len(txts), 16), dtype=np.float32),
    )
    assert calls["n"] == 4


def test_eval_c2_rag_cli_end_to_end(tmp_path: Path):
    _, ckpt, rag_dir, cache_dir, val_csv, test_csv, ann, _ = _setup_mini_pipeline(tmp_path)
    out_json = tmp_path / "c2.json"
    rc = eval_c2_main([
        "--checkpoint", str(ckpt),
        "--rag-dir", str(rag_dir),
        "--val-manifest", str(val_csv),
        "--test-manifest", str(test_csv),
        "--annotations", str(ann),
        "--cache-dir", str(cache_dir),
        "--out", str(out_json),
        "--n-bootstraps", "20",
        "--device", "cpu",
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_videos"] == 2
    assert 0.0 <= payload["auc_micro"] <= 1.0
    assert payload["val_tune"]["n_val_videos"] == 2
    assert "per_class" in payload and "per_video" in payload
    assert "auc_macro_mean_per_video" in payload
    assert len(payload["per_video"]) == 2


def test_eval_c3_soft_vlm_caches_verdicts_and_fuses(tmp_path: Path):
    model, _, rag_dir, cache_dir, _, _, _, _ = _setup_mini_pipeline(tmp_path)
    rag = MultimodalRAGStore.load(rag_dir)
    grag = SurveillanceGraphRAG()
    grag.add_past_events(rag.records)

    calls = {"n": 0}

    def mock_logits(s, u, frames):
        calls["n"] += 1
        return 3.0, -1.0

    verifier = Qwen3SoftVerifier(logit_runner=mock_logits)
    test_rows = [
        {"video_id": "TestAbn1", "n_frames": 150, "fps": 30.0},
        {"video_id": "TestNorm1", "n_frames": 150, "fps": 30.0},
    ]
    annotations = {
        "TestAbn1": Annotation("TestAbn1", "Robbery", ((30, 89),)),
        "TestNorm1": Annotation("TestNorm1", "Normal", ()),
    }
    vcache = tmp_path / "verdicts.jsonl"
    res1 = evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag,
        graphrag=grag,
        verifier=verifier,
        test_rows=test_rows,
        video_paths={"TestAbn1": "a.mp4", "TestNorm1": "n.mp4"},
        annotations=annotations,
        model_id="fake/siglip2",
        sample_fps=2.0,
        cache_dir=cache_dir,
        verdict_cache_path=vcache,
        trigger_threshold=0.0,
        n_bootstraps=20,
        clip_loader=lambda p, ts: ["f1", "f2"],
    )
    assert res1["clips_evaluated"] >= 2
    assert res1["clips_newly_scored"] == calls["n"]
    assert 0.0 <= res1["auc_micro"] <= 1.0

    # Second run reuses verdict cache -> 0 new VLM calls!
    res2 = evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag,
        graphrag=grag,
        verifier=verifier,
        test_rows=test_rows,
        video_paths={"TestAbn1": "a.mp4", "TestNorm1": "n.mp4"},
        annotations=annotations,
        model_id="fake/siglip2",
        sample_fps=2.0,
        cache_dir=cache_dir,
        verdict_cache_path=vcache,
        trigger_threshold=0.0,
        n_bootstraps=20,
        clip_loader=lambda p, ts: ["f1", "f2"],
    )
    assert res2["clips_newly_scored"] == 0


def test_merge_verdict_caches_modes_and_validation(tmp_path: Path):
    import json
    import pytest
    from scripts.eval_c3_soft_vlm import merge_verdict_caches

    c1 = tmp_path / "cctv.jsonl"
    c2 = tmp_path / "subtle.jsonl"
    c1.write_text(
        json.dumps({"video_id": "v1", "start_s": 0.0, "end_s": 10.0, "p_vlm": 0.2}) + "\n"
        + json.dumps({"video_id": "v2", "start_s": 5.0, "end_s": 15.0, "p_vlm": 0.9}) + "\n",
        encoding="utf-8",
    )
    c2.write_text(
        json.dumps({"video_id": "v1", "start_s": 0.0, "end_s": 10.0, "p_vlm": 0.8}) + "\n"
        + json.dumps({"video_id": "v3", "start_s": 2.0, "end_s": 12.0, "p_vlm": 0.6}) + "\n",
        encoding="utf-8",
    )

    m_max = merge_verdict_caches([c1, c2], mode="max")
    assert set(m_max.keys()) == {"v1:0.000:10.000", "v2:5.000:15.000", "v3:2.000:12.000"}
    assert m_max["v1:0.000:10.000"].p_vlm == pytest.approx(0.8)
    assert m_max["v2:5.000:15.000"].p_vlm == pytest.approx(0.9)

    m_mean = merge_verdict_caches([c1, c2], mode="mean")
    assert m_mean["v1:0.000:10.000"].p_vlm == pytest.approx(0.5)

    m_min = merge_verdict_caches([c1, c2], mode="min")
    assert m_min["v1:0.000:10.000"].p_vlm == pytest.approx(0.2)

    with pytest.raises(ValueError, match="verdict_merge"):
        merge_verdict_caches([c1, c2], mode="median")

    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps({"video_id": "v1", "start_s": 0.0, "end_s": 10.0, "p_vlm": 1.5}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid p_vlm"):
        merge_verdict_caches([c1, bad], mode="max")


def test_mine_rag_kb_uses_vlm_pseudo_labels_to_localize_clean_anomaly_peaks(tmp_path: Path):
    from scripts.mine_rag_kb import mine_rag_knowledge_base

    model, ckpt, _, _, _, _, _, _ = _setup_mini_pipeline(tmp_path, dim=16)
    cache_dir = tmp_path / "mine_cache"
    pseudo_dir = tmp_path / "mine_pseudo"
    pseudo_dir.mkdir()

    # 40 snippets @ 2fps = 20s video. True anomaly is at 14s..18s (indices 28..35)
    e_abn = np.zeros((40, 16), dtype=np.float32)
    e_abn[:28, 1] = 1.0
    e_abn[28:36, 0] = 1.0
    e_abn[36:, 1] = 1.0
    save_embeddings(e_abn, "fake/siglip2", "Shoplifting001_x264", 2.0, cache_dir)
    pseudo = np.full(40, 0.05, dtype=np.float16)
    pseudo[28:36] = 0.96
    np.save(pseudo_dir / "Shoplifting001_x264.npy", pseudo)

    e_norm = np.zeros((40, 16), dtype=np.float32)
    e_norm[:, 1] = 1.0
    save_embeddings(e_norm, "fake/siglip2", "Normal_Videos001_x264", 2.0, cache_dir)

    kb_csv = tmp_path / "train_kb.csv"
    with open(kb_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "Shoplifting001_x264", "path": "Shoplifting/a.mp4", "dataset": "ucf_crime"})
        w.writerow({"video_id": "Normal_Videos001_x264", "path": "Normal/n.mp4", "dataset": "ucf_crime"})

    out_rag = tmp_path / "rag_v6"
    store = mine_rag_knowledge_base(
        checkpoint_path=ckpt,
        train_kb_manifest=kb_csv,
        out_dir=out_rag,
        cache_dir=cache_dir,
        max_peaks_per_video=1,
        window_s=4.0,
        n_normal_clusters=4,
        n_hard_normals=2,
        pseudo_label_dir=pseudo_dir,
        pseudo_blend=0.85,
        device="cpu",
    )
    assert len(store.records) == 1
    rec = store.records[0]
    assert rec.class_label == "Shoplifting"
    # Peak window must land around 14s..18s where VLM pseudo-label is 0.96
    assert 12.0 <= rec.t_start <= 16.5 and rec.t_end >= 16.0


def test_mine_rag_kb_min_pseudo_score_filters_low_confidence_secondary_peaks(tmp_path: Path):
    from scripts.mine_rag_kb import mine_rag_knowledge_base

    _, ckpt, _, _, _, _, _, _ = _setup_mini_pipeline(tmp_path, dim=16)
    cache_dir = tmp_path / "mine_cache2"
    pseudo_dir = tmp_path / "mine_pseudo2"
    pseudo_dir.mkdir()

    # 80 snippets @ 2fps = 40s video: one strong peak (0.95) at 4..8s, one weak bump (0.40) at 30..34s
    e_abn = np.zeros((80, 16), dtype=np.float32)
    e_abn[:, 1] = 1.0
    e_abn[8:16, 0] = 1.0
    save_embeddings(e_abn, "fake/siglip2", "Shoplifting002_x264", 2.0, cache_dir)
    pseudo = np.full(80, 0.05, dtype=np.float16)
    pseudo[8:16] = 0.95
    pseudo[60:68] = 0.40
    np.save(pseudo_dir / "Shoplifting002_x264.npy", pseudo)

    e_norm = np.zeros((40, 16), dtype=np.float32)
    e_norm[:, 1] = 1.0
    save_embeddings(e_norm, "fake/siglip2", "Normal_Videos002_x264", 2.0, cache_dir)

    kb_csv = tmp_path / "train_kb2.csv"
    with open(kb_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "Shoplifting002_x264", "path": "Shoplifting/a2.mp4", "dataset": "ucf_crime"})
        w.writerow({"video_id": "Normal_Videos002_x264", "path": "Normal/n2.mp4", "dataset": "ucf_crime"})

    store = mine_rag_knowledge_base(
        checkpoint_path=ckpt,
        train_kb_manifest=kb_csv,
        out_dir=tmp_path / "rag_filtered",
        cache_dir=cache_dir,
        max_peaks_per_video=3,
        window_s=4.0,
        min_peak_score=0.25,
        min_pseudo_score=0.80,
        pseudo_blend=0.85,
        n_normal_clusters=4,
        n_hard_normals=2,
        pseudo_label_dir=pseudo_dir,
        device="cpu",
    )
    # Weak secondary peak (blended ~0.40) must be rejected when min_pseudo_score*pseudo_blend = 0.68!
    assert len(store.records) == 1


def test_eval_c3_baseline_decode_failure_degrades_gracefully_and_sidecar_detects_mismatch(tmp_path: Path):
    import pytest
    from PIL import Image

    model, _, rag_dir, cache_dir, _, _, _, _ = _setup_mini_pipeline(tmp_path)
    rag = MultimodalRAGStore.load(rag_dir)
    grag = SurveillanceGraphRAG()
    grag.add_past_events(rag.records)

    test_rows = [
        {"video_id": "TestAbn1", "n_frames": 150, "fps": 30.0},
        {"video_id": "TestNorm1", "n_frames": 150, "fps": 30.0},
    ]
    annotations = {
        "TestAbn1": Annotation("TestAbn1", "Robbery", ((30, 89),)),
        "TestNorm1": Annotation("TestNorm1", "Normal", ()),
    }

    def flaky_baseline_loader(vpath: str, ts_tuple: tuple[float, ...]):
        # Single-frame baseline request fails decode -> must degrade to has_baseline_frame=False without aborting
        if len(ts_tuple) == 1:
            raise RuntimeError("Decoded 0 frames near end of video")
        return [Image.fromarray(np.full((32, 32, 3), 80, dtype=np.uint8)) for _ in ts_tuple]

    seen_prompts: list[str] = []
    verifier = Qwen3SoftVerifier(
        logit_runner=lambda s, u, f: (seen_prompts.append(u) or (2.0, -1.0)),
        prompt_domain="cctv_subtle_v2",
    )
    vcache = tmp_path / "verdicts_vp.jsonl"
    res = evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag,
        graphrag=grag,
        verifier=verifier,
        test_rows=test_rows,
        video_paths={"TestAbn1": "a.mp4", "TestNorm1": "n.mp4"},
        annotations=annotations,
        model_id="fake/siglip2",
        sample_fps=2.0,
        cache_dir=cache_dir,
        verdict_cache_path=vcache,
        trigger_threshold=0.0,
        n_bootstraps=10,
        clip_loader=flaky_baseline_loader,
        baseline_normal_frame=True,
    )
    assert res["clips_evaluated"] >= 2
    assert seen_prompts and all("Image 1 is the normal baseline" not in u for u in seen_prompts)

    # Re-running against the same verdict cache with mismatched visual-prompting config must raise RuntimeError!
    with pytest.raises(RuntimeError, match="mismatch|config|sidecar"):
        evaluate_c3_soft_vlm(
            model=model,
            rag_store=rag,
            graphrag=grag,
            verifier=verifier,
            test_rows=test_rows,
            video_paths={"TestAbn1": "a.mp4", "TestNorm1": "n.mp4"},
            annotations=annotations,
            model_id="fake/siglip2",
            sample_fps=2.0,
            cache_dir=cache_dir,
            verdict_cache_path=vcache,
            trigger_threshold=0.0,
            n_bootstraps=10,
            clip_loader=flaky_baseline_loader,
            baseline_normal_frame=True,
            motion_roi_zoom=True,
        )
