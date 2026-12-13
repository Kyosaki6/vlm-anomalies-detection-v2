from __future__ import annotations

import json

import numpy as np
import pytest

from vad.eval.per_class import (
    compute_per_class_metrics,
    extract_video_classes,
    format_per_class_table,
)


def test_extract_video_classes_ucf_and_xd():
    assert extract_video_classes("Shoplifting031_x264", "ucf_crime") == ["Shoplifting"]
    assert extract_video_classes("Normal_Videos_015_x264", "ucf_crime") == ["Normal"]
    assert extract_video_classes("v=abc_label_B1-B2-0", "xd_violence") == ["Fighting", "Shooting"]
    assert extract_video_classes("v=xyz_label_A", "xd_violence") == ["Normal"]


def test_compute_per_class_metrics_multilabel_and_normal_pooling():
    vids = ["v=1_label_B1-B2-0", "v=2_label_B6-0-0", "v=3_label_A"]
    scores = [
        np.array([0.1, 0.9, 0.9, 0.2], dtype=np.float32),
        np.array([0.2, 0.3, 0.8, 0.7], dtype=np.float32),
        np.array([0.05, 0.1, 0.15, 0.2], dtype=np.float32),
    ]
    labels = [
        np.array([0, 1, 1, 0], dtype=np.int8),
        np.array([0, 0, 1, 1], dtype=np.int8),
        np.array([0, 0, 0, 0], dtype=np.int8),
    ]
    res = compute_per_class_metrics(vids, scores, labels, dataset="xd_violence")
    assert set(res.keys()) == {"Fighting", "Shooting", "RoadAccidents"}
    # Multi-label video v=1 contributes to both Fighting and Shooting
    assert res["Fighting"]["n_videos"] == 1
    assert res["Shooting"]["n_videos"] == 1
    assert res["Fighting"]["mean_video_auc"] == pytest.approx(1.0)
    assert res["Fighting"]["pooled_auc_with_normals"] == pytest.approx(1.0)
    assert res["RoadAccidents"]["pooled_ap_with_normals"] == pytest.approx(1.0)
    # Must be strict JSON-serializable (no NaN)
    json.dumps(res, allow_nan=False)


def test_compute_per_class_metrics_degenerate_class_returns_none_not_nan():
    vids = ["Arson001_x264", "Normal_Videos_001_x264"]
    scores = [np.array([0.5, 0.5], dtype=np.float32), np.array([0.1, 0.2], dtype=np.float32)]
    labels = [np.array([0, 0], dtype=np.int8), np.array([0, 0], dtype=np.int8)]
    res = compute_per_class_metrics(vids, scores, labels, dataset="ucf_crime")
    assert res["Arson"]["mean_video_auc"] is None
    assert res["Arson"]["pooled_auc_with_normals"] is None
    assert res["Arson"]["pooled_ap_with_normals"] is None
    json.dumps(res, allow_nan=False)


def test_compute_per_class_metrics_all_positive_no_normals_returns_none_ap():
    vids = ["Arson001_x264"]
    scores = [np.array([0.8, 0.9], dtype=np.float32)]
    labels = [np.array([1, 1], dtype=np.int8)]
    res = compute_per_class_metrics(vids, scores, labels, dataset="ucf_crime")
    assert res["Arson"]["mean_video_auc"] is None
    assert res["Arson"]["pooled_auc_with_normals"] is None
    assert res["Arson"]["pooled_ap_with_normals"] is None
    json.dumps(res, allow_nan=False)


def test_format_per_class_table_contains_class_names():
    per_class = {
        "Shoplifting": {
            "n_videos": 21,
            "mean_video_auc": 0.6061,
            "pooled_auc_with_normals": 0.7812,
            "pooled_ap_with_normals": 0.2145,
        }
    }
    txt = format_per_class_table(per_class)
    assert "Shoplifting" in txt
    assert "60.61" in txt


def test_c1_eval_emits_per_class_key(tmp_path):
    from scripts.eval_temporal_mil import evaluate_temporal_mil
    from vad.datasets.ucf_crime import Annotation
    from vad.embed.cache import save_embeddings
    from vad.models.temporal_mil import TemporalMILModel

    cache_dir = tmp_path / "cache"
    for vid in ("Shoplifting001_x264", "Normal_Videos_001_x264"):
        save_embeddings(np.ones((10, 16), dtype=np.float16), "fake/siglip2", vid, 2.0, cache_dir)
    rows = [
        {"video_id": "Shoplifting001_x264", "fps": 30.0, "n_frames": 150},
        {"video_id": "Normal_Videos_001_x264", "fps": 30.0, "n_frames": 150},
    ]
    anns = {
        "Shoplifting001_x264": Annotation("Shoplifting001_x264", "Shoplifting", [(30, 90)]),
        "Normal_Videos_001_x264": Annotation("Normal_Videos_001_x264", "Normal", []),
    }
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0).eval()
    res = evaluate_temporal_mil(
        model,
        rows,
        anns,
        model_id="fake/siglip2",
        sample_fps=2.0,
        cache_dir=cache_dir,
        n_bootstraps=10,
        dataset="ucf_crime",
    )
    assert "per_class" in res
    assert "Shoplifting" in res["per_class"]
    assert res["per_class"]["Shoplifting"]["n_videos"] == 1
    json.dumps(res, allow_nan=False)


def test_c3_eval_emits_per_video_and_per_class_keys(tmp_path):
    from scripts.eval_c3_soft_vlm import evaluate_c3_soft_vlm
    from vad.datasets.ucf_crime import Annotation
    from vad.embed.cache import save_embeddings
    from vad.graph.graphrag import SurveillanceGraphRAG
    from vad.models.temporal_mil import TemporalMILModel
    from vad.rag.store import MultimodalRAGStore, PastEventRecord

    cache_dir = tmp_path / "cache"
    for vid in ("Arson001_x264", "Normal_Videos_001_x264"):
        save_embeddings(np.ones((10, 16), dtype=np.float16), "fake/siglip2", vid, 2.0, cache_dir)
    rows = [
        {"video_id": "Arson001_x264", "fps": 30.0, "n_frames": 150},
        {"video_id": "Normal_Videos_001_x264", "fps": 30.0, "n_frames": 150},
    ]
    video_paths = {r["video_id"]: str(tmp_path / f"{r['video_id']}.mp4") for r in rows}
    anns = {
        "Arson001_x264": Annotation("Arson001_x264", "Arson", [(30, 90)]),
        "Normal_Videos_001_x264": Annotation("Normal_Videos_001_x264", "Normal", []),
    }
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0).eval()
    rag_store = MultimodalRAGStore.build(
        abnormal_vis_embs=np.ones((1, 16), dtype=np.float32),
        records=[PastEventRecord("ev1", "Arson_train", "Arson", 0.0, 5.0, 0.9, 0, caption_en="fire", source="ucf_train_kb")],
        normal_vis_embs=np.ones((2, 16), dtype=np.float32),
        normal_sources=["ucf_train_kb", "ucf_train_kb"],
    )
    graphrag = SurveillanceGraphRAG()

    class _DummyVerifier:
        def score_clip(self, *args, **kwargs):
            return {"p_anom": 0.5, "label": "Normal", "reason": "stub"}

    res = evaluate_c3_soft_vlm(
        model=model,
        rag_store=rag_store,
        graphrag=graphrag,
        verifier=_DummyVerifier(),
        test_rows=rows,
        video_paths=video_paths,
        annotations=anns,
        model_id="fake/siglip2",
        sample_fps=2.0,
        cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "verdicts.jsonl",
        trigger_threshold=2.0,  # avoid calling verifier on fake paths
        n_bootstraps=10,
        dataset="ucf_crime",
    )
    assert "per_video" in res
    assert len(res["per_video"]) == 2
    assert "per_class" in res
    assert "Arson" in res["per_class"]
    assert res["per_class"]["Arson"]["n_videos"] == 1
    json.dumps(res, allow_nan=False)

