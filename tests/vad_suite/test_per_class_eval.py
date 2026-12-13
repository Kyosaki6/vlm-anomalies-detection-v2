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
