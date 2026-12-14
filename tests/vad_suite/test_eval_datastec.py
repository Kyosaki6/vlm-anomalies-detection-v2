# -*- coding: utf-8 -*-
"""Unit tests for scripts/eval_datastec.py (CPU-only, no model downloads)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eval_datastec import (
    evaluate_datastec,
    main,
    map_datastec_folder_to_event,
)
from vad.embed.cache import save_embeddings
from vad.models.temporal_mil import TemporalMILModel


def test_map_datastec_folder_to_event_vi_and_en():
    assert map_datastec_folder_to_event("Ăn trộm") == ("Stealing", True)
    assert map_datastec_folder_to_event("TRỘM CẮP") == ("Stealing", True)
    assert map_datastec_folder_to_event("Đánh nhau") == ("Fighting", True)
    assert map_datastec_folder_to_event("NGÃ") == ("Fallen_Person", True)
    assert map_datastec_folder_to_event("Fallen_person") == ("Fallen_Person", True)
    assert map_datastec_folder_to_event("NGỦ") == ("Sleeping_On_Duty", True)
    assert map_datastec_folder_to_event("Security_guard_sleeping") == ("Sleeping_On_Duty", True)
    assert map_datastec_folder_to_event("Security_guard_standing") == ("Normal", False)
    assert map_datastec_folder_to_event("Crowd") == ("Crowd_Surge", True)
    assert map_datastec_folder_to_event("Luggage") == ("Unattended_Luggage", True)


def test_map_datastec_vietnamese_variants_and_unknown_breakdown(tmp_path: Path):
    import unicodedata

    assert map_datastec_folder_to_event("Trộm cắp tài sản") == ("Stealing", True)
    assert map_datastec_folder_to_event("Đánh nhau gây rối") == ("Fighting", True)
    assert map_datastec_folder_to_event("Người ngã bất tỉnh") == ("Fallen_Person", True)
    assert map_datastec_folder_to_event("Bất tỉnh") == ("Fallen_Person", True)
    assert map_datastec_folder_to_event("Té ngã") == ("Fallen_Person", True)
    assert map_datastec_folder_to_event("Bảo vệ ngủ gật") == ("Sleeping_On_Duty", True)
    assert map_datastec_folder_to_event("Trèo tường đột nhập") == ("Unauthorized_Access", True)
    assert map_datastec_folder_to_event("Trèo_tường_đột_nhập") == ("Unauthorized_Access", True)
    assert map_datastec_folder_to_event(unicodedata.normalize("NFD", "Đánh_nhau")) == ("Fighting", True)
    assert map_datastec_folder_to_event("NHẢY") == ("Unauthorized_Access", True)
    assert map_datastec_folder_to_event("Person_Approaching_a_Hazardous_Area") == ("Unauthorized_Access", True)
    assert map_datastec_folder_to_event("Unauthorized_person") == ("Unauthorized_Access", True)
    assert map_datastec_folder_to_event("Fire_and_Smoke") == ("Fire_Leak_Damage", True)
    assert map_datastec_folder_to_event("SmartHome Bench LLM") == ("Unknown", True)

    # Verify unknown_folder_breakdown is reported in evaluate_datastec() output
    dim = 16
    model = TemporalMILModel(in_dim=dim, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    ckpt = tmp_path / "mil.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "in_dim": dim, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0,
                "model_id": "fake/siglip2", "fps": 2.0, "debias_beta": 0.5,
            },
        },
        ckpt,
    )
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(7)
    rows = []
    for i in range(2):
        save_embeddings(rng.normal(size=(6, dim)).astype(np.float32), "fake/siglip2", f"unk_{i}", 2.0, cache_dir)
        rows.append({"video_id": f"unk_{i}", "path": "SmartHome Bench LLM/v.mp4", "dataset": "data_stec", "split": "SmartHome Bench LLM", "n_frames": "", "fps": ""})
    save_embeddings(rng.normal(size=(6, dim)).astype(np.float32), "fake/siglip2", "norm_0", 2.0, cache_dir)
    rows.append({"video_id": "norm_0", "path": "Security_guard_standing/v.mp4", "dataset": "data_stec", "split": "Security_guard_standing", "n_frames": "", "fps": ""})

    manifest = tmp_path / "stec_unk.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)

    res = evaluate_datastec(manifest, ckpt, cache_dir=cache_dir, device="cpu")
    assert res["unknown_folder_breakdown"] == {"SmartHome Bench LLM": 2}


def test_evaluate_datastec_zeroshot_and_multiclass_head(tmp_path: Path):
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
    rng = np.random.default_rng(123)

    manifest = tmp_path / "stec.csv"
    rows = []
    # Create 3 distinct classes with separable embeddings (4 videos each)
    for i in range(4):
        e_fight = rng.normal(loc=2.0, scale=0.2, size=(12, dim)).astype(np.float32)
        e_fall = rng.normal(loc=-2.0, scale=0.2, size=(12, dim)).astype(np.float32)
        e_norm = rng.normal(loc=0.0, scale=0.2, size=(12, dim)).astype(np.float32)
        save_embeddings(e_fight, "fake/siglip2", f"stec_fight_{i}", 2.0, cache_dir)
        save_embeddings(e_fall, "fake/siglip2", f"stec_fall_{i}", 2.0, cache_dir)
        save_embeddings(e_norm, "fake/siglip2", f"stec_norm_{i}", 2.0, cache_dir)
        rows.append({"video_id": f"stec_fight_{i}", "path": "Đánh nhau/v.mp4", "dataset": "data_stec", "split": "Đánh nhau", "n_frames": "", "fps": ""})
        rows.append({"video_id": f"stec_fall_{i}", "path": "NGÃ/v.mp4", "dataset": "data_stec", "split": "NGÃ", "n_frames": "", "fps": ""})
        rows.append({"video_id": f"stec_norm_{i}", "path": "Security_guard_standing/v.mp4", "dataset": "data_stec", "split": "Security_guard_standing", "n_frames": "", "fps": ""})

    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)

    out_json = tmp_path / "d1.json"
    head_ckpt = tmp_path / "head.pt"
    rc = main([
        "--manifest", str(manifest),
        "--checkpoint", str(ckpt),
        "--cache-dir", str(cache_dir),
        "--out", str(out_json),
        "--train-head",
        "--head-out", str(head_ckpt),
        "--device", "cpu",
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_evaluated"] == 12
    assert payload["multiclass_head"]["trained"] is True
    assert payload["multiclass_head"]["val_accuracy"] >= 0.9
    assert head_ckpt.is_file()


def test_attention_pool_and_prototype_features_focus_on_anomaly_peak():
    from scripts.eval_datastec import (
        STEC_CLASS_PROMPTS,
        attention_pool_video_embedding,
        compute_prototype_features,
    )

    assert len(STEC_CLASS_PROMPTS) >= 9
    for cls_name, prompts in STEC_CLASS_PROMPTS.items():
        assert len(prompts) >= 2, f"{cls_name} needs >= 2 prompts"

    # 9 normal frames (unit vector on axis 0) + 1 stealing frame (unit vector on axis 1)
    embs = np.zeros((10, 8), dtype=np.float32)
    embs[:9, 0] = 1.0
    embs[9, 1] = 1.0
    probs = np.array([0.05] * 9 + [0.95], dtype=np.float32)

    pooled = attention_pool_video_embedding(embs, probs, temperature=0.2)
    assert pooled.shape == (24,)
    assert np.isfinite(pooled).all()
    attn_slice = pooled[16:]
    # Attention-pooled slice must weight axis 1 much higher than global mean (0.1)
    assert attn_slice[1] > 0.5

    # Flat all-zero MIL probs must still be finite (no 0/0 NaN)
    pooled_zero = attention_pool_video_embedding(embs, np.zeros(10, dtype=np.float32))
    assert np.isfinite(pooled_zero).all()
    assert np.linalg.norm(pooled_zero[16:]) > 0.0

    # Prototype similarity feature shape = (2 * C,)
    protos = np.eye(8, dtype=np.float32)[:3]  # 3 classes
    pfeat = compute_prototype_features(embs, probs, protos)
    assert pfeat.shape == (6,)
    assert np.isfinite(pfeat).all()
    assert pfeat[1] == pytest.approx(1.0, abs=1e-5)  # max sim to class 1
    assert pfeat[4] > 0.5  # mil-weighted sim to class 1


def test_cross_validate_datastec_head_handles_tiny_classes():
    from scripts.eval_datastec import cross_validate_datastec_head

    rng = np.random.default_rng(42)
    # Class C has only 2 samples (< 5 folds)
    x_a = rng.normal(loc=2.0, size=(20, 16)).astype(np.float32)
    x_b = rng.normal(loc=-2.0, size=(15, 16)).astype(np.float32)
    x_c = rng.normal(loc=0.0, size=(2, 16)).astype(np.float32)
    feats = np.vstack([x_a, x_b, x_c])
    labels = ["Stealing"] * 20 + ["Normal"] * 15 + ["Unauthorized_Access"] * 2

    res = cross_validate_datastec_head(feats, labels, n_splits=5, epochs=15, seed=42, device="cpu")
    assert res["n_splits"] == 5
    assert res["n_evaluated"] == 37
    assert set(res["oof_per_class"].keys()) == {"Stealing", "Normal", "Unauthorized_Access"}
    assert res["oof_per_class"]["Unauthorized_Access"]["support"] == 2
    assert res["oof_accuracy"] > 0.7

    # Also handle a 1-sample class without crashing
    feats_1 = np.vstack([feats, rng.normal(loc=5.0, size=(1, 16)).astype(np.float32)])
    labels_1 = labels + ["Fire_Leak_Damage"]
    res_1 = cross_validate_datastec_head(feats_1, labels_1, n_splits=5, epochs=10, seed=42, device="cpu")
    assert res_1["n_evaluated"] == 38
    assert res_1["oof_per_class"]["Fire_Leak_Damage"]["support"] == 1
