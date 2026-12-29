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


def test_map_datastec_avoids_substring_collisions_and_matches_falling():
    assert map_datastec_folder_to_event("Abnormal") == ("Unknown", True)
    assert map_datastec_folder_to_event("Person_falling") == ("Fallen_Person", True)
    assert map_datastec_folder_to_event("Firefighter_smoke") == ("Fire_Leak_Damage", True)
    assert map_datastec_folder_to_event("Stealing/person_walking_01.mp4") == ("Stealing", True)


def test_cross_validate_datastec_head_staggers_singleton_classes():
    from scripts.eval_datastec import cross_validate_datastec_head

    rng = np.random.default_rng(7)
    feats = rng.normal(size=(5, 12)).astype(np.float32)
    labels = ["Stealing", "Fighting", "Normal", "Fallen_Person", "Unauthorized_Access"]
    res = cross_validate_datastec_head(feats, labels, n_splits=5, epochs=5, seed=42, device="cpu")
    assert res["n_evaluated"] == 5


def test_evaluate_datastec_prototype_fusion_build_and_cv_flags(tmp_path: Path, monkeypatch):
    from scripts.eval_datastec import STEC_CLASS_PROMPTS, build_stec_text_prototypes

    # 1. Test build_stec_text_prototypes with mocked SigLIPEmbedder (no model download)
    dim = 16
    calls: list[list[str]] = []

    class _FakeSigLIP:
        def __init__(self, model_id: str, device: str | None = None, dtype: str = "float32"):
            self.model_id = model_id
            self.device = device
            self.dtype = dtype

        def embed_texts(self, texts: list[str]) -> np.ndarray:
            calls.append(list(texts))
            vec = np.zeros((len(texts), dim), dtype=np.float32)
            vec[:, len(calls) % dim] = 1.0
            return vec

    import vad.embed.siglip as siglip_mod
    monkeypatch.setattr(siglip_mod, "SigLIPEmbedder", _FakeSigLIP)

    protos = build_stec_text_prototypes("fake/siglip2", device="cpu")
    assert protos.shape == (len(STEC_CLASS_PROMPTS), dim)
    assert protos.dtype == np.float32
    norms = np.linalg.norm(protos, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # 2. Test evaluate_datastec with synthetic proto_embs + cv_folds=5 and --cv-folds 0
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
    rng = np.random.default_rng(99)
    rows = []
    for i in range(4):
        save_embeddings(rng.normal(loc=2.0, scale=0.2, size=(8, dim)).astype(np.float32), "fake/siglip2", f"f_{i}", 2.0, cache_dir)
        save_embeddings(rng.normal(loc=-2.0, scale=0.2, size=(8, dim)).astype(np.float32), "fake/siglip2", f"n_{i}", 2.0, cache_dir)
        rows.append({"video_id": f"f_{i}", "path": "Đánh nhau/v.mp4", "dataset": "data_stec", "split": "Đánh nhau", "n_frames": "", "fps": ""})
        rows.append({"video_id": f"n_{i}", "path": "Security_guard_standing/v.mp4", "dataset": "data_stec", "split": "Security_guard_standing", "n_frames": "", "fps": ""})

    manifest = tmp_path / "stec_proto.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)

    head_ckpt = tmp_path / "head_proto.pt"
    res = evaluate_datastec(
        manifest, ckpt, cache_dir=cache_dir, train_head=True, head_out=head_ckpt,
        proto_embs=protos, cv_folds=5, device="cpu",
    )
    assert res["use_text_prototypes"] is True
    assert "cv_5fold" in res["multiclass_head"]
    assert res["multiclass_head"]["cv_5fold"]["n_evaluated"] == 8
    saved = torch.load(head_ckpt, map_location="cpu", weights_only=True)
    assert saved["feat_dim"] == 3 * dim + 2 * len(STEC_CLASS_PROMPTS)

    # Verify --cv-folds 0 disables CV
    out_nocv = tmp_path / "d1_nocv.json"
    rc = main([
        "--manifest", str(manifest), "--checkpoint", str(ckpt), "--cache-dir", str(cache_dir),
        "--out", str(out_nocv), "--train-head", "--cv-folds", "0", "--device", "cpu",
    ])
    assert rc == 0
    payload_nocv = json.loads(out_nocv.read_text(encoding="utf-8"))
    assert not any(k.startswith("cv_") for k in payload_nocv["multiclass_head"])


def test_evaluate_datastec_exclude_unknown_filters_multiclass_head(tmp_path: Path):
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
    rng = np.random.default_rng(11)
    rows = []
    for i in range(4):
        save_embeddings(rng.normal(loc=2.0, scale=0.2, size=(8, dim)).astype(np.float32), "fake/siglip2", f"s_{i}", 2.0, cache_dir)
        save_embeddings(rng.normal(loc=-2.0, scale=0.2, size=(8, dim)).astype(np.float32), "fake/siglip2", f"n_{i}", 2.0, cache_dir)
        save_embeddings(rng.normal(loc=2.0, scale=0.2, size=(8, dim)).astype(np.float32), "fake/siglip2", f"u_{i}", 2.0, cache_dir)
        rows.append({"video_id": f"s_{i}", "path": "Ăn trộm/v.mp4", "dataset": "data_stec", "split": "Ăn trộm", "n_frames": "", "fps": ""})
        rows.append({"video_id": f"n_{i}", "path": "Security_guard_standing/v.mp4", "dataset": "data_stec", "split": "Security_guard_standing", "n_frames": "", "fps": ""})
        rows.append({"video_id": f"u_{i}", "path": "SmartHome Bench LLM/v.mp4", "dataset": "data_stec", "split": "SmartHome Bench LLM", "n_frames": "", "fps": ""})

    manifest = tmp_path / "stec_ex.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)

    out_json = tmp_path / "d1_ex.json"
    rc = main([
        "--manifest", str(manifest), "--checkpoint", str(ckpt), "--cache-dir", str(cache_dir),
        "--out", str(out_json), "--train-head", "--exclude-unknown", "--cv-folds", "4", "--device", "cpu",
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["exclude_unknown"] is True
    assert payload["unknown_folder_breakdown"] == {"SmartHome Bench LLM": 4}
    assert "Unknown" not in payload["multiclass_head"]["classes"]
    assert payload["multiclass_head"]["cv_4fold"]["n_evaluated"] == 8
    assert set(payload["multiclass_head"]["cv_4fold"]["oof_per_class"].keys()) == {"Stealing", "Normal"}


def test_predict_with_prototype_shrinkage_rescues_low_shot_without_hurting_high_shot():
    from scripts.eval_datastec import predict_with_prototype_shrinkage

    train_counts = np.array([20, 15, 2], dtype=np.int64)
    mlp_logits = np.array(
        [
            [1.2, 0.8, -1.0],   # low-shot class 2 missed by MLP
            [2.0, 0.1, -1.0],   # high-shot class 0 predicted by MLP
        ],
        dtype=np.float32,
    )
    proto_sim = np.array(
        [
            [0.10, 0.05, 0.45],  # aligns strongly with low-shot class 2
            [0.10, 0.45, 0.05],  # proto favors high-shot class 1, must NOT override class 0
        ],
        dtype=np.float32,
    )

    # alpha=0.0 preserves exact MLP argmax
    raw_preds = predict_with_prototype_shrinkage(
        mlp_logits, proto_sim, train_counts, low_shot_threshold=5, proto_alpha=0.0
    )
    assert raw_preds.tolist() == [0, 0]

    # alpha=0.7 rescues class 2 without disturbing high-shot class 0
    shrunk_preds = predict_with_prototype_shrinkage(
        mlp_logits, proto_sim, train_counts, low_shot_threshold=5, proto_alpha=0.7, proto_temp=0.07
    )
    assert shrunk_preds.tolist() == [2, 0]

    with pytest.raises(ValueError, match="proto_alpha"):
        predict_with_prototype_shrinkage(mlp_logits, proto_sim, train_counts, proto_alpha=1.5)


def test_cross_validate_datastec_head_prototype_shrinkage_rescues_tiny_class():
    from scripts.eval_datastec import cross_validate_datastec_head

    rng = np.random.default_rng(17)
    # 20 Stealing, 20 Normal, 3 Unauthorized_Access whose MLP features overlap with Normal
    x_s = rng.normal(loc=2.0, scale=0.3, size=(20, 16)).astype(np.float32)
    x_n = rng.normal(loc=-2.0, scale=0.3, size=(20, 16)).astype(np.float32)
    x_u = rng.normal(loc=-2.0, scale=0.3, size=(3, 16)).astype(np.float32)
    feats = np.vstack([x_s, x_n, x_u])
    labels = ["Stealing"] * 20 + ["Normal"] * 20 + ["Unauthorized_Access"] * 3

    # Alphabetical classes: ["Normal", "Stealing", "Unauthorized_Access"]
    proto_sims = np.zeros((43, 3), dtype=np.float32)
    proto_sims[:20, 1] = 0.5   # Stealing
    proto_sims[20:40, 0] = 0.5  # Normal
    proto_sims[40:, 2] = 0.6   # Unauthorized_Access strongly aligned with its text prototype

    base_cv = cross_validate_datastec_head(feats, labels, n_splits=5, epochs=15, seed=42, device="cpu")
    shrunk_cv = cross_validate_datastec_head(
        feats,
        labels,
        n_splits=5,
        epochs=15,
        seed=42,
        device="cpu",
        proto_sims=proto_sims,
        proto_classes=["Normal", "Stealing", "Unauthorized_Access"],
        low_shot_threshold=5,
        low_shot_proto_alpha=0.7,
    )
    assert shrunk_cv["oof_per_class"]["Unauthorized_Access"]["f1"] > base_cv["oof_per_class"]["Unauthorized_Access"]["f1"]
    assert shrunk_cv["oof_per_class"]["Unauthorized_Access"]["f1"] >= 0.66


def test_load_external_labels_overrides_unknown_and_rejects_conflicts(tmp_path: Path):
    from scripts.eval_datastec import load_external_labels

    # 1. Valid CSV with UTF-8 BOM
    good_csv = tmp_path / "ext_labels.csv"
    good_csv.write_text(
        "\ufeffvideo_id,event_type\nunk_0,Stealing\nunk_1,Normal\n",
        encoding="utf-8",
    )
    mapping = load_external_labels(good_csv)
    assert mapping == {"unk_0": "Stealing", "unk_1": "Normal"}

    # 2. Conflicting duplicate video_id -> ValueError
    dup_csv = tmp_path / "dup.csv"
    dup_csv.write_text(
        "video_id,event_type\nunk_0,Stealing\nunk_0,Fighting\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Conflicting"):
        load_external_labels(dup_csv)

    # 3. Unknown/malformed event_type -> ValueError
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "video_id,event_type\nunk_0,MadeUpClass\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown event_type"):
        load_external_labels(bad_csv)

    # 4. End-to-end override in evaluate_datastec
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
    rng = np.random.default_rng(5)
    rows = []
    for vid in ("unk_0", "unk_1"):
        save_embeddings(rng.normal(size=(6, dim)).astype(np.float32), "fake/siglip2", vid, 2.0, cache_dir)
        rows.append({"video_id": vid, "path": "SmartHome Bench LLM/v.mp4", "dataset": "data_stec", "split": "SmartHome Bench LLM", "n_frames": "", "fps": ""})

    manifest = tmp_path / "stec_ext.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)

    res = evaluate_datastec(manifest, ckpt, cache_dir=cache_dir, external_labels_path=good_csv, device="cpu")
    assert res["unknown_folder_breakdown"] == {}
    assert res["category_counts"] == {"Stealing": 1, "Normal": 1}
    assert res["n_normal"] == 1
    assert res["n_anomalous"] == 1


def test_predict_with_prototype_shrinkage_zscore_modes_and_validation():
    from scripts.eval_datastec import predict_with_prototype_shrinkage

    train_counts = np.array([25, 20, 2], dtype=np.int64)
    # Realistic SigLIP2 tight spread (0.02-0.04) + prompt bias: class 2 has lower baseline cosine
    mlp_logits = np.array(
        [
            [1.6, 0.2, -1.0],  # confident MLP on class 0, but actually low-shot class 2
            [1.6, 0.2, -1.0],  # genuine class 0 sample
        ],
        dtype=np.float32,
    )
    train_proto = np.array(
        [
            [0.14, 0.12, 0.05],
            [0.15, 0.11, 0.055],
            [0.13, 0.13, 0.045],
            [0.14, 0.12, 0.05],
        ],
        dtype=np.float32,
    )
    # Sample 0 is +6 sigma above class-2 baseline (0.08 vs 0.05) even though raw 0.08 < 0.14!
    # Sample 1 is near baseline on class 2 (0.05) and high on class 0 (0.16)
    val_proto = np.array(
        [
            [0.14, 0.12, 0.08],
            [0.16, 0.11, 0.05],
        ],
        dtype=np.float32,
    )

    # Raw mode fails on sample 0 because class 2's raw cosine (0.08) < class 0 (0.14)
    raw_preds = predict_with_prototype_shrinkage(
        mlp_logits, val_proto, train_counts, proto_alpha=0.9, proto_temp=0.07, proto_norm="raw"
    )
    assert raw_preds.tolist() == [0, 0]

    # train_zscore removes prompt bias and rescues sample 0 without disturbing sample 1
    tz_preds = predict_with_prototype_shrinkage(
        mlp_logits,
        val_proto,
        train_counts,
        proto_alpha=0.9,
        proto_temp=1.0,
        proto_norm="train_zscore",
        train_proto_sim=train_proto,
    )
    assert tz_preds.tolist() == [2, 0]

    # sample_zscore works when class 2 has the highest raw cosine in a tight 0.02 band
    tight_proto = np.array(
        [
            [0.10, 0.10, 0.12],
            [0.12, 0.10, 0.09],
        ],
        dtype=np.float32,
    )
    sz_preds = predict_with_prototype_shrinkage(
        mlp_logits, tight_proto, train_counts, proto_alpha=0.9, proto_temp=0.5, proto_norm="sample_zscore"
    )
    assert sz_preds.tolist() == [2, 0]

    # Validation checks
    with pytest.raises(ValueError, match="proto_norm"):
        predict_with_prototype_shrinkage(mlp_logits, val_proto, train_counts, proto_norm="bogus")
    with pytest.raises(ValueError, match="train_proto_sim"):
        predict_with_prototype_shrinkage(mlp_logits, val_proto, train_counts, proto_norm="train_zscore")
    bad_train = train_proto.copy()
    bad_train[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        predict_with_prototype_shrinkage(
            mlp_logits, val_proto, train_counts, proto_norm="train_zscore", train_proto_sim=bad_train
        )


def test_compute_temporal_motion_features_static_fall_and_moving():
    from scripts.eval_datastec import compute_temporal_motion_features

    dim = 8
    # 1. Completely static (Sleeping_On_Duty): identical frames
    e_static = np.ones((10, dim), dtype=np.float32)
    e_static /= np.linalg.norm(e_static, axis=-1, keepdims=True)
    p_static = np.full(10, 0.01, dtype=np.float32)
    f_static = compute_temporal_motion_features(e_static, p_static)
    assert f_static.shape == (6,)
    assert np.isfinite(f_static).all()
    assert f_static[0] == pytest.approx(0.0, abs=1e-6)  # mean_delta
    assert f_static[3] == pytest.approx(1.0, abs=1e-6)  # still_frac

    # 2. Fall-then-still (Fallen_Person): active first half, static second half
    e_fall = np.zeros((10, dim), dtype=np.float32)
    for t in range(5):
        e_fall[t, t % dim] = 1.0
    e_fall[5:, 5] = 1.0
    p_fall = np.array([0.1, 0.2, 0.8, 0.7, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    f_fall = compute_temporal_motion_features(e_fall, p_fall)
    assert f_fall[4] < -0.1  # second_half_still_ratio strongly negative
    assert f_fall[5] == pytest.approx(0.8, abs=1e-6)  # mil_peak_score

    # 3. Single-frame edge case returns finite 6-D vector
    f_one = compute_temporal_motion_features(e_static[:1], p_static[:1])
    assert f_one.shape == (6,)
    assert np.isfinite(f_one).all()


def test_cross_validate_datastec_head_with_motion_features():
    from scripts.eval_datastec import cross_validate_datastec_head

    rng = np.random.default_rng(123)
    # Identical base embeddings, but separable purely via motion features!
    base = rng.normal(scale=0.05, size=(30, 8)).astype(np.float32)
    motion = np.vstack([
        rng.normal(loc=[0.0, 0.0, 0.0, 1.0, 0.0, 0.01], scale=0.02, size=(15, 6)),
        rng.normal(loc=[0.6, 0.2, 1.0, 0.1, -0.5, 0.80], scale=0.05, size=(15, 6)),
    ]).astype(np.float32)
    labels = ["Sleeping_On_Duty"] * 15 + ["Fallen_Person"] * 15

    res_nomot = cross_validate_datastec_head(base, labels, n_splits=5, epochs=25, seed=42, device="cpu")
    res_mot = cross_validate_datastec_head(
        base, labels, n_splits=5, epochs=25, seed=42, device="cpu", motion_features=motion
    )
    assert res_mot["oof_macro_f1"] > res_nomot["oof_macro_f1"]
    assert res_mot["oof_macro_f1"] >= 0.90


def test_debias_video_embeddings_cancels_static_camera_background():
    from scripts.eval_datastec import debias_video_embeddings

    rng = np.random.default_rng(7)
    t_len, dim = 20, 16
    # Shared zero-mean action trajectory orthogonal to static camera background
    action = np.zeros((t_len, dim), dtype=np.float32)
    action[:, 1:] = rng.normal(scale=0.15, size=(t_len, dim - 1)).astype(np.float32)
    action -= action.mean(axis=0, keepdims=True)

    bg_night = np.zeros((1, dim), dtype=np.float32)
    bg_night[0, 0] = 1.0
    bg_day = -bg_night  # opposite camera/lighting domain

    vid_a = bg_night + action
    vid_b = bg_day + action

    # Raw embeddings have negative cosine similarity because of opposite camera backgrounds
    raw_cos = float(
        np.mean(
            np.sum(
                (vid_a / np.linalg.norm(vid_a, axis=-1, keepdims=True))
                * (vid_b / np.linalg.norm(vid_b, axis=-1, keepdims=True)),
                axis=-1,
            )
        )
    )
    assert raw_cos < 0.0

    # Debiased embeddings (beta=1.0) remove the static background so identical actions align > 0.95
    deb_a = debias_video_embeddings(vid_a, beta=1.0)
    deb_b = debias_video_embeddings(vid_b, beta=1.0)
    assert deb_a.shape == (t_len, dim)
    assert np.allclose(np.linalg.norm(deb_a, axis=-1), 1.0, atol=1e-5)
    deb_cos = float(np.mean(np.sum(deb_a * deb_b, axis=-1)))
    assert deb_cos > 0.95

    # T == 1 edge case: returns L2-normalized single frame unchanged without NaN/zero-div
    single = debias_video_embeddings(vid_a[:1], beta=0.7)
    assert single.shape == (1, dim)
    assert np.isfinite(single).all()
    assert np.allclose(np.linalg.norm(single, axis=-1), 1.0, atol=1e-5)

    # Invalid beta values raise ValueError
    for bad in (-0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="beta"):
            debias_video_embeddings(vid_a, beta=bad)


def test_triphase_pool_and_rag_bridge_and_pairwise_tiebreak(tmp_path: Path):
    from scripts.eval_datastec import (
        apply_pairwise_vlm_tiebreak,
        compute_rag_bridge_features,
        triphase_pool_video_embedding,
    )
    from vad.rag.store import MultimodalRAGStore, PastEventRecord

    dim = 16
    # Standing (axis 0) -> Fall peak (axis 1) -> Lying (axis 2) vs static (axis 0)
    e_fall = np.zeros((12, dim), dtype=np.float32)
    e_fall[:5, 0] = 1.0
    e_fall[5:7, 1] = 1.0
    e_fall[7:, 2] = 1.0
    probs = np.array([0.1] * 5 + [0.95, 0.9] + [0.2] * 5, dtype=np.float32)

    e_static = np.zeros((12, dim), dtype=np.float32)
    e_static[:, 0] = 1.0

    tri_fall = triphase_pool_video_embedding(e_fall, probs)
    tri_static = triphase_pool_video_embedding(e_static, probs)
    assert tri_fall.shape == (4 * dim,) and np.isfinite(tri_fall).all()
    assert float(np.linalg.norm(tri_fall[3 * dim :])) > float(np.linalg.norm(tri_static[3 * dim :])) + 0.5

    # RAG bridge features against synthetic UCF Burglary / Stealing KB
    abn = np.zeros((2, dim), dtype=np.float32)
    abn[0, 1] = 1.0  # Burglary
    abn[1, 3] = 1.0  # Stealing
    recs = [
        PastEventRecord("Burg0_p0", "Burg0", "Burglary", 0.0, 5.0, 0.9, 0),
        PastEventRecord("Steal0_p0", "Steal0", "Stealing", 0.0, 5.0, 0.9, 1),
    ]
    norm = np.zeros((2, dim), dtype=np.float32)
    norm[:, 0] = 1.0
    store = MultimodalRAGStore.build(abn, recs, norm)
    br = compute_rag_bridge_features(e_fall, probs, store, bridge_classes=("Burglary", "Stealing", "Fighting"))
    assert br.shape == (3,) and float(br[0]) > float(br[1]) + 0.3

    # Pairwise VLM tie-break fires ONLY on ambiguous confused pair (margin < 0.25)
    classes = ["Fallen_Person", "Normal", "Sleeping_On_Duty", "Stealing", "Unauthorized_Access"]
    logits = np.array(
        [
            [0.0, 0.0, 0.0, 1.05, 0.95],  # ambiguous Stealing vs Unauthorized_Access -> tie-break!
            [0.0, 0.0, 0.0, 3.00, 0.10],  # confident Stealing (margin >> 0.25) -> untouched!
        ],
        dtype=np.float32,
    )
    vids = ["vid_ambig", "vid_conf"]
    pairwise_cache = {
        ("vid_ambig", ("Stealing", "Unauthorized_Access")): ("Unauthorized_Access", 0.15),
        ("vid_conf", ("Stealing", "Unauthorized_Access")): ("Unauthorized_Access", 0.10),
    }
    preds = apply_pairwise_vlm_tiebreak(
        logits, classes, vids, pairwise_cache=pairwise_cache, margin=0.25
    )
    assert classes[int(preds[0])] == "Unauthorized_Access"
    assert classes[int(preds[1])] == "Stealing"


def test_evaluate_datastec_exclude_unknown_also_excludes_unknown_from_auc(tmp_path: Path):
    """--exclude-unknown must exclude Unknown from zero_shot_video_auc and binary counts, not just the head."""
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
    rng = np.random.default_rng(42)
    rows = []
    # 2 Stealing, 2 Normal, and 10 Unknown (SmartHome Bench LLM)
    for i in range(2):
        save_embeddings(rng.normal(loc=1.5, scale=0.1, size=(6, dim)).astype(np.float32), "fake/siglip2", f"s_{i}", 2.0, cache_dir)
        save_embeddings(rng.normal(loc=-1.5, scale=0.1, size=(6, dim)).astype(np.float32), "fake/siglip2", f"n_{i}", 2.0, cache_dir)
        rows.append({"video_id": f"s_{i}", "path": "Ăn trộm/v.mp4", "dataset": "data_stec", "split": "Ăn trộm", "n_frames": "", "fps": ""})
        rows.append({"video_id": f"n_{i}", "path": "Security_guard_standing/v.mp4", "dataset": "data_stec", "split": "Security_guard_standing", "n_frames": "", "fps": ""})
    for i in range(10):
        save_embeddings(rng.normal(loc=5.0, scale=0.1, size=(6, dim)).astype(np.float32), "fake/siglip2", f"u_{i}", 2.0, cache_dir)
        rows.append({"video_id": f"u_{i}", "path": "SmartHome Bench LLM/v.mp4", "dataset": "data_stec", "split": "SmartHome Bench LLM", "n_frames": "", "fps": ""})

    manifest = tmp_path / "stec_auc.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)

    res_ex = evaluate_datastec(manifest, ckpt, cache_dir=cache_dir, exclude_unknown=True, device="cpu")
    res_inc = evaluate_datastec(manifest, ckpt, cache_dir=cache_dir, exclude_unknown=False, device="cpu")

    # Under exclude_unknown=True, binary anomaly counts must ONLY include labelled videos (2 anom + 2 normal)
    assert res_ex["n_evaluated"] == 14
    assert res_ex["n_unknown_excluded"] == 10
    assert res_ex["n_anomalous"] == 2
    assert res_ex["n_normal"] == 2
    assert res_ex["unknown_folder_breakdown"] == {"SmartHome Bench LLM": 10}
    # Clean labelled AUC must match whether exclude_unknown is True or False
    assert res_ex["zero_shot_video_auc"] == res_inc["zero_shot_video_auc_labelled"]
    assert res_ex["zero_shot_video_auc_all_incl_unknown"] == res_inc["zero_shot_video_auc"]
    # Under exclude_unknown=False, legacy counts stay backward-compatible while exposing labelled AUC too
    assert res_inc["n_unknown_excluded"] == 0
    assert res_inc["n_anomalous"] == 12
    assert res_inc["n_normal"] == 2


def test_map_datastec_folder_strict_guard_policy():
    from scripts.eval_datastec import STEC_CLASS_PROMPTS

    # Legacy default remains backward-compatible
    assert map_datastec_folder_to_event("Security_guard_smoking") == ("Normal", False)
    assert map_datastec_folder_to_event("Security_guard_unprofessional_posture") == ("Normal", False)
    assert map_datastec_folder_to_event("Security_guard_sitting_in_motorbike") == ("Normal", False)

    # strict_guard_policy=True stops mislabeling guard policy violations as Normal
    assert map_datastec_folder_to_event("Security_guard_smoking", strict_guard_policy=True) == (
        "Guard_Policy_Violation",
        True,
    )
    assert map_datastec_folder_to_event("Security_guard_unprofessional_posture", strict_guard_policy=True) == (
        "Guard_Policy_Violation",
        True,
    )
    assert map_datastec_folder_to_event("Security_guard_sitting_in_motorbike", strict_guard_policy=True) == (
        "Guard_Policy_Violation",
        True,
    )
    assert map_datastec_folder_to_event("Security_guard_using_phone", strict_guard_policy=True) == (
        "Sleeping_On_Duty",
        True,
    )
    # Genuine benign guard folders remain Normal under strict mode
    assert map_datastec_folder_to_event("Security_guard_standing", strict_guard_policy=True) == ("Normal", False)
    assert map_datastec_folder_to_event("Patrol_Normal", strict_guard_policy=True) == ("Normal", False)
    assert "Guard_Policy_Violation" in STEC_CLASS_PROMPTS


def test_cross_validate_group_cv_never_splits_groups_and_reports_single_group_class():
    from scripts.eval_datastec import cross_validate_datastec_head

    rng = np.random.default_rng(11)
    # 12 samples in 12 distinct groups for Normal/Stealing + 4 samples all in ONE group for Guard_Policy_Violation
    feats = np.vstack([
        rng.normal(loc=2.0, scale=0.2, size=(6, 8)),
        rng.normal(loc=-2.0, scale=0.2, size=(6, 8)),
        rng.normal(loc=0.0, scale=0.2, size=(4, 8)),
    ]).astype(np.float32)
    labels = ["Normal"] * 6 + ["Stealing"] * 6 + ["Guard_Policy_Violation"] * 4
    groups = [f"n_{i}" for i in range(6)] + [f"s_{i}" for i in range(6)] + ["shoot_20260806"] * 4

    cv = cross_validate_datastec_head(feats, labels, n_splits=3, epochs=60, seed=42, groups=groups)
    assert cv["group_cv_used"] is True
    assert cv["n_groups"] == 13
    assert cv["single_group_classes"] == ["Guard_Policy_Violation"]
    # Because all 4 Guard_Policy_Violation clips stay in one fold, train has 0 samples in that fold -> recall 0.0
    assert cv["oof_per_class"]["Guard_Policy_Violation"]["recall"] == 0.0


def test_evaluate_datastec_deduplicate_domain_filter_and_domain_breakdown(tmp_path: Path):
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
    rng = np.random.default_rng(21)
    rows = []

    # Duplicate smartbench_0292 across Ăn trộm/ (folder=Stealing) and SmartHome Bench LLM (external_gt=Unauthorized_Access)
    dup_vids = [
        ("stec__n_tr_m__smartbench_0292_75d58ec2", "Ăn trộm/smartbench_0292.mp4", "Ăn trộm"),
        ("stec_SmartHome_Bench_LLM__smartbench_0292_3d836d1c", "SmartHome Bench LLM/smartbench_0292.mp4", "SmartHome Bench LLM"),
        ("stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261", "SmartHome Bench LLM/smartbench_0011.mp4", "SmartHome Bench LLM"),
        ("stec_SmartHome_Bench_LLM__smartbench_0019_8ed6f623", "SmartHome Bench LLM/smartbench_0019.mp4", "SmartHome Bench LLM"),
        ("stec_SmartHome_Bench_LLM__smartbench_0234_2daa087d", "SmartHome Bench LLM/smartbench_0234.mp4", "SmartHome Bench LLM"),
        ("stec_SmartHome_Bench_LLM__smartbench_0242_00b6fb8d", "SmartHome Bench LLM/smartbench_0242.mp4", "SmartHome Bench LLM"),
        ("stec__nh_nhau__1_069_1_1ffaa30b", "Đánh nhau/1_069_1.mp4", "Đánh nhau"),
        ("stec__nh_nhau__1_071_1_08978003", "Đánh nhau/1_071_1.mp4", "Đánh nhau"),
    ]
    for vid, path, split in dup_vids:
        save_embeddings(rng.normal(size=(6, dim)).astype(np.float32), "fake/siglip2", vid, 2.0, cache_dir)
        rows.append({"video_id": vid, "path": path, "dataset": "data_stec", "split": split, "n_frames": "", "fps": ""})

    manifest = tmp_path / "stec_dedup.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)

    ext_csv = tmp_path / "ext_gt.csv"
    with open(ext_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "event_type"])
        w.writeheader()
        w.writerows([
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0292_3d836d1c", "event_type": "Unauthorized_Access"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261", "event_type": "Normal"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0019_8ed6f623", "event_type": "Normal"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0234_2daa087d", "event_type": "Stealing"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0242_00b6fb8d", "event_type": "Stealing"},
        ])

    res = evaluate_datastec(
        manifest, ckpt, cache_dir=cache_dir, device="cpu",
        exclude_unknown=True, external_labels_path=ext_csv,
        deduplicate=True, domain_filter="smarthome_ring", train_head=False,
    )
    assert res["deduplicate"] is True
    assert res["n_duplicates_removed"] == 1
    assert res["n_label_conflicts"] == 1
    assert res["domain_filter"] == "smarthome_ring"
    assert res["n_evaluated"] == 5
    assert res["category_counts"]["Unauthorized_Access"] == 1
    assert res["category_counts"]["Stealing"] == 2
    assert res["category_counts"]["Normal"] == 2
    assert "smarthome_ring" in res["domain_breakdown"]
    assert "parking_lot_bench" not in res["domain_breakdown"]

    # Hostile domain_filter rejected
    with pytest.raises(ValueError):
        evaluate_datastec(manifest, ckpt, cache_dir=cache_dir, device="cpu", domain_filter="nonexistent_domain")


def test_compute_normal_reference_scores_recovers_domain_shifted_auc_and_handles_edge_cases():
    from scripts.eval_datastec import compute_normal_reference_scores

    rng = np.random.default_rng(99)
    # Simulate Ring doorbell domain: Normal frames cluster around +e0, Anomalous frames have a burst around +e1
    # while raw MIL gives ~0.90 to BOTH (coin-flip raw AUC = 0.5)
    embs = []
    is_anom = []
    mil_scores = []
    for _ in range(8):
        base = np.zeros((10, 8), dtype=np.float32)
        base[:, 0] = 1.0
        base += rng.normal(0.0, 0.05, size=(10, 8)).astype(np.float32)
        embs.append(base)
        is_anom.append(False)
        mil_scores.append(0.90)
    for _ in range(8):
        base = np.zeros((10, 8), dtype=np.float32)
        base[:, 0] = 1.0
        base[4:7, 0] = 0.0
        base[4:7, 1] = 1.0
        base += rng.normal(0.0, 0.05, size=(10, 8)).astype(np.float32)
        embs.append(base)
        is_anom.append(True)
        mil_scores.append(0.90)

    res = compute_normal_reference_scores(embs, is_anom, calib_frac=0.25, seed=42, mil_scores=mil_scores)
    assert res["calibrated"] is True
    assert res["protocol"] == "training_free_normal_reference"
    assert res["n_calib_normal"] == 2
    assert res["n_eval_normal"] == 6
    assert res["n_eval_anomalous"] == 8
    assert res["raw_mil_eval_auc"] == pytest.approx(0.5, abs=1e-4)
    assert res["normref_video_auc"] > 0.95

    # Review Focus #4: < 2 normal videos -> graceful uncalibrated result, no crash, no leak
    tiny = compute_normal_reference_scores(embs[:1] + embs[8:10], [False, True, True], calib_frac=0.25, seed=42)
    assert tiny["calibrated"] is False
    assert tiny["normref_video_auc"] is None
    assert tiny["reason"] is not None

    # Hostile calib_frac rejected
    with pytest.raises(ValueError):
        compute_normal_reference_scores(embs, is_anom, calib_frac=1.0)


def test_compute_normal_reference_scores_blended_auc_is_order_invariant_on_tied_mil():
    """Important #1: tied MIL scores (e.g. saturated at 1.0) must use mid-ranks so blend AUC is order-invariant."""
    from scripts.eval_datastec import compute_normal_reference_scores

    rng = np.random.default_rng(7)
    # 2 normal calib + 4 eval normals + 4 eval anomalies; all eval MIL scores tied at 1.0
    norm_embs = [np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (6, 1)) + rng.normal(0, 0.01, (6, 4)).astype(np.float32) for _ in range(6)]
    anom_embs = [np.tile(np.array([0.8, 0.6, 0.0, 0.0], dtype=np.float32), (6, 1)) + rng.normal(0, 0.01, (6, 4)).astype(np.float32) for _ in range(4)]

    # Order A: normals first, then anomalies; all tied at MIL=1.0
    res_a = compute_normal_reference_scores(
        norm_embs + anom_embs,
        [False] * 6 + [True] * 4,
        calib_frac=0.33,
        seed=42,
        mil_scores=[1.0] * 10,
        mil_blend=0.5,
    )
    # Order B: anomalies first, then normals; same tied MIL=1.0 (use same normal bank by keeping calib normals separate)
    res_b = compute_normal_reference_scores(
        anom_embs + norm_embs,
        [True] * 4 + [False] * 6,
        calib_frac=0.33,
        seed=42,
        mil_scores=[1.0] * 10,
        mil_blend=0.5,
    )
    # With tied MIL=1.0, mid-ranks assign identical 0.5 to every video -> blend depends only on normref -> exact match!
    assert res_a["blended_video_auc"] == pytest.approx(res_b["blended_video_auc"], abs=1e-4)
    # Also test partial ties (4 tied at 1.0 across both classes + 2 lower normals)
    embs_mix = norm_embs + anom_embs
    mil_a = [0.1, 0.1, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    mil_b = [1.0, 1.0, 1.0, 1.0, 0.1, 0.1, 0.2, 0.2, 1.0, 1.0]
    r1 = compute_normal_reference_scores(embs_mix, [False] * 6 + [True] * 4, calib_frac=0.33, seed=42, mil_scores=mil_a, mil_blend=0.9)
    r2 = compute_normal_reference_scores(anom_embs + norm_embs, [True] * 4 + [False] * 6, calib_frac=0.33, seed=42, mil_scores=mil_b, mil_blend=0.9)
    assert r1["blended_video_auc"] == pytest.approx(r2["blended_video_auc"], abs=1e-4)


def test_train_datastec_multiclass_head_group_aware_prevents_single_group_leakage():
    """Important #2: train_datastec_multiclass_head with groups= must not split a single shoot across train and val."""
    from scripts.eval_datastec import train_datastec_multiclass_head

    rng = np.random.default_rng(17)
    feats = np.vstack([
        rng.normal(loc=2.0, scale=0.2, size=(10, 8)),
        rng.normal(loc=-2.0, scale=0.2, size=(10, 8)),
        rng.normal(loc=0.0, scale=0.2, size=(6, 8)),
    ]).astype(np.float32)
    labels = ["Normal"] * 10 + ["Stealing"] * 10 + ["Guard_Policy_Violation"] * 6
    groups = [f"n_{i}" for i in range(10)] + [f"s_{i}" for i in range(10)] + ["shoot_20260806"] * 6

    res = train_datastec_multiclass_head(feats, labels, epochs=40, seed=42, groups=groups)
    assert res["group_split_used"] is True
    # All 6 Guard_Policy_Violation clips must be EITHER all in train (val support == 0) OR all in val (recall == 0.0)
    gp = res["per_class"]["Guard_Policy_Violation"]
    assert gp["support"] in (0, 6)
    if gp["support"] == 6:
        assert gp["recall"] == 0.0





