# -*- coding: utf-8 -*-
"""Unit tests for scripts/eval_datastec.py (CPU-only, no model downloads)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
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
