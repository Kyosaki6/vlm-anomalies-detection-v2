# -*- coding: utf-8 -*-
"""Unit tests for scripts/eval_temporal_mil.py (CPU-only, no model downloads)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.eval_temporal_mil import (
    EvalInputError,
    compute_operating_point_metrics,
    evaluate_temporal_mil,
    main,
    score_embeddings_mil,
)
from vad.datasets.ucf_crime import Annotation
from vad.embed.cache import save_embeddings
from vad.models.temporal_mil import TemporalMILModel


def _make_dummy_checkpoint(path: Path, in_dim: int = 32, hidden_dim: int = 16) -> TemporalMILModel:
    torch.manual_seed(7)
    model = TemporalMILModel(in_dim=in_dim, hidden_dim=hidden_dim, num_layers=1, num_heads=2, dropout=0.0)
    model.eval()
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "in_dim": in_dim,
                "hidden_dim": hidden_dim,
                "num_layers": 1,
                "num_heads": 2,
                "dropout": 0.0,
                "model_id": "fake/siglip2",
                "fps": 2.0,
                "debias_beta": 0.5,
                "top_k_frac": 0.125,
            },
            "best_val_video_auc": 0.95,
            "epoch": 1,
        },
        path,
    )
    return model


def test_score_embeddings_mil_full_and_sliding_window():
    torch.manual_seed(0)
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    model.eval()
    embs = np.random.randn(40, 16).astype(np.float32)

    probs_full = score_embeddings_mil(model, embs, debias_beta=0.5, window_len=0)
    assert probs_full.shape == (40,)
    assert np.all((probs_full >= 0.0) & (probs_full <= 1.0))

    probs_win, aligned = score_embeddings_mil(
        model, embs, debias_beta=0.5, window_len=16, stride=8, return_aligned=True
    )
    assert probs_win.shape == (40,)
    assert aligned.shape == (40, 16)
    norms = np.linalg.norm(aligned, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_score_embeddings_mil_rejects_hostile_input():
    model = TemporalMILModel(in_dim=8, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    with pytest.raises(EvalInputError):
        score_embeddings_mil(model, np.zeros((0, 8), dtype=np.float32))
    bad = np.ones((10, 8), dtype=np.float32)
    bad[3, 2] = np.nan
    with pytest.raises(EvalInputError):
        score_embeddings_mil(model, bad)


def test_operating_point_metrics_uses_half_open_gt_convention():
    # Inclusive frame [30, 59] at 30 fps -> [1.0, 2.0) seconds.
    # Window at sample index 2 (fps=2 -> [1.0, 1.5)) overlaps; sample index 4 ([2.0, 2.5)) does NOT overlap.
    rows = [
        {"video_id": "Abuse001", "n_frames": 150, "fps": 30.0},
        {"video_id": "Normal001", "n_frames": 150, "fps": 30.0},
    ]
    annotations = {
        "Abuse001": Annotation("Abuse001", "Abuse", ((30, 59),)),
        "Normal001": Annotation("Normal001", "Normal", ()),
    }
    # 10 snippets at 2 fps (5s video)
    s_anom = np.array([0.1, 0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    s_norm = np.array([0.1] * 10)
    op = compute_operating_point_metrics(
        rows, [s_anom, s_norm], annotations, sample_fps=2.0, threshold=0.5, min_len_s=0.5, merge_gap_s=1.0
    )
    assert op["recalled_incidents"] == 1
    assert op["total_incidents"] == 1
    assert op["incident_recall"] == 1.0
    assert op["window_precision"] == 1.0
    assert op["n_false_alarms"] == 0
    assert op["fa_per_hour"] == 0.0


def test_evaluate_temporal_mil_cli_end_to_end(tmp_path: Path):
    ckpt_path = tmp_path / "mil.pt"
    _make_dummy_checkpoint(ckpt_path, in_dim=16, hidden_dim=8)
    cache_dir = tmp_path / "cache"

    rng = np.random.default_rng(42)
    save_embeddings(rng.normal(size=(10, 16)).astype(np.float32), "fake/siglip2", "Abuse001", 2.0, cache_dir)
    save_embeddings(rng.normal(size=(10, 16)).astype(np.float32), "fake/siglip2", "Normal001", 2.0, cache_dir)

    manifest = tmp_path / "test.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerow({"video_id": "Abuse001", "path": "a.mp4", "dataset": "ucf", "split": "test", "n_frames": 150, "fps": 30.0})
        w.writerow({"video_id": "Normal001", "path": "n.mp4", "dataset": "ucf", "split": "test", "n_frames": 150, "fps": 30.0})

    ann = tmp_path / "ann.txt"
    ann.write_text("Abuse001.mp4 Abuse 30 89 -1 -1\nNormal001.mp4 Normal -1 -1 -1 -1\n", encoding="utf-8")

    out_json = tmp_path / "out.json"
    rc = main([
        "--checkpoint", str(ckpt_path),
        "--manifest", str(manifest),
        "--annotations", str(ann),
        "--cache-dir", str(cache_dir),
        "--out", str(out_json),
        "--ema-alpha", "0.5",
        "--median-kernel", "3",
        "--n-bootstraps", "20",
        "--device", "cpu",
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["n_videos"] == 2
    assert payload["n_frames"] == 300
    assert 0.0 <= payload["auc_micro"] <= 1.0
    assert payload["eval_params"]["ema_alpha"] == 0.5
    assert payload["eval_params"]["median_kernel"] == 3


def test_normal_anchored_debias_prevents_majority_anomaly_inversion():
    from scripts.eval_temporal_mil import normal_anchored_debias

    normal_proto = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    # 80% anomalous video ([0, 1, 0, 0]) + 20% normal ([1, 0, 0, 0])
    embs = np.vstack([
        np.tile([0.0, 1.0, 0.0, 0.0], (80, 1)),
        np.tile([1.0, 0.0, 0.0, 0.0], (20, 1)),
    ]).astype(np.float32)
    out = normal_anchored_debias(embs, normal_anchor=normal_proto, beta=0.5, video_normal_frac=0.3)
    assert out.shape == embs.shape and np.isfinite(out).all()
    # Anomalous frames stay strongly aligned with [0, 1, 0, 0] (> 0.8), NOT zeroed/inverted!
    assert float(out[:80, 1].mean()) > 0.8
    # 100%-anomalous video falls back to normal_proto cleanly without inversion
    all_abn = np.tile([0.0, 1.0, 0.0, 0.0], (20, 1)).astype(np.float32)
    out_all = normal_anchored_debias(all_abn, normal_anchor=normal_proto, beta=0.5)
    assert np.isfinite(out_all).all() and float(out_all[:, 1].mean()) > 0.8

    # 90%-anomalous video (only 10% normal < video_normal_frac=0.3): must NOT let anomalous frames into bg!
    abn_v = np.array([0.2, 0.98, 0.0, 0.0], dtype=np.float32)
    abn_v = abn_v / np.linalg.norm(abn_v)
    norm_v = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    embs_90 = np.vstack([np.tile(abn_v, (90, 1)), np.tile(norm_v, (10, 1))]).astype(np.float32)
    out_90 = normal_anchored_debias(embs_90, normal_anchor=normal_proto, beta=0.8, video_normal_frac=0.3, min_normal_sim=0.5)
    # Pure normal bg = [1,0,0,0] -> abn - 0.8*norm has negative dim-0 (-0.6) and huge dim-1 (+0.98);
    # if anomalous frames leaked into bg, dim-0 would stay positive (~+0.2)!
    assert float(out_90[:90, 0].mean()) < -0.3 and float(out_90[:90, 1].mean()) > 0.8


def test_score_embeddings_mil_accepts_normal_anchor():
    torch.manual_seed(0)
    model = TemporalMILModel(in_dim=8, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0).eval()
    normal_proto = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    all_abn = np.tile([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (16, 1)).astype(np.float32)
    p_plain = score_embeddings_mil(model, all_abn, debias_beta=0.5)
    p_anchored = score_embeddings_mil(model, all_abn, debias_beta=0.5, normal_anchor=normal_proto)
    assert p_anchored.shape == (16,) and np.isfinite(p_anchored).all()
    assert not np.allclose(p_plain, p_anchored)
