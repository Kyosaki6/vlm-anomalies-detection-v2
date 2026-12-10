# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import numpy as np
import torch

from scripts.train_temporal_mil import build_dataset_sampler, main as train_main
from vad.embed.cache import save_embeddings
from vad.models.temporal_mil import mil_align_text_loss, multilabel_mil_align_text_loss


def test_multilabel_mil_align_matches_single_label_and_handles_multihot():
    torch.manual_seed(0)
    logits = torch.randn(3, 10)
    aligned = torch.nn.functional.normalize(torch.randn(3, 10, 16), dim=-1)
    text_embs = torch.nn.functional.normalize(torch.randn(15, 16), dim=-1)
    cls_idx = torch.tensor([0, 7, 10], dtype=torch.long)
    multihot = torch.zeros(3, 15)
    multihot[0, 0] = 1.0
    multihot[1, 7] = 1.0
    multihot[2, 10] = 1.0

    l_single = mil_align_text_loss(logits, aligned, cls_idx, text_embs)
    l_multi = multilabel_mil_align_text_loss(logits, aligned, multihot, text_embs)
    assert torch.allclose(l_single, l_multi, atol=1e-5)

    # Multi-positive row (Fighting + Riot) and all-zero skipped row
    multihot[1, 14] = 1.0
    multihot[2] = 0.0
    l_mix = multilabel_mil_align_text_loss(logits, aligned, multihot, text_embs)
    assert torch.isfinite(l_mix) and l_mix.item() > 0.0

    # All-zero batch -> zero loss, finite
    l_empty = multilabel_mil_align_text_loss(logits, aligned, torch.zeros(3, 15), text_embs)
    assert l_empty.item() == 0.0


def test_build_dataset_sampler_balances_imbalanced_datasets():
    ds_list = ["ucf_crime"] * 10 + ["xd_violence"] * 90
    sampler = build_dataset_sampler(ds_list, seed=42)
    draws = [ds_list[i] for i in list(sampler)]
    ucf_frac = draws.count("ucf_crime") / len(draws)
    assert 0.35 <= ucf_frac <= 0.65


def test_joint_train_end_to_end_cpu_with_dual_val_and_init_ckpt(tmp_path):
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(1)
    ucf_rows, xd_rows = [], []
    for i in range(4):
        for vid, cls in ((f"Normal_Videos_{i}", "Normal"), (f"Fighting00{i}_x264", "Fighting")):
            save_embeddings(rng.standard_normal((12, 16)).astype(np.float16), "fake/model", vid, 2.0, cache_dir)
            ucf_rows.append({"video_id": vid, "path": f"datasets/ucf/{cls}/{vid}.mp4", "dataset": "ucf_crime", "split": "train_kb"})
        for vid, lbl in ((f"xd_{i}_label_A", "Normal"), (f"xd_{i}_label_B1-B4-0", "Fighting|Riot")):
            save_embeddings(rng.standard_normal((12, 16)).astype(np.float16), "fake/model", vid, 2.0, cache_dir)
            xd_rows.append({"video_id": vid, "path": f"datasets/xd/{vid}.mp4", "dataset": "xd_violence", "split": "train_kb", "labels": lbl})

    def _write(path, rows, cols):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    ucf_m, xd_m = tmp_path / "ucf.csv", tmp_path / "xd.csv"
    _write(ucf_m, ucf_rows, ["video_id", "path", "dataset", "split"])
    _write(xd_m, xd_rows, ["video_id", "path", "dataset", "split", "labels"])

    out_pt = tmp_path / "joint.pt"
    rc = train_main([
        "--model", "fake/model", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", f"{ucf_m},{xd_m}",
        "--val-manifest", str(ucf_m), "--extra-val-manifest", str(xd_m),
        "--balance-datasets", "--debias-beta", "0.5", "--xd-debias-beta", "0.0",
        "--multiscale", "--epochs", "2", "--batch-size", "4", "--hidden-dim", "32",
        "--out", str(out_pt),
    ])
    assert rc == 0 and out_pt.is_file()
    ckpt = torch.load(out_pt, map_location="cpu", weights_only=False)
    assert ckpt["config"]["debias_beta_by_dataset"] == {"ucf_crime": 0.5, "xd_violence": 0.0}

    # Stage-2 80/20 mixed-replay fine-tune from --init-checkpoint
    out_ft = tmp_path / "ft.pt"
    rc2 = train_main([
        "--model", "fake/model", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", f"{ucf_m},{xd_m}",
        "--val-manifest", str(ucf_m), "--extra-val-manifest", str(xd_m),
        "--init-checkpoint", str(out_pt), "--dataset-weights", "ucf_crime=0.8,xd_violence=0.2",
        "--epochs", "1", "--batch-size", "4", "--hidden-dim", "32", "--lr", "2e-5",
        "--out", str(out_ft),
    ])
    assert rc2 == 0 and out_ft.is_file()
