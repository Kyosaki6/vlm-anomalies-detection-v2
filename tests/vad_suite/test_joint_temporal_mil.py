# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import numpy as np
import pytest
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


def test_build_class_balanced_sampler_boosts_rare_classes_and_preserves_dataset_share():
    from scripts.train_temporal_mil import build_class_balanced_sampler

    # ucf_crime: 50 Normal + 90 Fighting + 10 Shoplifting; xd_violence: 10 Normal + 20 Fighting
    datasets = ["ucf_crime"] * 150 + ["xd_violence"] * 30
    mh = []
    for _ in range(50):
        v = np.zeros(15, dtype=np.float32)
        v[0] = 1.0  # Normal
        mh.append(v)
    for _ in range(90):
        v = np.zeros(15, dtype=np.float32)
        v[7] = 1.0  # Fighting
        mh.append(v)
    for _ in range(10):
        v = np.zeros(15, dtype=np.float32)
        v[11] = 1.0  # Shoplifting
        mh.append(v)
    for _ in range(10):
        v = np.zeros(15, dtype=np.float32)
        v[0] = 1.0  # Normal
        mh.append(v)
    for _ in range(20):
        v = np.zeros(15, dtype=np.float32)
        v[7] = 1.0
        mh.append(v)

    sampler = build_class_balanced_sampler(datasets, mh, class_power=0.5, seed=42)
    w = sampler.weights.numpy()
    # Inside ucf_crime abnormal classes, inverse-sqrt ratio: sqrt(90/10) == 3.0
    assert w[140] / w[50] == pytest.approx(3.0, rel=1e-4)
    # Normal keeps 50% of ucf_crime mass (0.25 of total) and 50% of xd_violence mass (0.25 of total)
    ucf_norm_mass = float(w[:50].sum())
    ucf_abn_mass = float(w[50:150].sum())
    xd_norm_mass = float(w[150:160].sum())
    xd_abn_mass = float(w[160:].sum())
    assert ucf_norm_mass == pytest.approx(ucf_abn_mass, rel=1e-4)
    assert xd_norm_mass == pytest.approx(xd_abn_mass, rel=1e-4)
    assert (ucf_norm_mass + ucf_abn_mass) == pytest.approx(xd_norm_mass + xd_abn_mass, rel=1e-4)


def test_joint_train_cli_with_motion_delta_film_and_class_balance(tmp_path):
    from scripts.eval_temporal_mil import load_mil_checkpoint, score_embeddings_mil

    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(7)
    ucf_rows, xd_rows = [], []
    for i in range(4):
        for vid, cls in ((f"Normal_Videos_{i}", "Normal"), (f"Shoplifting00{i}_x264", "Shoplifting")):
            save_embeddings(rng.standard_normal((12, 16)).astype(np.float16), "fake/model", vid, 2.0, cache_dir)
            ucf_rows.append({"video_id": vid, "path": f"datasets/ucf/{cls}/{vid}.mp4", "dataset": "ucf_crime", "split": "train_kb"})
        for vid, lbl in ((f"xd_{i}_label_A", "Normal"), (f"xd_{i}_label_B6-0-0", "RoadAccidents")):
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

    out_pt = tmp_path / "v3.pt"
    rc = train_main([
        "--model", "fake/model", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", f"{ucf_m},{xd_m}",
        "--val-manifest", str(ucf_m), "--extra-val-manifest", str(xd_m),
        "--balance-datasets", "--balance-classes", "--class-balance-power", "0.5",
        "--use-motion-delta", "--domain-film",
        "--multiscale", "--top-k-fracs", "0.03,0.125",
        "--epochs", "2", "--batch-size", "4", "--hidden-dim", "32",
        "--out", str(out_pt),
    ])
    assert rc == 0 and out_pt.is_file()
    model, cfg = load_mil_checkpoint(out_pt, device="cpu")
    assert cfg["use_motion_delta"] is True
    assert cfg["num_domains"] == 2
    assert cfg["domain_to_idx"] == {"ucf_crime": 0, "xd_violence": 1}
    probs = score_embeddings_mil(model, rng.standard_normal((12, 16)).astype(np.float32), debias_beta=0.0, domain_id=1)
    assert probs.shape == (12,) and np.isfinite(probs).all()


def test_init_checkpoint_warm_start_allows_new_optional_modules_and_rejects_dropping():
    from scripts.train_temporal_mil import load_init_checkpoint_weights
    from vad.models.temporal_mil import TemporalMILModel

    legacy = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    v3 = TemporalMILModel(
        in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, use_motion_delta=True, num_domains=2
    )
    # Warm-starting v3 from legacy checkpoint succeeds (missing keys are strictly new optional modules)
    load_init_checkpoint_weights(v3, {"state_dict": legacy.state_dict()})
    assert torch.allclose(v3.c_head[1].weight, legacy.c_head[1].weight)

    # Reverse direction (loading v3 weights into legacy model) must fail loudly rather than dropping FiLM/delta
    with pytest.raises(RuntimeError):
        load_init_checkpoint_weights(legacy, {"state_dict": v3.state_dict()})


def test_eval_video_metric_applies_default_domain_when_map_missing():
    from torch.utils.data import DataLoader
    from scripts.train_temporal_mil import collate_padded, eval_video_metric
    from vad.models.temporal_mil import TemporalMILModel

    torch.manual_seed(0)
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, num_domains=2).eval()
    with torch.no_grad():
        # Make domain 0 strongly separate from unconditioned (gamma=0, beta=0)
        model.domain_gamma.weight[0].fill_(2.0)
        model.domain_beta.weight[0].fill_(1.5)

    x_norm = torch.zeros(6, 16)
    x_anom = torch.ones(6, 16)
    mh = torch.zeros(15)
    batch = [
        (x_norm, 0.0, mh, "Normal_0", "ucf_crime"),
        (x_anom, 1.0, mh, "Fighting_0", "ucf_crime"),
    ]
    loader = DataLoader(batch, batch_size=2, shuffle=False, collate_fn=collate_padded)
    # Without domain_to_idx, eval_video_metric must still apply default domain 0 (same as explicit {"ucf_crime": 0})
    auc_explicit = eval_video_metric(model, loader, torch.device("cpu"), 0.25, domain_to_idx={"ucf_crime": 0})
    auc_default = eval_video_metric(model, loader, torch.device("cpu"), 0.25, domain_to_idx=None)
    assert auc_default == pytest.approx(auc_explicit)


def test_pseudo_peak_crop_preserves_native_2fps_burst_in_long_video(tmp_path):
    from scripts.train_temporal_mil import CachedVideoDataset

    cache_dir = tmp_path / "cache"
    pseudo_dir = tmp_path / "pseudo"
    pseudo_dir.mkdir()
    # 600-token video with unit-norm angle encoding exact frame index and a 4-token burst at 410..413
    theta = np.arange(600, dtype=np.float32) * (np.pi / 1200.0)
    embs = np.zeros((600, 16), dtype=np.float32)
    embs[:, 0] = np.cos(theta)
    embs[:, 1] = np.sin(theta)
    save_embeddings(embs.astype(np.float16), "fake/model", "RoadAccidents001_x264", 2.0, cache_dir)
    pseudo = np.full(600, 0.1, dtype=np.float16)
    pseudo[410:414] = 0.95
    np.save(pseudo_dir / "RoadAccidents001_x264.npy", pseudo)

    mpath = tmp_path / "train.csv"
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "RoadAccidents001_x264", "path": "a.mp4", "dataset": "ucf_crime"})

    np.random.seed(42)
    ds = CachedVideoDataset(
        mpath, "fake/model", 2.0, cache_dir, max_len=256, training=True,
        pseudo_label_dir=pseudo_dir, crop_mode="pseudo_peak",
    )
    hits = 0
    for _ in range(20):
        x, _, _, _, _, py, has_p = ds[0]
        assert x.shape == (256, 16) and has_p is True
        # Native-resolution contiguous slice has step == 1 everywhere
        idxs = np.round(np.arctan2(x[:, 1].numpy(), x[:, 0].numpy()) * (1200.0 / np.pi))
        assert np.all(np.diff(idxs) == 1.0)
        if (py >= 0.9).sum().item() == 4:
            hits += 1
    assert hits >= 10


def test_v6_train_cli_end_to_end_with_normal_memory_accel_semantic_moe(tmp_path):
    from scripts.eval_temporal_mil import load_mil_checkpoint

    cache_dir = tmp_path / "cache"
    pseudo_dir = tmp_path / "pseudo"
    pseudo_dir.mkdir()
    rng = np.random.default_rng(11)
    rows = []
    for i in range(4):
        for vid, cls in ((f"Normal_Videos_{i}", "Normal"), (f"Shoplifting00{i}_x264", "Shoplifting"), (f"Arson00{i}_x264", "Arson")):
            save_embeddings(rng.standard_normal((16, 16)).astype(np.float16), "fake/model", vid, 2.0, cache_dir)
            if cls != "Normal":
                p = np.full(16, 0.1, dtype=np.float16)
                p[6:10] = 0.95
                np.save(pseudo_dir / f"{vid}.npy", p)
            rows.append({"video_id": vid, "path": f"datasets/ucf/{cls}/{vid}.mp4", "dataset": "ucf_crime", "split": "train_kb"})

    mpath = tmp_path / "ucf.csv"
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split"])
        w.writeheader()
        w.writerows(rows)

    out_pt = tmp_path / "v6.pt"
    rc = train_main([
        "--model", "fake/model", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", str(mpath), "--val-manifest", str(mpath),
        "--use-motion-delta", "--use-accel-delta", "--num-normal-memory", "8", "--normal-memory-weight", "0.1",
        "--num-experts", "4", "--moe-balance-weight", "0.05", "--semantic-moe-weight", "0.15",
        "--pseudo-label-dir", str(pseudo_dir), "--pseudo-weight", "0.5", "--pseudo-class-balance",
        "--crop-mode", "pseudo_peak", "--epochs", "2", "--batch-size", "4", "--hidden-dim", "16",
        "--out", str(out_pt),
    ])
    assert rc == 0 and out_pt.is_file()
    model, cfg = load_mil_checkpoint(out_pt, device="cpu")
    assert cfg["use_accel_delta"] is True and cfg["num_normal_memory"] == 8
    assert model.use_accel_delta is True and model.num_normal_memory == 8


def test_pseudo_peak_crop_relabels_normal_only_contiguous_slice_as_negative_bag(tmp_path):
    from scripts.train_temporal_mil import CachedVideoDataset

    cache_dir = tmp_path / "cache_hn"
    pseudo_dir = tmp_path / "pseudo_hn"
    pseudo_dir.mkdir()
    # 600-token abnormal video where pseudo-label peak is ONLY at indices 580..590; indices 0..579 are 0.05 (normal)
    save_embeddings(np.ones((600, 16), dtype=np.float16), "fake/model", "Burglary001_x264", 2.0, cache_dir)
    pseudo = np.full(600, 0.05, dtype=np.float16)
    pseudo[580:590] = 0.95
    np.save(pseudo_dir / "Burglary001_x264.npy", pseudo)

    mpath = tmp_path / "train_hn.csv"
    with open(mpath, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "Burglary001_x264", "path": "a.mp4", "dataset": "ucf_crime"})

    np.random.seed(0)
    ds = CachedVideoDataset(
        mpath, "fake/model", 2.0, cache_dir, max_len=128, training=True,
        pseudo_label_dir=pseudo_dir, crop_mode="pseudo_peak",
    )
    saw_clean_neg_crop = False
    saw_pos_crop = False
    for _ in range(40):
        _, lbl, _, _, _, py, has_p = ds[0]
        assert has_p is True
        if bool((py >= 0.5).any().item()):
            assert lbl == 1.0
            saw_pos_crop = True
        else:
            # A contiguous crop with zero snippets >= 0.5 must be labeled 0.0 (hard-negative bag)!
            assert lbl == 0.0
            saw_clean_neg_crop = True
    assert saw_pos_crop and saw_clean_neg_crop
