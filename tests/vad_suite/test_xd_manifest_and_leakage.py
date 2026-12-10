# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import pytest

from scripts.check_leakage import check_all_leakage, check_leakage, make_splits
from scripts.prepare_xd_manifest import build_xd_manifest


def test_build_xd_manifest_and_split_zero_leakage(tmp_path):
    train_dir = tmp_path / "datasets" / "xd_violence" / "train"
    test_dir = tmp_path / "datasets" / "xd_violence" / "test"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    for i in range(6):
        (train_dir / f"vid_norm_{i}_label_A.mp4").write_bytes(b"")
        (train_dir / f"vid_fight_{i}_label_B1-0-0.mp4").write_bytes(b"")
        (train_dir / f"vid_multi_{i}_label_B2-B4-0.mp4").write_bytes(b"")
    (test_dir / "test_norm_label_A.mp4").write_bytes(b"")
    (test_dir / "test_shoot_label_B2-0-0.mp4").write_bytes(b"")

    ann = tmp_path / "annotations.txt"
    ann.write_text("test_shoot_label_B2-0-0 5 20\n", encoding="utf-8")

    tr_csv = tmp_path / "manifests" / "xd_train.csv"
    te_csv = tmp_path / "manifests" / "xd_test.csv"
    assert build_xd_manifest(train_dir, "train", tr_csv, repo_root=tmp_path, probe=False) == 18
    assert build_xd_manifest(test_dir, "test", te_csv, repo_root=tmp_path, probe=False, annotations_path=ann) == 2

    with open(tr_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["dataset"] == "xd_violence"
    assert any(r["labels"] == "Shooting|Riot" for r in rows)

    kb_csv = tmp_path / "manifests" / "xd_train_kb.csv"
    val_csv = tmp_path / "manifests" / "xd_val_tune.csv"
    n_kb, n_val = make_splits(tr_csv, te_csv, kb_csv, val_csv, val_frac=0.16)
    assert n_kb + n_val == 18 and n_val >= 3
    check_leakage(te_csv, kb_csv, val_csv)
    check_all_leakage(tmp_path / "manifests")


def test_build_xd_manifest_raises_on_missing_annotated_video(tmp_path):
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    (test_dir / "present_label_A.mp4").write_bytes(b"")
    ann = tmp_path / "annotations.txt"
    ann.write_text("missing_label_B1-0-0 1 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing_label_B1-0-0"):
        build_xd_manifest(test_dir, "test", tmp_path / "out.csv", repo_root=tmp_path, probe=False, annotations_path=ann)
