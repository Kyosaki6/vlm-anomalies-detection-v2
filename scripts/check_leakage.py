# -*- coding: utf-8 -*-
"""Anti-leakage gate & stratified train_kb / val_tune splitter for UCF-Crime.

Usage:
    # Generate manifests/ucf_train_kb.csv and manifests/ucf_val_tune.csv (deterministic, stratified):
    python scripts/check_leakage.py --make-splits

    # Verify zero overlap between test, train_kb, and val_tune (exits non-zero on any leak):
    python scripts/check_leakage.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests"


def _read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _class_from_row(row: dict[str, str]) -> str:
    if row.get("dataset") == "xd_violence":
        labels = row.get("labels", "").strip()
        if labels:
            return labels.split("|")[0]
        from vad.datasets.xd_violence import parse_xd_filename_labels
        return parse_xd_filename_labels(row["video_id"])[0]
    # Path format: datasets/ucf_crime/train/<ClassName>/<video_id>.mp4
    parts = Path(row["path"]).parts
    if len(parts) >= 2:
        return parts[-2]
    return "Unknown"


def make_splits(
    train_manifest: Path,
    test_manifest: Path,
    out_train_kb: Path,
    out_val_tune: Path,
    val_frac: float = 0.155,
) -> tuple[int, int]:
    """Deterministically split ucf_train.csv into train_kb (~84.5%) and val_tune (~15.5%),
    stratified by class folder and strictly excluding any video_id in ucf_test.csv.
    """
    test_ids = {r["video_id"] for r in _read_rows(test_manifest)}
    train_rows = _read_rows(train_manifest)

    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in train_rows:
        if r["video_id"] in test_ids:
            raise RuntimeError(f"LEAKAGE in source train manifest: {r['video_id']} is in test!")
        by_class[_class_from_row(r)].append(r)

    train_kb_rows: list[dict[str, str]] = []
    val_tune_rows: list[dict[str, str]] = []

    for cls in sorted(by_class):
        # Deterministic SHA-256 order per class (independent of Python hash seed)
        items = sorted(
            by_class[cls],
            key=lambda r: hashlib.sha256(f"split_v1:{r['video_id']}".encode()).hexdigest(),
        )
        n_val = max(1, round(len(items) * val_frac))
        for r in items[:n_val]:
            row_copy = dict(r)
            row_copy["split"] = "val_tune"
            val_tune_rows.append(row_copy)
        for r in items[n_val:]:
            row_copy = dict(r)
            row_copy["split"] = "train_kb"
            train_kb_rows.append(row_copy)

    fieldnames = list(train_rows[0].keys())
    for out_path, rows in ((out_train_kb, train_kb_rows), (out_val_tune, val_tune_rows)):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    return len(train_kb_rows), len(val_tune_rows)


def check_leakage(
    test_manifest: Path,
    train_kb_manifest: Path,
    val_tune_manifest: Path,
) -> None:
    test_ids = {r["video_id"] for r in _read_rows(test_manifest)}
    train_kb_ids = {r["video_id"] for r in _read_rows(train_kb_manifest)}
    val_tune_ids = {r["video_id"] for r in _read_rows(val_tune_manifest)}

    leak_train = test_ids & train_kb_ids
    leak_val = test_ids & val_tune_ids
    overlap_tv = train_kb_ids & val_tune_ids

    if leak_train or leak_val or overlap_tv:
        raise RuntimeError(
            f"LEAKAGE DETECTED: test∩train_kb={len(leak_train)}, "
            f"test∩val_tune={len(leak_val)}, train_kb∩val_tune={len(overlap_tv)}"
        )
    print(
        f"OK: 0 leakage. test={len(test_ids)}, train_kb={len(train_kb_ids)}, "
        f"val_tune={len(val_tune_ids)} (sum={len(train_kb_ids) + len(val_tune_ids)})"
    )


def check_all_leakage(manifest_dir: Path = MANIFESTS) -> None:
    """Verify zero overlap across all available UCF-Crime and XD-Violence split manifests."""
    groups = (
        ("ucf", manifest_dir / "ucf_test.csv", manifest_dir / "ucf_train_kb.csv", manifest_dir / "ucf_val_tune.csv"),
        ("xd", manifest_dir / "xd_test.csv", manifest_dir / "xd_train_kb.csv", manifest_dir / "xd_val_tune.csv"),
    )
    all_test: set[str] = set()
    all_train: set[str] = set()
    all_val: set[str] = set()
    checked = 0
    for name, te, kb, va in groups:
        if te.is_file() and kb.is_file() and va.is_file():
            check_leakage(te, kb, va)
            all_test |= {r["video_id"] for r in _read_rows(te)}
            all_train |= {r["video_id"] for r in _read_rows(kb)}
            all_val |= {r["video_id"] for r in _read_rows(va)}
            checked += 1
    if checked == 0:
        raise FileNotFoundError(f"No complete (test, train_kb, val_tune) manifest sets found in {manifest_dir}")
    cross_tr = all_test & all_train
    cross_va = all_test & all_val
    cross_tv = all_train & all_val
    if cross_tr or cross_va or cross_tv:
        raise RuntimeError(
            f"CROSS-DATASET LEAKAGE: test∩train_kb={len(cross_tr)}, "
            f"test∩val_tune={len(cross_va)}, train_kb∩val_tune={len(cross_tv)}"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--make-splits", action="store_true", help="Create train_kb and val_tune manifests")
    p.add_argument("--check-all", action="store_true", help="Verify zero leakage across all UCF and XD manifests")
    p.add_argument("--train", default=str(MANIFESTS / "ucf_train.csv"))
    p.add_argument("--test", default=str(MANIFESTS / "ucf_test.csv"))
    p.add_argument("--train-kb", default=str(MANIFESTS / "ucf_train_kb.csv"))
    p.add_argument("--val-tune", default=str(MANIFESTS / "ucf_val_tune.csv"))
    args = p.parse_args(argv)

    if args.check_all:
        check_all_leakage(MANIFESTS)
        return 0

    if args.make_splits:
        n_kb, n_val = make_splits(
            Path(args.train), Path(args.test), Path(args.train_kb), Path(args.val_tune)
        )
        print(f"Wrote train_kb={n_kb} -> {args.train_kb}")
        print(f"Wrote val_tune={n_val} -> {args.val_tune}")

    check_leakage(Path(args.test), Path(args.train_kb), Path(args.val_tune))
    return 0


if __name__ == "__main__":
    sys.exit(main())
