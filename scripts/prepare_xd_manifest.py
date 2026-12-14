# -*- coding: utf-8 -*-
"""Build XD-Violence manifest CSVs (train/test) with probed fps, n_frames, and multi-labels.

Usage:
    python scripts/prepare_xd_manifest.py \
        --video-dir datasets/xd_violence/train \
        --split train \
        --out manifests/xd_train.csv

    python scripts/prepare_xd_manifest.py \
        --video-dir datasets/xd_violence/test \
        --split test \
        --annotations datasets/xd_violence/annotations.txt \
        --out manifests/xd_test.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.datasets.xd_violence import load_xd_annotations, parse_xd_filename_labels  # noqa: E402
from vad.io.video import probe_video  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
FIELDNAMES = ("video_id", "path", "dataset", "split", "n_frames", "fps", "labels")


def build_xd_manifest(
    video_dir: str | Path,
    split: str,
    out_csv: str | Path,
    repo_root: str | Path = ROOT,
    probe: bool = True,
    annotations_path: str | Path | None = None,
    allow_absolute: bool = False,
    dry_run: bool = False,
    exclude_dirs: tuple[str, ...] = (),
) -> int:
    """Scan `video_dir` (single or comma-separated dirs) for XD-Violence videos and write manifest CSV."""
    vdirs = [Path(s.strip()) for s in str(video_dir).split(",") if s.strip()]
    for vd in vdirs:
        if not vd.is_dir():
            raise FileNotFoundError(f"Video directory not found: {vd}")
    root = Path(repo_root).resolve()
    excluded = set(exclude_dirs)

    files = sorted(
        (
            p
            for vd in vdirs
            for p in vd.rglob("*")
            if p.is_file()
            and p.suffix.lower() in VIDEO_EXTS
            and not (excluded & set(p.relative_to(vd).parts[:-1]))
        ),
        key=lambda p: p.stem,
    )
    if not files:
        raise ValueError(f"No video files found in {vdirs}")

    rows: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for p in files:
        vid = p.stem
        if vid in seen_ids:
            raise ValueError(f"Duplicate video_id in {vdirs}: {vid!r}")
        seen_ids.add(vid)
        labels = parse_xd_filename_labels(vid)

        resolved = p.resolve()
        if allow_absolute:
            rel_path = resolved.as_posix()
        else:
            try:
                rel_path = resolved.relative_to(root).as_posix()
            except ValueError:
                rel_path = p.as_posix()

        if probe:
            n_frames, fps = probe_video(p)
        else:
            n_frames, fps = "", 24.0

        rows.append(
            {
                "video_id": vid,
                "path": rel_path,
                "dataset": "xd_violence",
                "split": split,
                "n_frames": n_frames,
                "fps": fps,
                "labels": "|".join(labels),
            }
        )

    if annotations_path is not None:
        anns = load_xd_annotations(annotations_path)
        missing = sorted(set(anns.keys()) - seen_ids)
        if missing:
            raise ValueError(
                f"Annotated XD-Violence test videos missing from {vdirs} ({len(missing)}): {missing[:10]}"
            )

    if not dry_run:
        out = Path(out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            w.writeheader()
            w.writerows(rows)

    return len(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video-dir", required=True)
    p.add_argument("--split", choices=("train", "test"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--annotations", default=None, help="Optional annotations.txt to cross-check test videos")
    p.add_argument("--exclude-dir", default="", help="Comma-separated subdirectory names to exclude")
    p.add_argument("--no-probe", action="store_true", help="Skip OpenCV video probing (defaults to 24.0 fps)")
    p.add_argument("--allow-absolute", action="store_true", help="Emit absolute video paths")
    p.add_argument("--dry-run", action="store_true", help="Validate without writing CSV")
    args = p.parse_args(argv)

    excl = tuple(s.strip() for s in args.exclude_dir.split(",") if s.strip())
    count = build_xd_manifest(
        video_dir=args.video_dir,
        split=args.split,
        out_csv=args.out,
        repo_root=ROOT,
        probe=not args.no_probe,
        annotations_path=args.annotations,
        allow_absolute=args.allow_absolute,
        dry_run=args.dry_run,
        exclude_dirs=excl,
    )
    print(f"{'[dry-run] ' if args.dry_run else ''}Wrote {count} XD-Violence ({args.split}) rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
