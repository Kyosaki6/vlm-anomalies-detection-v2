# -*- coding: utf-8 -*-
"""Precompute and cache 6-D pose/silhouette physics vectors for Data_stec videos."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.features.pose_physics import (  # noqa: E402
    extract_pose_physics_yolo,
    extract_silhouette_physics_opencv,
    load_pose_physics,
    save_pose_physics,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="manifests/datastec_videos.csv")
    p.add_argument("--out-dir", default="cache/pose_physics")
    p.add_argument("--backend", choices=["opencv", "yolo"], default="opencv")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip-unreadable", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    t0 = time.time()
    computed = 0
    cached = 0
    skipped = 0
    for idx, r in enumerate(rows, start=1):
        vid = r["video_id"].strip()
        if load_pose_physics(vid, out_dir) is not None:
            cached += 1
            continue
        try:
            if args.backend == "yolo":
                vec = extract_pose_physics_yolo(r["path"], sample_fps=args.fps, device=args.device)
            else:
                vec = extract_silhouette_physics_opencv(r["path"], sample_fps=args.fps)
            save_pose_physics(vec, vid, out_dir)
            computed += 1
        except (FileNotFoundError, RuntimeError):
            if not args.skip_unreadable:
                raise
            skipped += 1
        if idx % 50 == 0 or idx == len(rows):
            print(
                f"[{idx}/{len(rows)}] computed={computed} cached={cached} skipped={skipped} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
    print(f"Done pose physics cache ({args.backend}): computed={computed}, cached={cached}, skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
