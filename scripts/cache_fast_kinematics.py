# -*- coding: utf-8 -*-
"""Precompute and cache 10-fps CPU OpenCV fast kinematics & fire-flicker features."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.datasets.sharding import parse_shard_spec, shard_of  # noqa: E402
from vad.features.fast_kinematics import (  # noqa: E402
    extract_fast_kinematics_video,
    load_fast_kinematics,
    save_fast_kinematics,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="manifests/datastec_videos.csv")
    p.add_argument("--out-dir", default="cache/fast_kinematics")
    p.add_argument("--shard", default="1/1", help="Deterministic shard spec k/N (1-based)")
    p.add_argument("--resume", action="store_true", help="Skip videos already cached in out-dir")
    p.add_argument("--sample-fps", type=float, default=10.0)
    p.add_argument("--target-fps", type=float, default=2.0)
    p.add_argument("--max-side", type=int, default=320)
    p.add_argument("--skip-unreadable", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    shard_idx, n_shards = parse_shard_spec(args.shard)
    out_dir = Path(args.out_dir)

    with open(args.manifest, newline="", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    rows = [
        r for r in all_rows if shard_of(r["video_id"].strip(), n_shards) == shard_idx
    ]
    if args.dry_run:
        print(
            f"[dry-run] shard {args.shard}: {len(rows)}/{len(all_rows)} videos -> {out_dir}"
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    computed = 0
    cached = 0
    skipped = 0

    for idx, r in enumerate(rows, start=1):
        vid = r["video_id"].strip()
        if args.resume and load_fast_kinematics(vid, out_dir) is not None:
            cached += 1
            continue
        try:
            vec = extract_fast_kinematics_video(
                r["path"],
                sample_fps=args.sample_fps,
                target_fps=args.target_fps,
                max_side=args.max_side,
            )
            save_fast_kinematics(vec, vid, out_dir)
            computed += 1
        except (FileNotFoundError, RuntimeError):
            if not args.skip_unreadable:
                raise
            skipped += 1
        if idx % 50 == 0 or idx == len(rows):
            print(
                f"[{idx}/{len(rows)}] shard={args.shard} computed={computed} "
                f"cached={cached} skipped={skipped} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    print(
        f"Done fast kinematics cache (shard {args.shard}): "
        f"computed={computed}, cached={cached}, skipped={skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
