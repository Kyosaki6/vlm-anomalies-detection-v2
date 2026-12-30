# -*- coding: utf-8 -*-
"""Precompute and cache 2-fps person-centric crop embeddings & 4-D interaction kinematics."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.datasets.sharding import parse_shard_spec, shard_of  # noqa: E402
from vad.features.person_crops import (  # noqa: E402
    compute_person_interaction_kinematics,
    decode_sampled_frames_rgb,
    detect_person_boxes_yolo,
    load_person_crop_embeddings,
    load_person_kinematics,
    pool_person_crop_embeddings,
    save_person_crop_embeddings,
    save_person_kinematics,
    select_active_person_boxes,
)


def _row_matches_classes(row: Mapping[str, str], classes_lower: set[str]) -> bool:
    for col in ("class", "label", "event_type", "category"):
        val = (row.get(col) or "").strip().lower()
        if val and val in classes_lower:
            return True
    vid = (row.get("video_id") or "").strip().lower()
    path_str = (row.get("path") or "").strip().lower().replace("\\", "/")
    path_parts = [p for p in path_str.split("/") if p]
    for cls in classes_lower:
        if vid.startswith(cls) or cls in path_parts:
            return True
    return False


def _filter_rows_by_classes(
    rows: Sequence[Mapping[str, str]], classes_arg: str | None
) -> list[Mapping[str, str]]:
    if not classes_arg:
        return list(rows)
    wanted = {c.strip().lower() for c in classes_arg.split(",") if c.strip()}
    if not wanted:
        return list(rows)
    return [r for r in rows if _row_matches_classes(r, wanted)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="manifests/ucf_test.csv")
    p.add_argument("--out-dir", default="cache/person_crops")
    p.add_argument(
        "--classes",
        default=None,
        help="Optional comma-separated class filter, e.g. Shoplifting,Burglary,Stealing,Normal",
    )
    p.add_argument("--shard", default="1/1", help="Deterministic shard spec k/N (1-based)")
    p.add_argument("--resume", action="store_true", help="Skip videos already cached in out-dir")
    p.add_argument("--sample-fps", type=float, default=2.0)
    p.add_argument("--max-persons", type=int, default=2)
    p.add_argument("--pad-frac", type=float, default=0.20)
    p.add_argument("--pool", choices=["mean", "max"], default="mean")
    p.add_argument("--detector", choices=["yolo", "opencv"], default="yolo")
    p.add_argument("--yolo-model", default="yolo11n.pt")
    p.add_argument("--yolo-conf", type=float, default=0.25)
    p.add_argument("--embed-model", default="google/siglip2-base-patch16-384")
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--skip-unreadable", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--fake",
        action="store_true",
        help="CPU smoke mode: OpenCV MOG2 fallback + FakeEmbedder (no GPU / downloads)",
    )
    args = p.parse_args(argv)

    shard_idx, n_shards = parse_shard_spec(args.shard)
    out_dir = Path(args.out_dir)
    emb_dir = out_dir / "embeddings"
    kin_dir = out_dir / "kinematics"

    with open(args.manifest, newline="", encoding="utf-8-sig") as f:
        all_rows = list(csv.DictReader(f))

    class_rows = _filter_rows_by_classes(all_rows, args.classes)
    rows = [
        r for r in class_rows if shard_of(r["video_id"].strip(), n_shards) == shard_idx
    ]
    if args.dry_run:
        print(
            f"[dry-run] shard {args.shard}: {len(rows)}/{len(class_rows)} "
            f"(filtered from {len(all_rows)}) videos -> {out_dir}"
        )
        return 0

    emb_dir.mkdir(parents=True, exist_ok=True)
    kin_dir.mkdir(parents=True, exist_ok=True)

    # Lazy GPU / model initialization only when actually running
    yolo_model = None
    detector = "opencv" if args.fake else args.detector
    if args.fake:
        from vad.fakes import FakeEmbedder

        embedder = FakeEmbedder(dim=16)
    else:
        from vad.embed.siglip import SigLIPEmbedder

        embedder = SigLIPEmbedder(
            model_id=args.embed_model,
            device=args.device,
            dtype=args.dtype,
            batch_size=args.batch_size,
        )
        if detector == "yolo":
            from ultralytics import YOLO

            yolo_model = YOLO(args.yolo_model)

    t0 = time.time()
    computed = 0
    cached = 0
    skipped = 0

    for idx, r in enumerate(rows, start=1):
        vid = r["video_id"].strip()
        if (
            args.resume
            and load_person_crop_embeddings(vid, emb_dir) is not None
            and load_person_kinematics(vid, kin_dir) is not None
        ):
            cached += 1
            continue
        try:
            frames = decode_sampled_frames_rgb(r["path"], sample_fps=args.sample_fps)
            if detector == "yolo":
                det_boxes = detect_person_boxes_yolo(
                    frames,
                    model_name=args.yolo_model,
                    device=args.device,
                    conf=args.yolo_conf,
                    yolo_model=yolo_model,
                )
            else:
                det_boxes = None

            selected_boxes = select_active_person_boxes(
                frames,
                det_boxes_per_frame=det_boxes,
                max_persons=args.max_persons,
                pad_frac=args.pad_frac,
            )
            emb = pool_person_crop_embeddings(
                frames, selected_boxes, embedder, pool=args.pool
            )
            kin = compute_person_interaction_kinematics(frames, selected_boxes)
            save_person_crop_embeddings(emb, vid, emb_dir)
            save_person_kinematics(kin, vid, kin_dir)
            computed += 1
        except (FileNotFoundError, RuntimeError):
            if not args.skip_unreadable:
                raise
            skipped += 1

        if idx % 25 == 0 or idx == len(rows):
            print(
                f"[{idx}/{len(rows)}] shard={args.shard} computed={computed} "
                f"cached={cached} skipped={skipped} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    print(
        f"Done person crops cache (shard {args.shard}): "
        f"computed={computed}, cached={cached}, skipped={skipped}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
