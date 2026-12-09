# -*- coding: utf-8 -*-
"""Build manifests/datastec_videos.csv from all videos in data/Data_stec/.

Usage:
    python scripts/prepare_datastec_manifest.py
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_STEC = ROOT / "data" / "Data_stec"
OUT_CSV = ROOT / "manifests" / "datastec_videos.csv"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _safe_id(rel_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", rel_path.with_suffix("").as_posix().replace("/", "__"))
    h = hashlib.sha256(rel_path.as_posix().encode("utf-8")).hexdigest()[:8]
    return f"stec_{stem}_{h}"


def main() -> int:
    if not DATA_STEC.exists():
        raise FileNotFoundError(f"Missing {DATA_STEC}")

    rows = []
    for p in sorted(DATA_STEC.rglob("*")):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            rel = p.relative_to(ROOT)
            rows.append({
                "video_id": _safe_id(p.relative_to(DATA_STEC)),
                "path": rel.as_posix(),
                "dataset": "data_stec",
                "split": p.relative_to(DATA_STEC).parts[0],
                "n_frames": "",
                "fps": "",
            })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} videos -> {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
