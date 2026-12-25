# -*- coding: utf-8 -*-
"""Leakage-guarded calibration of VERA guiding-question normal logit priors on val_tune (Task 6).

Measures each VERA_BASE_QUESTIONS key's median (logit_yes - logit_no) on normal clips from
`--val-manifest` (strictly blocking any overlap with `--forbidden-manifests`), and writes
`configs/vera_priors.json` atomically so `Qwen3SoftVerifier` can subtract normal-scene question
bias before max / noisy_or aggregation.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_c3_soft_vlm import _default_clip_loader  # noqa: E402
from scripts.generate_train_pseudo_labels import (  # noqa: E402
    _is_normal_row,
    _read_manifest_rows,
    _resolve_video_path,
    assert_no_manifest_overlap,
)
from vad.verify.qwen3_soft import (  # noqa: E402
    DEFAULT_QWEN3_MODEL_ID,
    VERA_BASE_QUESTIONS,
    Qwen3SoftVerifier,
)
from vad.verify.visual_prompt import preprocess_clip_frames  # noqa: E402

ClipFrameLoader = Callable[[str, tuple[float, ...]], list[Any]]


def calibrate_vera_priors(
    val_manifest: Path,
    forbidden_manifests: Sequence[Path],
    out_path: Path,
    verifier: Qwen3SoftVerifier,
    clip_loader: ClipFrameLoader | None = None,
    max_videos: int = 40,
    clip_s: float = 10.0,
    n_frames: int = 8,
    low_light_clahe: bool = False,
    motion_roi_zoom: bool = False,
    max_side: int = 640,
) -> dict[str, Any]:
    """Calibrate per-question normal logit priors strictly on val_tune normal videos."""
    t0 = time.time()
    all_rows = _read_manifest_rows(val_manifest)
    assert_no_manifest_overlap(all_rows, forbidden_manifests)

    normal_rows = [r for r in all_rows if _is_normal_row(r)]
    if max_videos > 0:
        normal_rows = normal_rows[:max_videos]
    if not normal_rows:
        raise ValueError(f"No normal videos found in {val_manifest}")

    loader = clip_loader or _default_clip_loader
    runner = verifier._logit_runner or verifier._run_logits_real

    diffs_by_key: dict[str, list[float]] = {k: [] for k in VERA_BASE_QUESTIONS}
    n_clips = 0

    for row in normal_rows:
        vid = row["video_id"].strip()
        n_f = int(row.get("n_frames") or 0)
        fps = float(row.get("fps") or 30.0)
        dur = (n_f / fps) if (n_f > 0 and fps > 0) else clip_s
        mid = dur * 0.5
        s = max(0.0, mid - clip_s * 0.5)
        e = min(dur, s + clip_s)
        ts = tuple(round(float(t), 3) for t in np.linspace(s, e, max(1, n_frames)))
        frames = loader(_resolve_video_path(row["path"], vid), ts)
        from PIL import Image

        if (low_light_clahe or motion_roi_zoom) and frames and isinstance(frames[0], Image.Image):
            frames = preprocess_clip_frames(
                frames,
                low_light_clahe=low_light_clahe,
                motion_roi_zoom=motion_roi_zoom,
                max_side=max_side,
            )
        for key, q in VERA_BASE_QUESTIONS.items():
            user = f"No prior context.\n\nFocused Visual Check: {q}\nReply with a single word: Yes or No."
            ly, ln = runner(verifier.SYSTEM_SOFT_VERA, user, frames)
            fy, fn = float(ly), float(ln)
            if not (math.isfinite(fy) and math.isfinite(fn)):
                raise ValueError(f"Non-finite VLM logits for {vid} ({key}): yes={ly}, no={ln}")
            diffs_by_key[key].append(fy - fn)
        n_clips += 1

    priors = {k: round(float(np.median(vals)), 4) if vals else 0.0 for k, vals in diffs_by_key.items()}
    payload = {
        "priors": priors,
        "source_manifest": str(val_manifest),
        "n_clips": n_clips,
        "low_light_clahe": bool(low_light_clahe),
        "motion_roi_zoom": bool(motion_roi_zoom),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-manifest", default="manifests/ucf_val_tune.csv")
    p.add_argument("--forbidden-manifests", default="manifests/ucf_test.csv,manifests/xd_test.csv")
    p.add_argument("--out", default="configs/vera_priors.json")
    p.add_argument("--vlm-model", default=DEFAULT_QWEN3_MODEL_ID)
    p.add_argument("--max-videos", type=int, default=40)
    p.add_argument("--clip-s", type=float, default=10.0)
    p.add_argument("--n-frames", type=int, default=8)
    p.add_argument("--low-light-clahe", action="store_true")
    p.add_argument("--motion-roi-zoom", action="store_true")
    p.add_argument("--max-side", type=int, default=640)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)

    forbidden = [Path(s.strip()) for s in args.forbidden_manifests.split(",") if s.strip()]
    verifier = Qwen3SoftVerifier(model_id=args.vlm_model, device=args.device, prompt_domain="vera_decomposed")
    res = calibrate_vera_priors(
        val_manifest=Path(args.val_manifest),
        forbidden_manifests=forbidden,
        out_path=Path(args.out),
        verifier=verifier,
        max_videos=args.max_videos,
        clip_s=args.clip_s,
        n_frames=args.n_frames,
        low_light_clahe=args.low_light_clahe,
        motion_roi_zoom=args.motion_roi_zoom,
        max_side=args.max_side,
    )
    print(f"Calibrated VERA priors on {res['n_clips']} normal val clips -> {args.out}: {res['priors']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
