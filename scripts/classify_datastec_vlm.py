# -*- coding: utf-8 -*-
"""Zero-shot Qwen3-VL-8B multi-class clip classifier & Unknown-folder triage for Data_stec.

Classifies Data_stec clips into the 6 canonical S-TEC classes + Unknown using evenly sampled
frames (12-16 frames per clip) so motion-dependent ultra-low-shot classes such as
`Unauthorized_Access` (fence-jumping, n=3) and static `Sleeping_On_Duty` can be separated
without relying on static single-frame text prototypes.

Resumable: predictions are appended per video to `--out` JSONL. Optional `--export-review-csv`
exports Unknown-folder (`SmartHome Bench LLM`) predictions sorted by confidence descending in a
format directly compatible with `scripts/eval_datastec.py --external-labels`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_datastec import map_datastec_folder_to_event  # noqa: E402
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.verify.qwen3_soft import DEFAULT_QWEN3_MODEL_ID, JsonRunner, Qwen3SoftVerifier  # noqa: E402

DEFAULT_EMBED_MODEL_ID = "google/siglip2-so400m-patch14-384"

STEC_VLM_CLASSES = (
    "Normal",
    "Stealing",
    "Fighting",
    "Fallen_Person",
    "Sleeping_On_Duty",
    "Unauthorized_Access",
    "Unknown",
)

SYSTEM_STEC_CLASSIFY = (
    "You are a precision CCTV surveillance incident classifier. "
    "Inspect the chronological sequence of frames carefully and classify the primary event into ONE of:\n"
    "- Normal: routine walking, standing, shopping, or normal guard duty with no incident.\n"
    "- Stealing: stealing, shoplifting, pocketing merchandise, or taking property without authorization.\n"
    "- Fighting: physical fighting, punching, kicking, brawling, or violent altercation.\n"
    "- Fallen_Person: a person collapsing, tripping, falling down, or lying incapacitated on the floor/ground.\n"
    "- Sleeping_On_Duty: a guard or worker sitting or lying motionless with head down/asleep at a post or desk.\n"
    "- Unauthorized_Access: climbing or jumping over a fence, gate, or barrier, or entering a restricted area.\n"
    "- Unknown: an abnormal event is clearly occurring but does not fit any class above.\n"
    "Reply with a single valid JSON object ONLY: "
    '{"event_type": "<one of the 7 classes>", "confidence": <float 0..1>, "caption": "<one factual sentence>"}.'
)

USER_STEC_CLASSIFY = (
    "Classify the event shown in these chronological CCTV frames. "
    "Pay close attention to motion across frames (climbing/jumping a barrier vs collapsing to the floor vs "
    "remaining completely motionless at a desk/chair). Return ONLY valid JSON."
)

FrameLoader = Callable[[str, int], list[Any]]


def find_peak_motion_window_s(
    embs: np.ndarray,
    sample_fps: float,
    window_s: float = 8.0,
) -> tuple[float, float]:
    """Locate the peak-motion / peak-background-deviation window [start_s, end_s] of length window_s."""
    if not (math.isfinite(sample_fps) and sample_fps > 0.0):
        raise ValueError(f"sample_fps must be finite and > 0, got {sample_fps}")
    if not (math.isfinite(window_s) and window_s > 0.0):
        raise ValueError(f"window_s must be finite and > 0, got {window_s}")
    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2-D embeddings, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("embeddings contain NaN or Inf")

    t_len = int(arr.shape[0])
    dur = float(t_len / sample_fps)
    if dur <= window_s or t_len <= 1:
        return (0.0, round(dur, 3))

    u = arr / np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-8)
    vel = np.zeros(t_len, dtype=np.float32)
    vel[1:] = np.linalg.norm(u[1:] - u[:-1], axis=-1)
    bg_dev = np.linalg.norm(u - u.mean(axis=0, keepdims=True), axis=-1)
    score = vel + 0.5 * bg_dev
    peak_idx = int(np.argmax(score))
    t_peak = (peak_idx + 0.5) / sample_fps

    half = window_s / 2.0
    start_s = max(0.0, t_peak - half)
    end_s = min(dur, start_s + window_s)
    start_s = max(0.0, end_s - window_s)
    return (round(float(start_s), 3), round(float(end_s), 3))


def _peak_zoom_frame_loader(
    video_path: str,
    n_frames: int,
    start_s: float,
    end_s: float,
    max_side: int = 640,
) -> list[Any]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video has 0 frames: {video_path}")
    i0 = max(0, min(total - 1, int(round(start_s * fps))))
    i1 = max(i0, min(total - 1, int(round(end_s * fps))))
    idxs = np.linspace(i0, i1, max(1, min(n_frames, i1 - i0 + 1))).round().astype(int).tolist()
    frames: list[Any] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if max_side > 0 and max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            frames.append(img)
    cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {video_path} in [{start_s}, {end_s}]")
    return frames


def _default_frame_loader(video_path: str, n_frames: int = 12, max_side: int = 640) -> list[Any]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Video has 0 frames: {video_path}")
    idxs = np.linspace(0, max(0, total - 1), min(n_frames, total)).round().astype(int).tolist()
    frames: list[Any] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if max_side > 0 and max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            frames.append(img)
    cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")
    return frames


def parse_vlm_class_json(raw: str) -> dict[str, Any]:
    """Strictly parse 7-class Data_stec JSON output; raise ValueError if malformed or invalid."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in VLM response: {raw[:80]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed JSON in VLM response: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("VLM JSON root must be an object")

    ev = str(data.get("event_type", "")).strip()
    if ev not in STEC_VLM_CLASSES:
        raise ValueError(f"Invalid event_type={ev!r}; expected one of {STEC_VLM_CLASSES}")
    try:
        conf = float(data["confidence"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"Missing or non-numeric confidence: {e}") from e
    if not (math.isfinite(conf) and 0.0 <= conf <= 1.0):
        raise ValueError(f"confidence must be finite in [0, 1], got {conf}")
    caption = str(data.get("caption", "")).strip()
    return {"event_type": ev, "confidence": conf, "caption": caption}


def load_vlm_class_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[str(d["video_id"])] = d
    return out


def classify_datastec_videos(
    manifest_path: str | Path,
    out_jsonl: str | Path,
    export_review_csv: str | Path | None = None,
    only_labelled: bool = False,
    only_unknown: bool = False,
    n_frames: int = 12,
    model_id: str = DEFAULT_QWEN3_MODEL_ID,
    device: str | None = None,
    quantization: str = "bf16",
    max_attempts: int = 2,
    json_runner: JsonRunner | None = None,
    frame_loader: FrameLoader | None = None,
    skip_unreadable: bool = False,
    peak_zoom: bool = False,
    zoom_window_s: float = 8.0,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL_ID,
    embed_fps: float = 2.0,
) -> dict[str, Any]:
    """Run resumable Qwen3-VL multi-class classification over Data_stec manifest rows."""
    if only_labelled and only_unknown:
        raise ValueError("Cannot set both only_labelled and only_unknown")

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_vlm_class_cache(out_path)

    verifier = (
        Qwen3SoftVerifier(model_id=model_id, device=device, quantization=quantization, json_runner=json_runner)
        if json_runner is None
        else None
    )
    runner = json_runner if json_runner is not None else verifier._run_json_real  # type: ignore[union-attr]
    loader = frame_loader or _default_frame_loader

    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    total = 0
    newly = 0
    errors = 0
    skipped_unreadable = 0
    unknown_records: list[dict[str, Any]] = []

    for r in rows:
        vid = str(r["video_id"]).strip()
        raw_folder = r.get("split") or r.get("path", "")
        mapped_lbl, _ = map_datastec_folder_to_event(raw_folder)
        is_unk = mapped_lbl == "Unknown"
        if only_labelled and is_unk:
            continue
        if only_unknown and not is_unk:
            continue
        total += 1

        if vid in cached:
            rec = cached[vid]
        else:
            try:
                if peak_zoom and frame_loader is None and has_cached(embed_model, vid, embed_fps, cache_dir):
                    embs = load_embeddings(embed_model, vid, embed_fps, cache_dir)
                    dur_s = float(len(embs) / embed_fps)
                    if dur_s > zoom_window_s:
                        z_start, z_end = find_peak_motion_window_s(embs, sample_fps=embed_fps, window_s=zoom_window_s)
                        frames = _peak_zoom_frame_loader(r["path"], n_frames, z_start, z_end)
                    else:
                        frames = loader(r["path"], n_frames)
                else:
                    frames = loader(r["path"], n_frames)
            except (FileNotFoundError, RuntimeError):
                if not skip_unreadable:
                    raise
                skipped_unreadable += 1
                continue
            parsed: dict[str, Any] | None = None
            last_err: Exception | None = None
            for attempt in range(max(1, max_attempts)):
                u_prompt = (
                    USER_STEC_CLASSIFY
                    if attempt == 0
                    else USER_STEC_CLASSIFY + " Output strict JSON only, no markdown or extra text."
                )
                raw = runner(SYSTEM_STEC_CLASSIFY, u_prompt, frames)
                try:
                    parsed = parse_vlm_class_json(raw)
                    break
                except ValueError as e:
                    last_err = e
            if parsed is None:
                errors += 1
                raise RuntimeError(f"Failed to classify {vid} after {max_attempts} attempts: {last_err}")
            rec = {"video_id": vid, **parsed}
            with open(out_path, "a", encoding="utf-8") as f_out:
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            cached[vid] = rec
            newly += 1

        if is_unk:
            unknown_records.append(rec)

    if export_review_csv is not None:
        rev_path = Path(export_review_csv)
        rev_path.parent.mkdir(parents=True, exist_ok=True)
        unknown_records.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        with open(rev_path, "w", newline="", encoding="utf-8") as f_csv:
            w = csv.DictWriter(f_csv, fieldnames=["video_id", "event_type", "confidence", "caption"])
            w.writeheader()
            for rec in unknown_records:
                w.writerow({
                    "video_id": rec["video_id"],
                    "event_type": rec["event_type"],
                    "confidence": rec["confidence"],
                    "caption": rec.get("caption", ""),
                })

    return {
        "total_videos": total,
        "newly_classified": newly,
        "cached_reused": total - newly - skipped_unreadable,
        "skipped_unreadable": skipped_unreadable,
        "errors": errors,
        "out_jsonl": str(out_path),
        "review_csv": str(export_review_csv) if export_review_csv is not None else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="manifests/datastec_videos.csv")
    p.add_argument("--out", default="results/datastec_vlm_preds.jsonl")
    p.add_argument("--export-review-csv", default=None)
    p.add_argument("--only-labelled", action="store_true")
    p.add_argument("--only-unknown", action="store_true")
    p.add_argument("--skip-unreadable", action="store_true", help="Skip corrupt/unreadable videos instead of aborting")
    p.add_argument("--peak-zoom", action="store_true", help="Zoom sampling onto peak-motion window using cached embeddings")
    p.add_argument("--zoom-window-s", type=float, default=8.0, help="Peak-motion zoom window length in seconds")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL_ID)
    p.add_argument("--embed-fps", type=float, default=2.0)
    p.add_argument("--n-frames", type=int, default=12)
    p.add_argument("--model", default=DEFAULT_QWEN3_MODEL_ID)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--quantization", default="bf16", choices=["bf16", "fp16", "8bit"])
    args = p.parse_args(argv)

    summary = classify_datastec_videos(
        manifest_path=args.manifest,
        out_jsonl=args.out,
        export_review_csv=args.export_review_csv,
        only_labelled=args.only_labelled,
        only_unknown=args.only_unknown,
        skip_unreadable=args.skip_unreadable,
        peak_zoom=args.peak_zoom,
        zoom_window_s=args.zoom_window_s,
        cache_dir=args.cache_dir,
        embed_model=args.embed_model,
        embed_fps=args.embed_fps,
        n_frames=args.n_frames,
        model_id=args.model,
        device=args.device,
        quantization=args.quantization,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
