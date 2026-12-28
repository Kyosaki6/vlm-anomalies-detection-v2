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

from scripts.eval_datastec import load_external_labels, map_datastec_folder_to_event  # noqa: E402
from scripts.eval_temporal_mil import load_mil_checkpoint, score_embeddings_mil  # noqa: E402
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.verify.qwen3_soft import DEFAULT_QWEN3_MODEL_ID, JsonRunner, LogitRunner, Qwen3SoftVerifier  # noqa: E402
from vad.verify.visual_prompt import enhance_low_light_clahe  # noqa: E402

DEFAULT_EMBED_MODEL_ID = "google/siglip2-so400m-patch14-384"

PAIRWISE_DISAMBIG_PROMPTS: dict[tuple[str, str], tuple[str, str]] = {
    ("Stealing", "Unauthorized_Access"): (
        "You are a precision CCTV incident disambiguator separating Stealing from Unauthorized_Access. "
        "Answer with a single word: Yes if the person steals/takes property, or No if they only trespass/climb/enter without taking items.",
        "Look closely at these chronological CCTV frames. Is the person taking, pocketing, carrying away an object/package, "
        "or tampering with a parked vehicle/property (Stealing = Yes), rather than ONLY climbing/jumping a fence/gate or entering "
        "a restricted area without stealing an item (Unauthorized_Access = No)? Reply Yes or No.",
    ),
    ("Fallen_Person", "Sleeping_On_Duty"): (
        "You are a precision CCTV incident disambiguator separating Fallen_Person from Sleeping_On_Duty. "
        "Answer with a single word: Yes if a person falls or lies incapacitated on the floor/ground, or No if a guard/worker is sleeping seated/at a post.",
        "Look closely at these chronological CCTV frames. Does a person slip, trip, collapse, or lie fallen on the floor/walkway "
        "(Fallen_Person = Yes), rather than a guard/worker sitting or leaning motionless asleep at a desk/chair/post "
        "(Sleeping_On_Duty = No)? Reply Yes or No.",
    ),
}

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


def find_mil_peak_window_s(
    mil_probs: np.ndarray,
    sample_fps: float,
    window_s: float = 8.0,
) -> tuple[float, float]:
    """Locate 8s window centered on smoothed TemporalMIL peak (avoids headlight L2 velocity noise)."""
    if not (math.isfinite(sample_fps) and sample_fps > 0.0):
        raise ValueError(f"sample_fps must be finite and > 0, got {sample_fps}")
    if not (math.isfinite(window_s) and window_s > 0.0):
        raise ValueError(f"window_s must be finite and > 0, got {window_s}")
    p = np.asarray(mil_probs, dtype=np.float32).reshape(-1)
    if p.size == 0 or not np.isfinite(p).all():
        raise ValueError("mil_probs must be non-empty and finite")
    dur = float(p.size / sample_fps)
    if dur <= window_s or p.size <= 1:
        return (0.0, round(dur, 3))
    if p.size >= 3:
        smooth = np.convolve(p, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    else:
        smooth = p
    peak_idx = int(np.argmax(smooth))
    t_peak = (peak_idx + 0.5) / sample_fps
    half = window_s / 2.0
    start_s = max(0.0, t_peak - half)
    end_s = min(dur, start_s + window_s)
    start_s = max(0.0, end_s - window_s)
    return (round(float(start_s), 3), round(float(end_s), 3))


def disambiguate_pair_vlm(
    verifier: Qwen3SoftVerifier,
    frames: Sequence[Any],
    class_a: str,
    class_b: str,
) -> tuple[str, float]:
    """Run single-token Yes/No GraphRAG pairwise disambiguation between two confused S-TEC classes."""
    key = (class_a, class_b)
    if key in PAIRWISE_DISAMBIG_PROMPTS:
        sys_p, usr_p = PAIRWISE_DISAMBIG_PROMPTS[key]
        p_a = verifier.score_clip_with_prompt(frames, sys_p, usr_p)
        return (class_a if p_a >= 0.5 else class_b), float(p_a)
    rev_key = (class_b, class_a)
    if rev_key in PAIRWISE_DISAMBIG_PROMPTS:
        sys_p, usr_p = PAIRWISE_DISAMBIG_PROMPTS[rev_key]
        p_b = verifier.score_clip_with_prompt(frames, sys_p, usr_p)
        p_a = 1.0 - float(p_b)
        return (class_a if p_a >= 0.5 else class_b), float(p_a)
    raise ValueError(f"Unsupported pairwise disambiguation pair: ({class_a!r}, {class_b!r})")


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
    external_labels_path: str | Path | None = None,
    n_frames: int = 12,
    model_id: str = DEFAULT_QWEN3_MODEL_ID,
    device: str | None = None,
    quantization: str = "bf16",
    max_attempts: int = 2,
    json_runner: JsonRunner | None = None,
    logit_runner: LogitRunner | None = None,
    frame_loader: FrameLoader | None = None,
    skip_unreadable: bool = False,
    peak_zoom: bool = False,
    zoom_window_s: float = 8.0,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL_ID,
    embed_fps: float = 2.0,
    mil_checkpoint: str | Path | None = None,
    low_light_clahe: bool = False,
    mode: str = "classify",
) -> dict[str, Any]:
    """Run resumable Qwen3-VL multi-class classification or pairwise disambiguation over Data_stec."""
    if only_labelled and only_unknown:
        raise ValueError("Cannot set both only_labelled and only_unknown")
    if mode not in ("classify", "pairwise"):
        raise ValueError(f"mode must be 'classify' or 'pairwise', got {mode!r}")

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cached = load_vlm_class_cache(out_path) if mode == "classify" else {}
    cached_pairs: set[tuple[str, str, str]] = set()
    if mode == "pairwise" and out_path.is_file():
        with open(out_path, encoding="utf-8-sig") as f_in:
            for ln in f_in:
                ln = ln.strip()
                if not ln:
                    continue
                d = json.loads(ln)
                pr = d.get("pair", ["", ""])
                cached_pairs.add((str(d["video_id"]), str(pr[0]), str(pr[1])))

    mil_model = None
    mil_beta = 0.0
    if mil_checkpoint is not None:
        mil_model, mil_cfg = load_mil_checkpoint(mil_checkpoint, device="cpu")
        mil_beta = float(mil_cfg.get("debias_beta", 0.0))

    verifier = (
        Qwen3SoftVerifier(
            model_id=model_id,
            device=device,
            quantization=quantization,
            logit_runner=logit_runner,
            json_runner=json_runner,
        )
        if (json_runner is None or mode == "pairwise")
        else None
    )
    runner = json_runner if json_runner is not None else verifier._run_json_real  # type: ignore[union-attr]
    loader = frame_loader or _default_frame_loader

    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    ext_labels = load_external_labels(external_labels_path) if external_labels_path is not None else {}

    total = 0
    newly = 0
    cached_reused = 0
    errors = 0
    skipped_unreadable = 0
    unknown_records: list[dict[str, Any]] = []

    def _load_video_frames(row: dict[str, str], vid: str) -> list[Any]:
        from PIL import Image

        if peak_zoom and frame_loader is None and has_cached(embed_model, vid, embed_fps, cache_dir):
            embs = load_embeddings(embed_model, vid, embed_fps, cache_dir)
            dur_s = float(len(embs) / embed_fps)
            if dur_s > zoom_window_s:
                if mil_model is not None:
                    probs = score_embeddings_mil(mil_model, embs, device="cpu", debias_beta=mil_beta)
                    z_start, z_end = find_mil_peak_window_s(probs, sample_fps=embed_fps, window_s=zoom_window_s)
                else:
                    z_start, z_end = find_peak_motion_window_s(embs, sample_fps=embed_fps, window_s=zoom_window_s)
                f_list = _peak_zoom_frame_loader(row["path"], n_frames, z_start, z_end)
            else:
                f_list = loader(row["path"], n_frames)
        else:
            f_list = loader(row["path"], n_frames)
        if low_light_clahe and f_list and isinstance(f_list[0], Image.Image):
            f_list = [enhance_low_light_clahe(im) for im in f_list]
        return f_list

    for r in rows:
        vid = str(r["video_id"]).strip()
        raw_folder = r.get("split") or r.get("path", "")
        if vid in ext_labels:
            mapped_lbl = ext_labels[vid]
        else:
            mapped_lbl, _ = map_datastec_folder_to_event(raw_folder)
        is_unk = mapped_lbl == "Unknown"
        if only_labelled and is_unk:
            continue
        if only_unknown and not is_unk:
            continue
        total += 1

        if mode == "pairwise":
            assert verifier is not None
            needed_pairs = [
                pair for pair in PAIRWISE_DISAMBIG_PROMPTS if (vid, pair[0], pair[1]) not in cached_pairs
            ]
            cached_reused += len(PAIRWISE_DISAMBIG_PROMPTS) - len(needed_pairs)
            if not needed_pairs:
                continue
            try:
                frames = _load_video_frames(r, vid)
            except (FileNotFoundError, RuntimeError):
                if not skip_unreadable:
                    raise
                skipped_unreadable += 1
                continue
            for ca, cb in needed_pairs:
                chosen, p_first = disambiguate_pair_vlm(verifier, frames, ca, cb)
                rec = {"video_id": vid, "pair": [ca, cb], "chosen": chosen, "p_first": round(p_first, 5)}
                with open(out_path, "a", encoding="utf-8") as f_out:
                    f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cached_pairs.add((vid, ca, cb))
                newly += 1
            continue

        if vid in cached:
            rec = cached[vid]
            cached_reused += 1
        else:
            try:
                frames = _load_video_frames(r, vid)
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
        "cached_reused": cached_reused,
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
    p.add_argument(
        "--external-labels",
        default=None,
        help="Optional CSV (video_id,event_type) overriding Unknown folder labels before --only-labelled/--only-unknown filtering",
    )
    p.add_argument("--skip-unreadable", action="store_true", help="Skip corrupt/unreadable videos instead of aborting")
    p.add_argument("--peak-zoom", action="store_true", help="Zoom sampling onto peak-motion or MIL-peak window using cached embeddings")
    p.add_argument("--mil-checkpoint", default=None, help="Optional TemporalMIL checkpoint for MIL-guided peak zoom")
    p.add_argument("--low-light-clahe", action="store_true", help="Enhance dark CCTV frames via LAB CLAHE before VLM scoring")
    p.add_argument("--mode", default="classify", choices=["classify", "pairwise"], help="7-class JSON classification or GraphRAG pairwise disambiguation")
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
        external_labels_path=args.external_labels,
        skip_unreadable=args.skip_unreadable,
        peak_zoom=args.peak_zoom,
        zoom_window_s=args.zoom_window_s,
        cache_dir=args.cache_dir,
        embed_model=args.embed_model,
        embed_fps=args.embed_fps,
        mil_checkpoint=args.mil_checkpoint,
        low_light_clahe=args.low_light_clahe,
        mode=args.mode,
        n_frames=args.n_frames,
        model_id=args.model,
        device=args.device,
        quantization=args.quantization,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
