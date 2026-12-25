# -*- coding: utf-8 -*-
"""Generate leakage-guarded snippet-level soft VLM pseudo-labels on train_kb videos (Pillar 2a).

Strictly restricted to training manifests: aborts with RuntimeError if ANY video_id in
--train-manifest overlaps any manifest in --forbidden-manifests (default: ucf_test + xd_test).

Usage:
    python scripts/generate_train_pseudo_labels.py \
        --train-manifest manifests/ucf_train_kb.csv \
        --forbidden-manifests manifests/ucf_test.csv,manifests/xd_test.csv \
        --classes Shoplifting,Arson,Burglary,RoadAccidents \
        --prompt-domain cctv_subtle_v2 --window-s 10.0 --stride-s 6.0 \
        --out-dir cache/pseudo_labels --device cuda:0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.datasets.xd_violence import is_xd_normal, parse_xd_filename_labels  # noqa: E402
from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.verify.qwen3_soft import (  # noqa: E402
    DEFAULT_QWEN3_MODEL_ID,
    PROMPT_DOMAINS,
    Qwen3SoftVerifier,
    SoftClipVerdict,
    project_vlm_scores_with_decay,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOP_YAML = ROOT / "configs" / "graphrag_sop.yaml"
ClipFrameLoader = Callable[[str, tuple[float, ...]], list[Any]]


def _validate_video_id(video_id: str) -> str:
    if not video_id or "/" in video_id or "\\" in video_id or ".." in video_id:
        raise ValueError(f"Unsafe video_id: {video_id!r}")
    return video_id


def _read_manifest_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def assert_no_manifest_overlap(
    train_rows: Sequence[dict[str, str]],
    forbidden_manifests: Sequence[Path],
) -> None:
    """Hard zero-leakage gate: raise RuntimeError if any train video_id appears in any forbidden manifest."""
    if not forbidden_manifests:
        raise ValueError("forbidden_manifests must be non-empty for zero-leakage validation")
    train_ids = {r["video_id"].strip() for r in train_rows if r.get("video_id")}
    for fpath in forbidden_manifests:
        f_rows = _read_manifest_rows(Path(fpath))
        forbidden_ids = {r["video_id"].strip() for r in f_rows if r.get("video_id")}
        overlap = sorted(train_ids & forbidden_ids)
        if overlap:
            raise RuntimeError(
                f"Test leakage detected! {len(overlap)} video_id(s) overlap forbidden manifest {fpath}: "
                f"{overlap[:10]}"
            )


def load_pseudo_verdict_cache(
    path: Path,
    expected_mode: str,
    expected_prompt_domain: str,
) -> dict[str, SoftClipVerdict]:
    """Load resumable pseudo-label verdict log and guard against blind vs class_conditioned cache mixing."""
    if not path.is_file():
        return {}
    out: dict[str, SoftClipVerdict] = {}
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rec_mode = d.get("mode")
            if expected_mode == "class_conditioned":
                if rec_mode != "class_conditioned":
                    raise RuntimeError(
                        f"Verdict log mode mismatch at {path}:{line_no}: expected mode='class_conditioned', "
                        f"found mode={rec_mode!r}. Use a separate --verdict-log (e.g. train_verdicts_cc.jsonl)."
                    )
            else:
                if rec_mode is not None and rec_mode != "blind":
                    raise RuntimeError(
                        f"Verdict log mode mismatch at {path}:{line_no}: expected mode='blind', "
                        f"found mode={rec_mode!r}."
                    )
                rec_dom = d.get("prompt_domain")
                if rec_dom is not None and rec_dom != expected_prompt_domain:
                    raise RuntimeError(
                        f"Verdict log prompt_domain mismatch at {path}:{line_no}: expected {expected_prompt_domain!r}, "
                        f"found {rec_dom!r}."
                    )
            key = f"{d['video_id']}:{float(d['start_s']):.3f}:{float(d['end_s']):.3f}"
            out[key] = SoftClipVerdict(
                video_id=d["video_id"],
                start_s=float(d["start_s"]),
                end_s=float(d["end_s"]),
                p_vlm=float(d["p_vlm"]),
            )
    return out


def append_pseudo_verdict_cache(
    path: Path,
    verdict: SoftClipVerdict,
    *,
    mode: str,
    prompt_domain: str,
) -> None:
    """Append one pseudo-label clip verdict tagged with mode and prompt_domain."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "video_id": verdict.video_id,
                    "start_s": verdict.start_s,
                    "end_s": verdict.end_s,
                    "p_vlm": verdict.p_vlm,
                    "mode": mode,
                    "prompt_domain": prompt_domain,
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def _is_normal_row(row: dict[str, str]) -> bool:
    vid = row.get("video_id", "")
    path = row.get("path", "")
    dataset = (row.get("dataset") or "ucf_crime").strip()
    if dataset == "xd_violence":
        return is_xd_normal(vid)
    return "Normal" in vid or "Normal" in Path(path).parts


def infer_video_classes(row: dict[str, str]) -> list[str]:
    """Infer all canonical class names for a UCF-Crime or XD-Violence manifest row."""
    if _is_normal_row(row):
        return ["Normal"]
    dataset = (row.get("dataset") or "ucf_crime").strip()
    vid = row.get("video_id", "")
    if dataset == "xd_violence":
        raw_labels = (row.get("labels") or "").strip()
        if raw_labels:
            names = [x.strip() for x in raw_labels.split("|") if x.strip() and x.strip() != "Normal"]
            if names:
                return names
        parsed = [c for c in parse_xd_filename_labels(vid) if c != "Normal"]
        return parsed if parsed else ["Normal"]
    m = re.match(r"^([A-Za-z]+)", vid)
    return [m.group(1)] if m else ["Unknown"]


def infer_video_class(row: dict[str, str]) -> str:
    """Infer primary canonical class name for a manifest row."""
    return infer_video_classes(row)[0]


def filter_rows_by_classes(
    rows: Sequence[dict[str, str]],
    classes_spec: str,
) -> list[dict[str, str]]:
    """Select abnormal training videos matching classes_spec ('ALL' or comma-separated names)."""
    spec = (classes_spec or "").strip()
    if not spec:
        raise ValueError("classes_spec must be non-empty ('ALL' or comma-separated class names)")
    want_all = spec.upper() == "ALL"
    wanted = {c.strip() for c in spec.split(",") if c.strip()}
    selected: list[dict[str, str]] = []
    for r in rows:
        cls_names = infer_video_classes(r)
        if cls_names == ["Normal"]:
            continue
        if want_all or any(c in wanted for c in cls_names):
            selected.append(r)
    return selected


def build_class_conditioned_prompt(
    class_names: Sequence[str],
    sop_yaml_path: str | Path = DEFAULT_SOP_YAML,
) -> tuple[str, str]:
    """Build class-conditioned temporal localization (system, user) prompt strictly for train_kb teacher."""
    cleaned = [str(c).strip() for c in class_names if str(c).strip()]
    if not cleaned or any(c == "Normal" for c in cleaned):
        raise ValueError(f"class_conditioned prompt requires abnormal train_kb class names (not Normal), got {class_names!r}")

    events: dict[str, dict] = {}
    sop_path = Path(sop_yaml_path)
    if sop_path.is_file():
        with open(sop_path, encoding="utf-8-sig") as f:
            sop = yaml.safe_load(f) or {}
        events = sop.get("events") or {}

    cue_blocks: list[str] = []
    diff_blocks: list[str] = []
    for cls_name in cleaned:
        ev = events.get(cls_name)
        if isinstance(ev, dict):
            cues = [str(c).replace("_", " ").strip() for c in (ev.get("visual_cues") or []) if str(c).strip()]
            if cues:
                cue_blocks.append(f"{cls_name}: {', '.join(cues)}")
            for chk in (ev.get("confused_with") or []):
                if isinstance(chk, dict):
                    norm_act = str(chk.get("normal_activity") or "").replace("_", " ").strip()
                    diff = str(chk.get("differentiator") or "").strip()
                    if norm_act or diff:
                        diff_blocks.append(f"Ignore normal {norm_act}: {diff}".strip())

    cls_str = " / ".join(cleaned)
    sys_prompt = (
        "You are a precision temporal localization annotator for surveillance training videos. "
        "Your ONLY job is to determine whether the known target incident is actively occurring "
        "in THIS specific short clip (rather than normal pre-event or post-event footage). "
        "Answer with a single word: Yes or No."
    )
    parts = [
        f"This training video is known to contain a {cls_str} incident.",
        "Task: Does the target incident actively happen in THESE specific frames?",
    ]
    if cue_blocks:
        parts.append("Target visual cues: " + " | ".join(cue_blocks))
    if diff_blocks:
        parts.append("Normal-activity contrast: " + " | ".join(diff_blocks))
    parts.append("Reply with a single word: Yes if the incident occurs in this clip, or No if this clip is normal.")
    return sys_prompt, "\n".join(parts)


def calibrate_within_video_pseudo_scores(
    raw_scores: np.ndarray,
    baseline_q: float = 0.25,
    gain: float = 1.5,
    min_peak_prob: float = 0.20,
) -> np.ndarray:
    """Sharpen subtle within-video VLM peaks by subtracting each video's baseline_q logit quantile."""
    arr = np.asarray(raw_scores, dtype=np.float64)
    if arr.size == 0:
        return arr.astype(np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("raw_scores contains NaN or Inf")
    clipped = np.clip(arr, 1e-4, 1.0 - 1e-4)
    if arr.size < 3 or float(clipped.max()) < float(min_peak_prob):
        return clipped.astype(np.float32)

    logits = np.log(clipped / (1.0 - clipped))
    base_logit = float(np.quantile(logits, float(baseline_q)))
    spread = float(logits.max() - base_logit)
    if spread < 0.25:
        return clipped.astype(np.float32)

    # Shift relative to video baseline while centering contrast around 0 -> sharpens true peak > 0.7 and baseline < 0.35
    mid = base_logit + 0.45 * spread
    cal_logits = np.clip((logits - mid) * float(gain), -30.0, 30.0)
    cal_probs = 1.0 / (1.0 + np.exp(-cal_logits))
    return np.clip(cal_probs, 0.0, 1.0).astype(np.float32)


def plan_sliding_windows(
    duration_s: float,
    window_s: float = 10.0,
    stride_s: float = 6.0,
    n_frames: int = 10,
) -> list[tuple[float, float, tuple[float, ...]]]:
    """Plan overlapping sliding windows covering [0, duration_s]."""
    if duration_s <= 0 or window_s <= 0 or stride_s <= 0 or n_frames < 1:
        raise ValueError("duration_s, window_s, stride_s must be > 0 and n_frames >= 1")
    windows: list[tuple[float, float, tuple[float, ...]]] = []
    if duration_s <= window_s:
        ts = tuple(round(float(t), 3) for t in np.linspace(0.0, duration_s, n_frames))
        return [(0.0, round(duration_s, 3), ts)]
    cur = 0.0
    seen: set[tuple[float, float]] = set()
    while cur < duration_s:
        end_s = min(duration_s, cur + window_s)
        start_s = max(0.0, end_s - window_s)
        key = (round(start_s, 3), round(end_s, 3))
        if key not in seen:
            seen.add(key)
            ts = tuple(round(float(t), 3) for t in np.linspace(start_s, end_s, n_frames))
            windows.append((key[0], key[1], ts))
        if end_s >= duration_s:
            break
        cur += stride_s
    return windows


def _make_opencv_loader(max_side: int = 512) -> ClipFrameLoader:
    def _load(video_path: str, timestamps_s: tuple[float, ...]) -> list[Any]:
        import cv2
        from PIL import Image

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames: list[Any] = []
        for ts in timestamps_s:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(ts * fps))))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if max_side > 0 and max(img.size) > max_side:
                    img.thumbnail((max_side, max_side))
                frames.append(img)
        cap.release()
        if not frames:
            raise RuntimeError(f"Decoded 0 frames from {video_path}")
        return frames

    return _load


def _write_npy_atomic(out_path: Path, arr: np.ndarray) -> None:
    arr16 = np.asarray(arr, dtype=np.float16)
    if not np.isfinite(arr16).all():
        raise ValueError(f"Non-finite values in pseudo-label array for {out_path.name}")
    if float(arr16.min()) < 0.0 or float(arr16.max()) > 1.0:
        raise ValueError(f"Pseudo-label values out of [0, 1] for {out_path.name}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        np.save(f, arr16)
    os.replace(tmp_path, out_path)


def _resolve_video_path(raw_path: str, video_id: str, video_root: Path | None = None) -> str:
    """Resolve manifest video path, falling back to Anomaly-Videos-Part-* subdirectories if needed."""
    p = Path(raw_path)
    if p.is_file():
        return str(p)
    cand_root = video_root if video_root is not None else (p.parents[1] if len(p.parents) >= 2 else p.parent)
    # Never recursively scan filesystem root or /tmp when a synthetic/missing path is passed
    if cand_root is None or cand_root == Path(cand_root.anchor) or str(cand_root) in ("/", "/tmp"):
        return raw_path
    fname = p.name or f"{video_id}.mp4"
    if cand_root.is_dir():
        matches = list(cand_root.glob(f"Anomaly-Videos-Part-*/**/{fname}"))
        if matches:
            return str(matches[0])
        matches = list(cand_root.rglob(fname))
        if matches:
            return str(matches[0])
    return raw_path


def generate_pseudo_labels(
    train_manifest: Path,
    forbidden_manifests: Sequence[Path],
    classes_spec: str,
    model_id: str,
    sample_fps: float,
    cache_dir: Path,
    out_dir: Path,
    verdict_log: Path,
    verifier: Qwen3SoftVerifier,
    clip_loader: ClipFrameLoader | None = None,
    window_s: float = 10.0,
    stride_s: float = 6.0,
    n_frames: int = 10,
    max_side: int = 512,
    prior: float = 0.5,
    decay_tau_s: float = 3.0,
    max_videos: int = 0,
    class_conditioned: bool = False,
    sop_yaml_path: Path = DEFAULT_SOP_YAML,
    relative_norm: bool = False,
) -> dict[str, Any]:
    """Run leakage-guarded resumable VLM pseudo-labeling on train_kb weak-class videos."""
    t0 = time.time()
    all_rows = _read_manifest_rows(train_manifest)
    assert_no_manifest_overlap(all_rows, forbidden_manifests)
    target_rows = filter_rows_by_classes(all_rows, classes_spec)
    if max_videos > 0:
        target_rows = target_rows[:max_videos]

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_mode = "class_conditioned" if class_conditioned else "blind"
    cached = load_pseudo_verdict_cache(
        verdict_log,
        expected_mode=cache_mode,
        expected_prompt_domain=verifier.prompt_domain,
    )
    loader = clip_loader or _make_opencv_loader(max_side=max_side)

    videos_processed = 0
    videos_skipped_no_cache = 0
    clips_total = 0
    clips_newly_scored = 0

    for idx, row in enumerate(target_rows, start=1):
        vid = _validate_video_id(row["video_id"].strip())
        if not has_cached(model_id, vid, sample_fps, cache_dir):
            videos_skipped_no_cache += 1
            continue
        embs = load_embeddings(model_id, vid, sample_fps, cache_dir)
        t_len = int(len(embs))
        if t_len == 0:
            videos_skipped_no_cache += 1
            continue

        n_frames_vid = int(row.get("n_frames") or 0)
        fps_vid = float(row.get("fps") or 30.0)
        duration_s = (n_frames_vid / fps_vid) if (n_frames_vid > 0 and fps_vid > 0) else (t_len / sample_fps)
        windows = plan_sliding_windows(duration_s, window_s=window_s, stride_s=stride_s, n_frames=n_frames)

        video_verdicts: list[SoftClipVerdict] = []
        cls_names = infer_video_classes(row)
        cc_prompts = (
            build_class_conditioned_prompt(cls_names, sop_yaml_path=sop_yaml_path)
            if class_conditioned
            else None
        )
        for start_s, end_s, ts_tuple in windows:
            clips_total += 1
            key = f"{vid}:{start_s:.3f}:{end_s:.3f}"
            if key in cached:
                video_verdicts.append(cached[key])
                continue
            frames = loader(_resolve_video_path(row["path"], vid), ts_tuple)
            if cc_prompts is not None:
                p_vlm = verifier.score_clip_with_prompt(frames, cc_prompts[0], cc_prompts[1])
            else:
                p_vlm = verifier.score_clip(frames, context_packet=None)
            v = SoftClipVerdict(video_id=vid, start_s=start_s, end_s=end_s, p_vlm=float(p_vlm))
            cached[key] = v
            append_pseudo_verdict_cache(
                verdict_log, v, mode=cache_mode, prompt_domain=verifier.prompt_domain
            )
            video_verdicts.append(v)
            clips_newly_scored += 1

        if relative_norm and len(video_verdicts) >= 3:
            raw_ps = np.array([v.p_vlm for v in video_verdicts], dtype=np.float32)
            cal_ps = calibrate_within_video_pseudo_scores(raw_ps)
            video_verdicts = [
                SoftClipVerdict(video_id=v.video_id, start_s=v.start_s, end_s=v.end_s, p_vlm=float(cp))
                for v, cp in zip(video_verdicts, cal_ps)
            ]

        projected = project_vlm_scores_with_decay(
            n_samples=t_len,
            sample_fps=sample_fps,
            verdicts=video_verdicts,
            prior=prior,
            decay_tau_s=decay_tau_s,
        )
        projected = np.clip(projected, 0.0, 1.0)
        _write_npy_atomic(out_dir / f"{vid}.npy", projected)
        videos_processed += 1

        if idx % 10 == 0 or idx == len(target_rows):
            print(
                f"[{idx}/{len(target_rows)}] {vid}: clips={len(windows)} "
                f"new={clips_newly_scored} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    return {
        "videos_targeted": len(target_rows),
        "videos_processed": videos_processed,
        "videos_skipped_no_cache": videos_skipped_no_cache,
        "clips_total": clips_total,
        "clips_newly_scored": clips_newly_scored,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-manifest", default="manifests/ucf_train_kb.csv")
    p.add_argument(
        "--forbidden-manifests",
        default="manifests/ucf_test.csv,manifests/xd_test.csv",
        help="Comma-separated forbidden test manifests for hard leakage check",
    )
    p.add_argument("--classes", default="Shoplifting,Arson,Burglary,RoadAccidents")
    p.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--out-dir", default="cache/pseudo_labels")
    p.add_argument("--verdict-log", default=None, help="Defaults to <out-dir>/train_verdicts.jsonl")
    p.add_argument("--vlm-model", default=DEFAULT_QWEN3_MODEL_ID)
    p.add_argument("--prompt-domain", choices=PROMPT_DOMAINS, default="cctv_subtle_v2")
    p.add_argument("--window-s", type=float, default=10.0)
    p.add_argument("--stride-s", type=float, default=6.0)
    p.add_argument("--n-frames", type=int, default=10)
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--prior", type=float, default=0.5)
    p.add_argument("--decay-tau-s", type=float, default=3.0)
    p.add_argument("--max-videos", type=int, default=0)
    p.add_argument("--class-conditioned", action="store_true", help="Condition train_kb VLM teacher on known training class SOP cues")
    p.add_argument("--sop-yaml", default=str(DEFAULT_SOP_YAML))
    p.add_argument("--relative-norm", action="store_true", help="Apply within-video baseline logit contrast calibration")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    default_log = "train_verdicts_cc.jsonl" if args.class_conditioned else "train_verdicts.jsonl"
    verdict_log = Path(args.verdict_log) if args.verdict_log else (out_dir / default_log)
    forbidden = [Path(s.strip()) for s in args.forbidden_manifests.split(",") if s.strip()]
    verifier = Qwen3SoftVerifier(
        model_id=args.vlm_model,
        device=args.device,
        prompt_domain=args.prompt_domain,
    )
    summary = generate_pseudo_labels(
        train_manifest=Path(args.train_manifest),
        forbidden_manifests=forbidden,
        classes_spec=args.classes,
        model_id=args.model,
        sample_fps=args.fps,
        cache_dir=Path(args.cache_dir),
        out_dir=out_dir,
        verdict_log=verdict_log,
        verifier=verifier,
        window_s=args.window_s,
        stride_s=args.stride_s,
        n_frames=args.n_frames,
        max_side=args.max_side,
        prior=args.prior,
        decay_tau_s=args.decay_tau_s,
        max_videos=args.max_videos,
        class_conditioned=bool(args.class_conditioned),
        sop_yaml_path=Path(args.sop_yaml),
        relative_norm=bool(args.relative_norm),
    )
    print(f"Pseudo-label generation complete: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
