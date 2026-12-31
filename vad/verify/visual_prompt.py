# -*- coding: utf-8 -*-
"""Lightweight CPU visual prompting helpers for Tier-2 Qwen3-VL verification (Tasks 5 & 8).

Implements:
  - Conditional low-light CLAHE enhancement (dark CCTV frames only; bright frames untouched).
  - Motion-ROI saliency bounding box via frame-difference energy (falls back cleanly to center crop).
  - Dual-View Composite (full context frame with red ROI box + 2x zoomed active-motion crop).
  - Same-camera baseline normal timestamp selection (lowest Tier-1 score outside candidate clip).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw


def _to_rgb(frame: Image.Image) -> Image.Image:
    return frame if frame.mode == "RGB" else frame.convert("RGB")


def enhance_low_light_clahe(
    frame: Image.Image,
    luma_thresh: float = 45.0,
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> Image.Image:
    """Apply LAB L-channel CLAHE ONLY when frame mean luminance < luma_thresh."""
    import cv2

    rgb = _to_rgb(frame)
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.size == 0:
        return rgb
    gray_mean = float(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).mean())
    if gray_mean >= float(luma_thresh):
        return rgb

    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid_size)
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    out_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(out_rgb)


def find_motion_roi_box(
    frames: Sequence[Image.Image],
    pad_frac: float = 0.25,
    min_side_frac: float = 0.30,
) -> tuple[int, int, int, int]:
    """Locate active motion bounding box (x0, y0, x1, y1) from consecutive frame differences."""
    if not frames:
        raise ValueError("frames must be non-empty")
    first = _to_rgb(frames[0])
    w, h = first.size
    if w <= 1 or h <= 1:
        return (0, 0, max(1, w), max(1, h))

    def _center_fallback() -> tuple[int, int, int, int]:
        cw = max(1, int(round(w * max(0.5, min_side_frac))))
        ch = max(1, int(round(h * max(0.5, min_side_frac))))
        x0 = max(0, (w - cw) // 2)
        y0 = max(0, (h - ch) // 2)
        return (x0, y0, min(w, x0 + cw), min(h, y0 + ch))

    if len(frames) < 2:
        return _center_fallback()

    grays = [np.asarray(_to_rgb(f).resize((w, h)).convert("L"), dtype=np.float32) for f in frames]
    acc = np.zeros((h, w), dtype=np.float32)
    for i in range(1, len(grays)):
        acc += np.abs(grays[i] - grays[i - 1])
    acc /= float(len(grays) - 1)

    max_val = float(acc.max())
    if not math.isfinite(max_val) or max_val < 3.0:
        return _center_fallback()

    thresh = max(3.0, 0.35 * max_val)
    ys, xs = np.nonzero(acc >= thresh)
    if xs.size == 0 or ys.size == 0:
        return _center_fallback()

    x0 = int(np.percentile(xs, 5))
    x1 = int(np.percentile(xs, 95)) + 1
    y0 = int(np.percentile(ys, 5))
    y1 = int(np.percentile(ys, 95)) + 1

    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    pad_x = int(round(bw * float(pad_frac)))
    pad_y = int(round(bh * float(pad_frac)))
    x0 = max(0, x0 - pad_x)
    x1 = min(w, x1 + pad_x)
    y0 = max(0, y0 - pad_y)
    y1 = min(h, y1 + pad_y)

    # Enforce minimum crop size so zoomed view preserves surrounding interaction context
    min_w = max(1, int(round(w * float(min_side_frac))))
    min_h = max(1, int(round(h * float(min_side_frac))))
    if (x1 - x0) < min_w:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - min_w // 2)
        x1 = min(w, x0 + min_w)
        x0 = max(0, x1 - min_w)
    if (y1 - y0) < min_h:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_h // 2)
        y1 = min(h, y0 + min_h)
        y0 = max(0, y1 - min_h)

    return (int(x0), int(y0), int(max(x0 + 1, x1)), int(max(y0 + 1, y1)))


def make_dual_view_motion_frame(
    frame: Image.Image,
    roi_box: tuple[int, int, int, int],
    max_side: int = 640,
) -> Image.Image:
    """Create side-by-side composite: [full frame with red ROI box | zoomed ROI crop]."""
    rgb = _to_rgb(frame)
    w, h = rgb.size
    x0 = max(0, min(w - 1, int(roi_box[0])))
    y0 = max(0, min(h - 1, int(roi_box[1])))
    x1 = max(x0 + 1, min(w, int(roi_box[2])))
    y1 = max(y0 + 1, min(h, int(roi_box[3])))

    left = rgb.copy()
    draw = ImageDraw.Draw(left)
    line_w = max(2, min(w, h) // 120)
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 48, 48), width=line_w)

    crop = rgb.crop((x0, y0, x1, y1))
    # Resize zoomed crop to match full frame height while preserving crop aspect ratio
    crop_w = max(1, int(round(crop.width * (h / max(1, crop.height)))))
    crop_w = min(w, max(h // 2, crop_w))
    right = crop.resize((crop_w, h), Image.Resampling.LANCZOS)

    comp = Image.new("RGB", (w + crop_w, h))
    comp.paste(left, (0, 0))
    comp.paste(right, (w, 0))

    if max_side > 0 and max(comp.size) > max_side:
        comp.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return comp


def pick_baseline_normal_timestamp(
    snippet_scores: np.ndarray,
    sample_fps: float,
    clip_start_s: float,
    clip_end_s: float,
    margin_s: float = 2.0,
    video_duration_s: float | None = None,
    max_baseline_score: float | None = None,
) -> float | None:
    """Pick timestamp of lowest-scoring snippet outside [clip_start_s - margin, clip_end_s + margin].

    When ``max_baseline_score`` is provided, returns ``None`` if no finite outside snippet
    scores strictly below ``max_baseline_score`` (prevents attaching an anomaly frame as a
    "normal" reference on majority-anomaly videos).
    """
    if max_baseline_score is not None:
        if isinstance(max_baseline_score, bool) or not (
            math.isfinite(float(max_baseline_score)) and 0.0 < float(max_baseline_score) <= 1.0
        ):
            raise ValueError(f"max_baseline_score must be finite and in (0, 1], got {max_baseline_score!r}")
    scores = np.asarray(snippet_scores, dtype=np.float64).reshape(-1)
    if scores.size == 0 or sample_fps <= 0.0:
        return None
    times = (np.arange(scores.size, dtype=np.float64) + 0.5) / float(sample_fps)
    outside = (times < (float(clip_start_s) - float(margin_s))) | (times > (float(clip_end_s) + float(margin_s)))
    if not np.any(outside):
        outside = (times < float(clip_start_s)) | (times > float(clip_end_s))
    if not np.any(outside):
        return None
    cand_idxs = np.flatnonzero(outside)
    finite_mask = np.isfinite(scores[cand_idxs])
    cand_idxs = cand_idxs[finite_mask]
    if cand_idxs.size == 0:
        return None
    best_idx = int(cand_idxs[int(np.argmin(scores[cand_idxs]))])
    if max_baseline_score is not None and float(scores[best_idx]) >= float(max_baseline_score):
        return None
    ts = float(times[best_idx])
    if video_duration_s is not None and math.isfinite(video_duration_s) and video_duration_s > 0.0:
        ts = min(ts, max(0.0, float(video_duration_s) - 0.5 / float(sample_fps)))
    return round(ts, 3)


def preprocess_clip_frames(
    frames: Sequence[Image.Image],
    *,
    low_light_clahe: bool = False,
    motion_roi_zoom: bool = False,
    baseline_frame: Image.Image | None = None,
    max_side: int = 640,
) -> list[Image.Image]:
    """Apply optional CLAHE, Motion-ROI dual-view zoom, and same-camera baseline prepending."""
    out = [_to_rgb(f) for f in frames]
    if low_light_clahe:
        out = [enhance_low_light_clahe(f) for f in out]
    if motion_roi_zoom and out:
        roi = find_motion_roi_box(out)
        out = [make_dual_view_motion_frame(f, roi, max_side=max_side) for f in out]
    elif max_side > 0:
        resized: list[Image.Image] = []
        for f in out:
            fc = f.copy()
            if max(fc.size) > max_side:
                fc.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            resized.append(fc)
        out = resized

    if baseline_frame is not None:
        base = _to_rgb(baseline_frame)
        if low_light_clahe:
            base = enhance_low_light_clahe(base)
        if max_side > 0 and max(base.size) > max_side:
            base = base.copy()
            base.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = [base] + out
    return out


def adaptive_high_fps_timestamps(
    start_s: float,
    end_s: float,
    peak_s: float,
    duration_s: float,
    *,
    n_frames: int = 12,
    burst_half_s: float = 1.5,
    burst_frames: int = 6,
) -> tuple[float, ...]:
    """Sample high-FPS burst frames around peak_s plus context frames across [start_s, end_s].

    All returned timestamps are clamped into [0.0, max(0.0, duration_s)], sorted monotonically
    (non-decreasing), and guaranteed to have exact length ``n_frames``.
    """
    if isinstance(n_frames, bool) or n_frames <= 0:
        raise ValueError(f"n_frames must be a positive int, got {n_frames!r}")
    if isinstance(burst_frames, bool) or burst_frames < 0 or burst_frames > n_frames:
        raise ValueError(f"burst_frames must be in [0, n_frames={n_frames}], got {burst_frames!r}")

    f_start = float(start_s)
    f_end = float(end_s)
    f_peak = float(peak_s)
    f_dur = float(duration_s)
    f_half = float(burst_half_s)
    for name, val in (
        ("start_s", f_start),
        ("end_s", f_end),
        ("peak_s", f_peak),
        ("duration_s", f_dur),
        ("burst_half_s", f_half),
    ):
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val!r}")
    if f_end < f_start:
        raise ValueError(f"end_s ({f_end}) < start_s ({f_start})")
    if f_half < 0.0:
        raise ValueError(f"burst_half_s must be >= 0, got {f_half!r}")

    hi = max(0.0, f_dur)
    s = max(0.0, min(hi, f_start))
    e = max(s, min(hi, f_end))
    p = max(s, min(e, f_peak))

    b_start = max(s, p - f_half)
    b_end = min(e, p + f_half)

    if burst_frames == 0:
        burst_ts: list[float] = []
    elif burst_frames == 1:
        burst_ts = [p]
    else:
        burst_ts = [float(t) for t in np.linspace(b_start, b_end, burst_frames)]

    ctx_frames = n_frames - burst_frames
    if ctx_frames == 0:
        ctx_ts: list[float] = []
    elif ctx_frames == 1:
        ctx_ts = [0.5 * (s + e)]
    else:
        ctx_ts = [float(t) for t in np.linspace(s, e, ctx_frames)]

    clamped = [min(hi, max(0.0, round(t, 3))) for t in (burst_ts + ctx_ts)]
    clamped.sort()
    return tuple(clamped)
