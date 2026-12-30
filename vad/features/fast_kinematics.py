# -*- coding: utf-8 -*-
"""10-fps CPU OpenCV fast kinematics & fire-flicker auxiliary stream (v8 Task 1).

Extracts 8 finite float32 channels pooled from high-rate (default 10 fps) frames into
target-rate (default 2 fps) temporal bins of shape ``(T_target, 8)``:
  0: max_flow_mag        — max normalized frame-diff magnitude in bin
  1: p95_flow_mag        — max 95th-percentile frame-diff magnitude in bin
  2: max_flow_jerk       — max second-order motion jerk |m_t - 2*m_{t-1} + m_{t-2}|
  3: flash_luma_spike    — max positive frame-to-frame mean luminance jump
  4: fire_hsv_frac       — max HSV flame-mask pixel fraction (H in [0, 32], S >= 120, V >= 150)
  5: fire_flicker_energy — mean temporal V-channel std inside the bin's union flame mask
  6: smoke_low_sat_rise  — max positive expansion of low-saturation smoke mask
  7: edge_chaos_delta    — max frame-to-frame Sobel edge-density absolute delta
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

FAST_KINEMATICS_DIM: int = 8
FAST_KINEMATICS_CHANNELS: tuple[str, ...] = (
    "max_flow_mag",
    "p95_flow_mag",
    "max_flow_jerk",
    "flash_luma_spike",
    "fire_hsv_frac",
    "fire_flicker_energy",
    "smoke_low_sat_rise",
    "edge_chaos_delta",
)


def _validate_video_id(video_id: str) -> str:
    if not video_id or "/" in video_id or "\\" in video_id or ".." in video_id:
        raise ValueError(f"Unsafe video_id: {video_id!r}")
    return video_id


def _validate_fps(sample_fps: float, target_fps: float) -> int:
    if not (math.isfinite(sample_fps) and sample_fps > 0.0):
        raise ValueError(f"sample_fps must be finite and > 0, got {sample_fps}")
    if not (math.isfinite(target_fps) and target_fps > 0.0):
        raise ValueError(f"target_fps must be finite and > 0, got {target_fps}")
    if target_fps > sample_fps:
        raise ValueError(
            f"target_fps ({target_fps}) cannot exceed sample_fps ({sample_fps})"
        )
    return max(1, int(round(sample_fps / target_fps)))


def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = float(max_side) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _prepare_rgb_u8(frame: np.ndarray, max_side: int = 320) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty (H, W, 3) RGB frame, got shape={arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("Frame contains NaN or Inf values")
        arr_u8 = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    elif arr.dtype == np.uint8:
        arr_u8 = arr
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    return _resize_max_side(arr_u8, max_side=max_side)


def compute_fast_kinematics_from_frames(
    frames_rgb: Sequence[np.ndarray],
    *,
    sample_fps: float = 10.0,
    target_fps: float = 2.0,
) -> np.ndarray:
    """Compute (T_target, 8) finite float32 fast kinematics & fire-flicker descriptors."""
    bin_size = _validate_fps(sample_fps, target_fps)
    n_frames = len(frames_rgb)
    if n_frames == 0:
        raise ValueError("frames_rgb must be non-empty")

    n_bins = math.ceil(n_frames / bin_size)
    out = np.zeros((n_bins, FAST_KINEMATICS_DIM), dtype=np.float32)

    prev_gray: np.ndarray | None = None
    prev_luma: float = 0.0
    prev_smoke_frac: float = 0.0
    prev_edge_dens: float = 0.0
    motion_history: list[float] = []

    expected_hw: tuple[int, int] | None = None

    for b_idx in range(n_bins):
        start = b_idx * bin_size
        end = min(n_frames, start + bin_size)

        b_max_flow = 0.0
        b_p95_flow = 0.0
        b_max_jerk = 0.0
        b_max_flash = 0.0
        b_max_fire = 0.0
        b_max_smoke_rise = 0.0
        b_max_edge_delta = 0.0

        bin_v_list: list[np.ndarray] = []
        bin_mask_list: list[np.ndarray] = []

        for t in range(start, end):
            rgb = _prepare_rgb_u8(frames_rgb[t], max_side=320)
            if expected_hw is None:
                expected_hw = (rgb.shape[0], rgb.shape[1])
            elif (rgb.shape[0], rgb.shape[1]) != expected_hw:
                rgb = cv2.resize(
                    rgb, (expected_hw[1], expected_hw[0]), interpolation=cv2.INTER_AREA
                )

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            luma = float(gray.mean()) / 255.0

            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            h_ch = hsv[:, :, 0]
            s_ch = hsv[:, :, 1]
            v_ch = hsv[:, :, 2]

            flame_mask = (h_ch <= 32) & (s_ch >= 120) & (v_ch >= 150)
            fire_frac = float(flame_mask.mean())

            smoke_mask = (s_ch <= 60) & (v_ch >= 80) & (v_ch <= 220)
            smoke_frac = float(smoke_mask.mean())

            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            edge_dens = float(np.hypot(gx, gy).mean()) / 255.0

            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray).astype(np.float32) / 255.0
                flow_max = float(diff.max())
                flow_p95 = float(np.percentile(diff, 95))
                m_t = float(diff.mean())
                flash = max(0.0, luma - prev_luma)
                smoke_rise = max(0.0, smoke_frac - prev_smoke_frac)
                edge_delta = abs(edge_dens - prev_edge_dens)
            else:
                flow_max = 0.0
                flow_p95 = 0.0
                m_t = 0.0
                flash = 0.0
                smoke_rise = 0.0
                edge_delta = 0.0

            motion_history.append(m_t)
            # Only compute second-order jerk once m_t, m_{t-1}, m_{t-2} are all genuine diffs (t >= 3)
            if t >= 3:
                jerk = abs(
                    motion_history[t]
                    - 2.0 * motion_history[t - 1]
                    + motion_history[t - 2]
                )
            else:
                jerk = 0.0

            b_max_flow = max(b_max_flow, flow_max)
            b_p95_flow = max(b_p95_flow, flow_p95)
            b_max_jerk = max(b_max_jerk, jerk)
            b_max_flash = max(b_max_flash, flash)
            b_max_fire = max(b_max_fire, fire_frac)
            b_max_smoke_rise = max(b_max_smoke_rise, smoke_rise)
            b_max_edge_delta = max(b_max_edge_delta, edge_delta)

            bin_v_list.append(v_ch.astype(np.float32) / 255.0)
            bin_mask_list.append(flame_mask)

            prev_gray = gray
            prev_luma = luma
            prev_smoke_frac = smoke_frac
            prev_edge_dens = edge_dens

        if len(bin_v_list) >= 2:
            union_mask = np.logical_or.reduce(bin_mask_list)
            if union_mask.any():
                v_stack = np.stack(bin_v_list, axis=0)  # (K, H, W)
                flicker_energy = float(np.std(v_stack[:, union_mask], axis=0).mean())
            else:
                flicker_energy = 0.0
        else:
            flicker_energy = 0.0

        out[b_idx] = (
            b_max_flow,
            b_p95_flow,
            b_max_jerk,
            b_max_flash,
            b_max_fire,
            flicker_energy,
            b_max_smoke_rise,
            b_max_edge_delta,
        )

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_fast_kinematics_video(
    video_path: str | Path,
    *,
    sample_fps: float = 10.0,
    target_fps: float = 2.0,
    max_side: int = 320,
) -> np.ndarray:
    """Decode video sequentially at ``sample_fps`` (downscaled to ``max_side``) and compute (T_target, 8)."""
    _validate_fps(sample_fps, target_fps)
    if max_side <= 0:
        raise ValueError(f"max_side must be > 0, got {max_side}")

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    frames_rgb: list[np.ndarray] = []
    try:
        native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (math.isfinite(native_fps) and native_fps > 0.0):
            native_fps = 30.0
        stride = native_fps / float(sample_fps)

        frame_idx = 0
        sample_k = 0
        next_target = 0
        while cap.grab():
            if frame_idx >= next_target:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    small_bgr = _resize_max_side(bgr, max_side=max_side)
                    frames_rgb.append(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))
                sample_k += 1
                next_target = int(round(sample_k * stride))
                if next_target <= frame_idx:
                    next_target = frame_idx + 1
            frame_idx += 1
    finally:
        cap.release()

    if not frames_rgb:
        raise RuntimeError(f"Decoded 0 frames from {path}")
    return compute_fast_kinematics_from_frames(
        frames_rgb, sample_fps=sample_fps, target_fps=target_fps
    )


def save_fast_kinematics(
    vec: np.ndarray, video_id: str, out_dir: str | Path
) -> Path:
    """Atomically write (T, 8) fast kinematics array as float16 .npy to <out_dir>/<video_id>.npy."""
    vid = _validate_video_id(video_id)
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != FAST_KINEMATICS_DIM:
        raise ValueError(
            f"Expected (T>=1, {FAST_KINEMATICS_DIM}) array, got shape={arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Fast kinematics array contains NaN or Inf values")

    arr16 = arr.astype(np.float16)
    if not np.isfinite(arr16).all():
        raise ValueError("Fast kinematics array overflows float16")

    out_path = Path(out_dir) / f"{vid}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr16)
    os.replace(tmp, out_path)
    return out_path


def load_fast_kinematics(
    video_id: str, out_dir: str | Path
) -> np.ndarray | None:
    """Load cached (T, 8) fast kinematics array as float32; returns None if missing."""
    vid = _validate_video_id(video_id)
    path = Path(out_dir) / f"{vid}.npy"
    if not path.is_file():
        return None
    arr = np.load(path).astype(np.float32)
    if (
        arr.ndim != 2
        or arr.shape[0] < 1
        or arr.shape[1] != FAST_KINEMATICS_DIM
        or not np.isfinite(arr).all()
    ):
        raise ValueError(f"Corrupt fast kinematics cache {path}: shape={arr.shape}")
    return arr
