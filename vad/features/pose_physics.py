# -*- coding: utf-8 -*-
"""Lightweight 6-D person/skeleton temporal physics features for Data_stec (Task 7).

Separates posture- and dynamics-critical commercial CCTV classes cleanly without high-dimensional
overfitting:
  0: max_torso_tilt_rad     — max torso angle from vertical [0, pi/2] (high for Fallen_Person)
  1: max_downward_hip_vel   — max downward hip displacement/sec (high for Fallen_Person)
  2: aspect_drop_ratio      — max relative drop in bbox height/width ratio (high for Fallen_Person)
  3: post_drop_still_frac   — fraction of post-peak frames with low centroid velocity (Fallen_Person)
  4: head_slump_still_frac  — fraction of frames motionless with low head-above-shoulder ratio (Sleeping_On_Duty)
  5: multiperson_prox_vel   — sustained multi-person close-proximity motion (Fighting)

Pure NumPy for offline unit testing; optional lazy `extract_pose_physics_yolo(...)` runs
`yolo11n-pose.pt` when `ultralytics` is installed on GB10.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

POSE_PHYSICS_DIM = 6


def _validate_video_id(video_id: str) -> str:
    if not video_id or "/" in video_id or "\\" in video_id or ".." in video_id:
        raise ValueError(f"Unsafe video_id: {video_id!r}")
    return video_id


def compute_pose_physics_from_tracks(
    per_frame_persons: Sequence[Sequence[Mapping[str, Any]]],
    fps: float = 2.0,
) -> np.ndarray:
    """Compute 6-D finite float32 physics descriptor from per-frame person dicts.

    Each person dict contains normalized [0, 1] coordinates:
      - 'bbox': [x0, y0, x1, y1]
      - 'hip': [x, y]
      - 'shoulder': [x, y]
      - 'head': [x, y]
    """
    if not (math.isfinite(fps) and fps > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps}")
    n_frames = len(per_frame_persons)
    if n_frames == 0:
        return np.zeros(POSE_PHYSICS_DIM, dtype=np.float32)

    torso_tilts: list[float] = []
    hip_ys: list[float] = []
    aspects: list[float] = []
    centers: list[tuple[float, float]] = []
    head_ratios: list[float] = []
    multi_prox_flags: list[float] = []
    frame_idxs: list[int] = []

    for t_idx, persons in enumerate(per_frame_persons):
        if not persons:
            continue
        frame_idxs.append(t_idx)
        # Primary person = largest bbox area
        def _area(p: Mapping[str, Any]) -> float:
            b = p["bbox"]
            return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))

        primary = max(persons, key=_area)
        b = primary["bbox"]
        bw = max(1e-4, float(b[2]) - float(b[0]))
        bh = max(1e-4, float(b[3]) - float(b[1]))
        aspects.append(bh / bw)
        centers.append(((float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5))

        hip = primary["hip"]
        sh = primary["shoulder"]
        head = primary["head"]
        hip_ys.append(float(hip[1]))

        dx = float(sh[0]) - float(hip[0])
        dy = float(hip[1]) - float(sh[1])  # positive when shoulder is above hip (image y grows down)
        # Angle from vertical: 0 = upright, pi/2 = horizontal
        tilt = math.atan2(abs(dx), max(1e-4, abs(dy)))
        torso_tilts.append(tilt)

        # Head height above shoulder normalized by bbox height (small when slumped/head down)
        head_above = max(0.0, float(sh[1]) - float(head[1])) / bh
        head_ratios.append(head_above)

        # Multi-person close proximity indicator
        if len(persons) >= 2:
            c_list = [((float(p["bbox"][0]) + float(p["bbox"][2])) * 0.5, (float(p["bbox"][1]) + float(p["bbox"][3])) * 0.5) for p in persons]
            min_d = min(
                math.hypot(c_list[i][0] - c_list[j][0], c_list[i][1] - c_list[j][1])
                for i in range(len(c_list))
                for j in range(i + 1, len(c_list))
            )
            multi_prox_flags.append(1.0 if min_d < 0.25 else 0.0)
        else:
            multi_prox_flags.append(0.0)

    if not hip_ys:
        return np.zeros(POSE_PHYSICS_DIM, dtype=np.float32)

    max_tilt = float(max(torso_tilts))
    if len(hip_ys) >= 2:
        # Downward velocity (positive when hip_y increases), using true elapsed frame gap dt_s
        dts = [max(1, frame_idxs[i] - frame_idxs[i - 1]) / float(fps) for i in range(1, len(hip_ys))]
        down_vels = [(hip_ys[i] - hip_ys[i - 1]) / dts[i - 1] for i in range(1, len(hip_ys))]
        max_down_vel = float(max(0.0, max(down_vels)))
        peak_drop_idx = int(np.argmax(down_vels)) + 1
        c_vels = [
            math.hypot(centers[i][0] - centers[i - 1][0], centers[i][1] - centers[i - 1][1]) / dts[i - 1]
            for i in range(1, len(centers))
        ]
    else:
        max_down_vel = 0.0
        peak_drop_idx = 0
        c_vels = [0.0]

    # Aspect drop: compare early high aspect ratio vs minimum later aspect ratio
    asp_arr = np.asarray(aspects, dtype=np.float64)
    running_max = np.maximum.accumulate(asp_arr)
    rel_drops = np.clip((running_max - asp_arr) / np.maximum(running_max, 1e-4), 0.0, 1.0)
    aspect_drop = float(rel_drops.max()) if rel_drops.size else 0.0

    # Post-drop stillness (only meaningful when a drop happened)
    post_vels = c_vels[peak_drop_idx:] if peak_drop_idx < len(c_vels) else c_vels
    post_still = float(np.mean([v < 0.08 for v in post_vels])) if (post_vels and max_down_vel > 0.1) else 0.0

    # Sustained head-slump stillness (motionless + head close to shoulder + non-horizontal torso)
    vel_padded = [0.0] + c_vels
    slump_hits = [
        1.0
        if (vel_padded[i] < 0.05 and head_ratios[i] < 0.15 and torso_tilts[i] < 0.85)
        else 0.0
        for i in range(len(head_ratios))
    ]
    head_slump_still = float(np.mean(slump_hits)) if slump_hits else 0.0

    # Multi-person proximity weighted by motion energy
    prox_motion = float(np.mean([multi_prox_flags[i] * min(1.0, vel_padded[i]) for i in range(len(multi_prox_flags))]))

    vec = np.array(
        [max_tilt, max_down_vel, aspect_drop, post_still, head_slump_still, prox_motion],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def save_pose_physics(vec: np.ndarray, video_id: str, out_dir: str | Path) -> Path:
    """Atomically write 6-D pose physics vector to <out_dir>/<video_id>.npy."""
    vid = _validate_video_id(video_id)
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.shape != (POSE_PHYSICS_DIM,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite ({POSE_PHYSICS_DIM},) float32 vector, got shape={arr.shape}")
    out_path = Path(out_dir) / f"{vid}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, out_path)
    return out_path


def load_pose_physics(video_id: str, cache_dir: str | Path) -> np.ndarray | None:
    """Load cached 6-D pose physics vector if present; returns None if missing."""
    vid = _validate_video_id(video_id)
    p = Path(cache_dir) / f"{vid}.npy"
    if not p.is_file():
        return None
    arr = np.load(p).astype(np.float32).reshape(-1)
    if arr.shape != (POSE_PHYSICS_DIM,) or not np.isfinite(arr).all():
        raise ValueError(f"Corrupt pose physics cache {p}: shape={arr.shape}")
    return arr


def extract_pose_physics_yolo(
    video_path: str | Path,
    sample_fps: float = 2.0,
    model_name: str = "yolo11n-pose.pt",
    device: str = "cuda:0",
    max_frames: int = 120,
) -> np.ndarray:
    """Extract 6-D pose physics from a video using ultralytics YOLO-Pose (lazy import)."""
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as e:
        raise RuntimeError("ultralytics is required for extract_pose_physics_yolo") from e
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    v_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = max(1.0, float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640.0))
    h = max(1.0, float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480.0))
    if total <= 0:
        cap.release()
        return np.zeros(POSE_PHYSICS_DIM, dtype=np.float32)

    dur = total / max(1.0, v_fps)
    n_samples = min(max_frames, max(1, int(round(dur * sample_fps))))
    idxs = np.linspace(0, max(0, total - 1), n_samples).round().astype(int).tolist()

    model = YOLO(model_name)
    per_frame: list[list[dict[str, Any]]] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            per_frame.append([])
            continue
        res = model.predict(bgr, verbose=False, device=device)
        persons: list[dict[str, Any]] = []
        if res and res[0].boxes is not None and res[0].keypoints is not None:
            boxes = res[0].boxes.xyxy.cpu().numpy()
            kpts = res[0].keypoints.xy.cpu().numpy()  # (N, 17, 2) COCO
            kconf = res[0].keypoints.conf.cpu().numpy() if getattr(res[0].keypoints, "conf", None) is not None else None
            for p_i, (b, kp) in enumerate(zip(boxes, kpts)):
                if kp.shape[0] < 13:
                    continue
                bx0, by0, bx1, by1 = float(b[0] / w), float(b[1] / h), float(b[2] / w), float(b[3] / h)
                bcx, bbh = 0.5 * (bx0 + bx1), max(1e-4, by1 - by0)

                def _valid_pt(j: int) -> bool:
                    if kconf is not None and float(kconf[p_i, j]) < 0.25:
                        return False
                    return float(kp[j, 0]) > 1.0 or float(kp[j, 1]) > 1.0

                def _joint_pair(j1: int, j2: int, fallback_y_frac: float) -> list[float]:
                    pts = [kp[j] / np.array([w, h]) for j in (j1, j2) if _valid_pt(j)]
                    if pts:
                        m = np.mean(pts, axis=0)
                        return [float(m[0]), float(m[1])]
                    return [bcx, by0 + fallback_y_frac * bbh]

                head_pt = (
                    [float(kp[0, 0] / w), float(kp[0, 1] / h)]
                    if _valid_pt(0)
                    else [bcx, by0 + 0.12 * bbh]
                )
                sh_pt = _joint_pair(5, 6, 0.25)
                hip_pt = _joint_pair(11, 12, 0.55)
                persons.append({
                    "bbox": [bx0, by0, bx1, by1],
                    "head": head_pt,
                    "shoulder": sh_pt,
                    "hip": hip_pt,
                })
        per_frame.append(persons)
    cap.release()
    eff_fps = n_samples / max(0.5, dur)
    return compute_pose_physics_from_tracks(per_frame, fps=eff_fps)


def compute_silhouette_physics_from_frames(
    frames_bgr_or_rgb: Sequence[np.ndarray],
    fps: float = 2.0,
) -> np.ndarray:
    """Zero-GPU 6-D foreground silhouette dynamics extractor (OpenCV + NumPy).

    Uses median background subtraction + consecutive pixel diff to measure:
      0: max_horiz_ratio       — max (width / height) of active foreground blob (prone body)
      1: max_downward_y_vel    — max downward foreground centroid velocity (fall collapse)
      2: aspect_drop_ratio     — max relative drop in foreground (h / w) ratio (upright -> prone)
      3: post_drop_still_frac  — fraction of frames after peak drop with low pixel diff
      4: full_clip_still_frac  — fraction of all frames with very low pixel diff (Sleeping_On_Duty)
      5: high_motion_area_frac — mean active motion energy in largest dynamic regions (Fighting)
    """
    if not (math.isfinite(fps) and fps > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps}")
    if len(frames_bgr_or_rgb) < 2:
        return np.zeros(POSE_PHYSICS_DIM, dtype=np.float32)

    grays: list[np.ndarray] = []
    for fr in frames_bgr_or_rgb:
        arr = np.asarray(fr, dtype=np.float32)
        if arr.ndim == 3:
            g = arr.mean(axis=-1)
        else:
            g = arr
        grays.append(g)
    stack = np.stack(grays, axis=0)  # (T, H, W)
    t_len, h, w = stack.shape
    if h == 0 or w == 0:
        return np.zeros(POSE_PHYSICS_DIM, dtype=np.float32)

    # Pixel motion energy per consecutive step
    diffs = np.abs(stack[1:] - stack[:-1])  # (T-1, H, W)
    step_energy = diffs.mean(axis=(1, 2)) / 255.0
    full_clip_still = float(np.mean(step_energy < 0.008))
    high_motion = float(np.mean(diffs > 18.0))

    # Foreground mask relative to temporal median (handles moving person vs static background)
    bg_med = np.median(stack, axis=0, keepdims=True)
    fg = np.abs(stack - bg_med) > 20.0

    # For nearly static clips (e.g. Sleeping), fall back to frame-wise saliency vs border median
    if float(fg.mean()) < 1e-4:
        return np.array([0.0, 0.0, 0.0, 0.0, full_clip_still, high_motion], dtype=np.float32)

    horiz_ratios: list[float] = []
    aspects: list[float] = []
    cent_ys: list[float] = []
    frame_idxs: list[int] = []
    for t in range(t_len):
        ys, xs = np.nonzero(fg[t])
        if xs.size < 10:
            continue
        bw = max(1.0, float(xs.max() - xs.min() + 1))
        bh = max(1.0, float(ys.max() - ys.min() + 1))
        horiz_ratios.append(min(5.0, bw / bh))
        aspects.append(bh / bw)
        cent_ys.append(float(ys.mean()) / float(h))
        frame_idxs.append(t)

    if not cent_ys:
        return np.array([0.0, 0.0, 0.0, 0.0, full_clip_still, high_motion], dtype=np.float32)

    max_horiz = float(max(horiz_ratios))
    if len(cent_ys) >= 2:
        dts = [max(1, frame_idxs[i] - frame_idxs[i - 1]) / float(fps) for i in range(1, len(cent_ys))]
        down_vels = [(cent_ys[i] - cent_ys[i - 1]) / dts[i - 1] for i in range(1, len(cent_ys))]
        max_down_vel = float(max(0.0, max(down_vels)))
        peak_drop_idx = int(np.argmax(down_vels)) + 1
    else:
        max_down_vel = 0.0
        peak_drop_idx = 0

    asp_arr = np.asarray(aspects, dtype=np.float64)
    run_max = np.maximum.accumulate(asp_arr)
    aspect_drop = float(np.clip((run_max - asp_arr) / np.maximum(run_max, 1e-4), 0.0, 1.0).max())

    post_frame_idx = frame_idxs[peak_drop_idx] if frame_idxs else 0
    post_start = min(len(step_energy) - 1, max(0, post_frame_idx))
    post_still = float(np.mean(step_energy[post_start:] < 0.012)) if max_down_vel > 0.05 else 0.0

    vec = np.array(
        [max_horiz, max_down_vel, aspect_drop, post_still, full_clip_still, high_motion],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def extract_silhouette_physics_opencv(
    video_path: str | Path,
    sample_fps: float = 2.0,
    max_frames: int = 80,
    resize_w: int = 160,
    resize_h: int = 120,
) -> np.ndarray:
    """Decode downsampled frames on CPU and compute 6-D silhouette dynamics physics vector."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    v_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total <= 0:
        cap.release()
        return np.zeros(POSE_PHYSICS_DIM, dtype=np.float32)
    dur = total / max(1.0, v_fps)
    n_samples = min(max_frames, max(2, int(round(dur * sample_fps))))
    idxs = np.linspace(0, max(0, total - 1), n_samples).round().astype(int).tolist()
    frames: list[np.ndarray] = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            small = cv2.resize(bgr, (resize_w, resize_h), interpolation=cv2.INTER_AREA)
            frames.append(small)
    cap.release()
    if len(frames) == 0:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")
    if len(frames) < 2:
        return np.zeros(POSE_PHYSICS_DIM, dtype=np.float32)
    eff_fps = len(frames) / max(0.5, dur)
    return compute_silhouette_physics_from_frames(frames, fps=eff_fps)
