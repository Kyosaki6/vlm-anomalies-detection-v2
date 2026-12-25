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

    for persons in per_frame_persons:
        if not persons:
            continue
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
        # Downward velocity (positive when hip_y increases)
        down_vels = [(hip_ys[i] - hip_ys[i - 1]) * float(fps) for i in range(1, len(hip_ys))]
        max_down_vel = float(max(0.0, max(down_vels)))
        peak_drop_idx = int(np.argmax(down_vels)) + 1
        c_vels = [
            math.hypot(centers[i][0] - centers[i - 1][0], centers[i][1] - centers[i - 1][1]) * float(fps)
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
            for b, kp in zip(boxes, kpts):
                if kp.shape[0] < 13:
                    continue
                head_pt = kp[0] / np.array([w, h])
                sh_pt = 0.5 * (kp[5] + kp[6]) / np.array([w, h])
                hip_pt = 0.5 * (kp[11] + kp[12]) / np.array([w, h])
                persons.append({
                    "bbox": [float(b[0] / w), float(b[1] / h), float(b[2] / w), float(b[3] / h)],
                    "head": [float(head_pt[0]), float(head_pt[1])],
                    "shoulder": [float(sh_pt[0]), float(sh_pt[1])],
                    "hip": [float(hip_pt[0]), float(hip_pt[1])],
                })
        per_frame.append(persons)
    cap.release()
    eff_fps = n_samples / max(0.5, dur)
    return compute_pose_physics_from_tracks(per_frame, fps=eff_fps)
