# -*- coding: utf-8 -*-
"""2-fps person-centric tracklet crop selector & interaction kinematics (v8 Task 2).

Targets fine-grained person-object anomalies (Shoplifting, Burglary, Stealing) by:
  1. Selecting up to ``max_persons`` most-active person bounding boxes per frame
     (ranked by local frame-diff energy inside each box, expanded by ``pad_frac``
     and clamped to frame bounds). Uses supplied YOLO person detections on GPU or
     falls back to OpenCV MOG2 vertical foreground contours on CPU.
  2. Cropping RGB ``PIL.Image`` patches for downstream ``SigLIPEmbedder`` pooling.
  3. Computing a 4-D per-frame interaction kinematics stream ``(T, 4)`` float32:
       0: n_persons_norm    — min(1.0, n_persons / 5.0)
       1: max_person_motion — max mean frame-diff inside detected person boxes
       2: torso_hand_energy — max mean frame-diff in mid-torso (y in [30%, 75%] of bbox)
       3: dwell_score       — exponential dwell counter while person centroid moves < 0.05 W
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

PERSON_KIN_DIM: int = 4
PERSON_KIN_CHANNELS: tuple[str, ...] = (
    "n_persons_norm",
    "max_person_motion",
    "torso_hand_energy",
    "dwell_score",
)


def _validate_video_id(video_id: str) -> str:
    if (
        not isinstance(video_id, str)
        or not video_id.strip()
        or video_id != video_id.strip()
        or video_id in (".", "..")
        or "/" in video_id
        or "\\" in video_id
        or ".." in video_id
    ):
        raise ValueError(f"Unsafe video_id: {video_id!r}")
    return video_id


def _validate_rgb_frame(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"Expected non-empty (H, W, 3) RGB frame, got shape={arr.shape}"
        )
    if np.issubdtype(arr.dtype, np.floating):
        if not np.isfinite(arr).all():
            raise ValueError("Frame contains NaN or Inf values")
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if arr.dtype == np.uint8:
        return arr
    return np.clip(arr, 0, 255).astype(np.uint8)


def _validate_box_coords(box: Sequence[int | float]) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError(f"Expected 4-element box (x0, y0, x1, y1), got {box!r}")
    vals = tuple(float(v) for v in box)
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Box contains NaN or Inf: {box!r}")
    return vals


def _clamp_box(
    box: Sequence[int | float], width: int, height: int
) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = _validate_box_coords(box)
    rx0 = max(0, min(width, int(round(x0))))
    ry0 = max(0, min(height, int(round(y0))))
    rx1 = max(0, min(width, int(round(x1))))
    ry1 = max(0, min(height, int(round(y1))))
    if rx1 <= rx0 or ry1 <= ry0:
        return None
    return (rx0, ry0, rx1, ry1)


def _pad_and_clamp_box(
    box: tuple[int, int, int, int], width: int, height: int, pad_frac: float
) -> tuple[int, int, int, int]:
    rx0, ry0, rx1, ry1 = box
    bw = rx1 - rx0
    bh = ry1 - ry0
    px = int(round(bw * pad_frac))
    py = int(round(bh * pad_frac))
    px0 = max(0, rx0 - px)
    py0 = max(0, ry0 - py)
    px1 = min(width, rx1 + px)
    py1 = min(height, ry1 + py)
    if px1 <= px0:
        px1 = min(width, px0 + 1)
    if py1 <= py0:
        py1 = min(height, py0 + 1)
    return (px0, py0, px1, py1)


def _compute_frame_diffs(grays: list[np.ndarray]) -> list[np.ndarray]:
    n = len(grays)
    diffs: list[np.ndarray] = []
    for t in range(n):
        g = grays[t]
        if n == 1:
            diffs.append(np.zeros(g.shape, dtype=np.float32))
        elif t == 0:
            nxt = grays[1]
            if nxt.shape != g.shape:
                nxt = cv2.resize(nxt, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            diffs.append(cv2.absdiff(nxt, g).astype(np.float32) / 255.0)
        else:
            prv = grays[t - 1]
            if prv.shape != g.shape:
                prv = cv2.resize(prv, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            diffs.append(cv2.absdiff(g, prv).astype(np.float32) / 255.0)
    return diffs


def _mog2_fallback_boxes(
    rgb_frames: list[np.ndarray],
) -> list[list[tuple[int, int, int, int]]]:
    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=50, varThreshold=25, detectShadows=False
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out: list[list[tuple[int, int, int, int]]] = []
    for t, rgb in enumerate(rgb_frames):
        h, w = rgb.shape[:2]
        fg = bg_sub.apply(rgb)
        if t == 0:
            # First frame only initializes MOG2 background model
            out.append([])
            continue
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(w * h)
        min_area = max(16.0, 0.002 * frame_area)
        max_area = 0.85 * frame_area
        boxes_t: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 4 or bh < 8:
                continue
            aspect = float(bh) / float(bw)
            # Vertical aspect ratio filter for standing/walking person silhouettes
            if aspect < 1.1 or aspect > 10.0:
                continue
            boxes_t.append((int(x), int(y), int(x + bw), int(y + bh)))
        out.append(boxes_t)
    return out


def select_active_person_boxes(
    frames_rgb: Sequence[np.ndarray],
    *,
    det_boxes_per_frame: Sequence[Sequence[tuple[int, int, int, int]]] | None = None,
    max_persons: int = 2,
    pad_frac: float = 0.20,
) -> list[list[tuple[int, int, int, int]]]:
    """Select up to ``max_persons`` active person boxes per frame, padded & clamped.

    When ``det_boxes_per_frame`` is supplied (e.g. from YOLO), ranks candidate boxes
    by local frame-diff energy inside each box and keeps top ``max_persons`` with
    ``pad_frac`` expansion clamped to ``[0, W] x [0, H]``.
    When ``det_boxes_per_frame`` is ``None`` (CPU fallback), uses OpenCV MOG2
    foreground contours with a vertical aspect ratio filter.
    """
    if isinstance(max_persons, bool) or not isinstance(max_persons, int) or max_persons < 1:
        raise ValueError(f"max_persons must be an integer >= 1, got {max_persons!r}")
    if not (math.isfinite(pad_frac) and pad_frac >= 0.0):
        raise ValueError(f"pad_frac must be finite and >= 0.0, got {pad_frac!r}")
    if len(frames_rgb) == 0:
        raise ValueError("frames_rgb must be non-empty")
    if det_boxes_per_frame is not None and len(det_boxes_per_frame) != len(frames_rgb):
        raise ValueError(
            f"det_boxes_per_frame length ({len(det_boxes_per_frame)}) != "
            f"frames_rgb length ({len(frames_rgb)})"
        )

    rgb_frames = [_validate_rgb_frame(f) for f in frames_rgb]
    grays = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in rgb_frames]
    diffs = _compute_frame_diffs(grays)

    raw_per_frame: Sequence[Sequence[tuple[int, int, int, int]]]
    if det_boxes_per_frame is None:
        raw_per_frame = _mog2_fallback_boxes(rgb_frames)
    else:
        raw_per_frame = det_boxes_per_frame

    selected: list[list[tuple[int, int, int, int]]] = []
    for t, rgb in enumerate(rgb_frames):
        h, w = rgb.shape[:2]
        diff_t = diffs[t]
        scored: list[tuple[float, int, tuple[int, int, int, int]]] = []
        for raw_box in raw_per_frame[t]:
            clamped = _clamp_box(raw_box, w, h)
            if clamped is None:
                continue
            rx0, ry0, rx1, ry1 = clamped
            energy = float(diff_t[ry0:ry1, rx0:rx1].mean())
            area = (rx1 - rx0) * (ry1 - ry0)
            padded = _pad_and_clamp_box(clamped, w, h, pad_frac)
            scored.append((energy, area, padded))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected.append([item[2] for item in scored[:max_persons]])
    return selected


def crop_person_patches(
    frame_rgb: np.ndarray,
    boxes: Sequence[tuple[int, int, int, int]],
) -> list[Image.Image]:
    """Crop RGB ``PIL.Image`` patches for each ``(x0, y0, x1, y1)`` box."""
    rgb = _validate_rgb_frame(frame_rgb)
    h, w = rgb.shape[:2]
    patches: list[Image.Image] = []
    for box in boxes:
        clamped = _clamp_box(box, w, h)
        if clamped is None:
            raise ValueError(f"Empty or out-of-bounds box {box!r} for frame {(h, w)}")
        x0, y0, x1, y1 = clamped
        patches.append(Image.fromarray(rgb[y0:y1, x0:x1], mode="RGB"))
    return patches


def compute_person_interaction_kinematics(
    frames_rgb: Sequence[np.ndarray],
    boxes_per_frame: Sequence[Sequence[tuple[int, int, int, int]]],
) -> np.ndarray:
    """Compute ``(T, 4)`` finite float32 person interaction kinematics.

    Channels:
      0: n_persons_norm    — min(1.0, len(boxes_t) / 5.0)
      1: max_person_motion — max local frame-diff energy inside person boxes
      2: torso_hand_energy — max mid-torso (y in [30%, 75%] of bbox) frame-diff energy
      3: dwell_score       — exponential dwell counter when centroid moves < 0.05 W
    """
    if len(frames_rgb) == 0:
        raise ValueError("frames_rgb must be non-empty")
    if len(boxes_per_frame) != len(frames_rgb):
        raise ValueError(
            f"boxes_per_frame length ({len(boxes_per_frame)}) != "
            f"frames_rgb length ({len(frames_rgb)})"
        )

    rgb_frames = [_validate_rgb_frame(f) for f in frames_rgb]
    grays = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in rgb_frames]

    n = len(rgb_frames)
    out = np.zeros((n, PERSON_KIN_DIM), dtype=np.float32)

    dwell = 0.0
    dwell_alpha = 0.25
    prev_centroids: list[tuple[float, float]] = []

    for t in range(n):
        g = grays[t]
        h, w = g.shape[:2]
        if t > 0:
            prv = grays[t - 1]
            if prv.shape != g.shape:
                prv = cv2.resize(prv, (w, h), interpolation=cv2.INTER_AREA)
            diff_t = cv2.absdiff(g, prv).astype(np.float32) / 255.0
        else:
            diff_t = None

        valid_boxes: list[tuple[int, int, int, int]] = []
        for raw_box in boxes_per_frame[t]:
            clamped = _clamp_box(raw_box, w, h)
            if clamped is not None:
                valid_boxes.append(clamped)

        n_persons_norm = min(1.0, float(len(valid_boxes)) / 5.0)
        max_motion = 0.0
        max_torso = 0.0
        curr_centroids: list[tuple[float, float]] = []

        for x0, y0, x1, y1 in valid_boxes:
            cx = 0.5 * float(x0 + x1)
            cy = 0.5 * float(y0 + y1)
            curr_centroids.append((cx, cy))

            if diff_t is not None:
                box_motion = float(diff_t[y0:y1, x0:x1].mean())
                if box_motion > max_motion:
                    max_motion = box_motion

                bh = y1 - y0
                ty0 = y0 + int(round(0.30 * bh))
                ty1 = y0 + int(round(0.75 * bh))
                ty0 = max(y0, min(y1 - 1, ty0))
                ty1 = max(ty0 + 1, min(y1, ty1))
                torso_motion = float(diff_t[ty0:ty1, x0:x1].mean())
                if torso_motion > max_torso:
                    max_torso = torso_motion

        if curr_centroids and prev_centroids:
            min_dist_w = min(
                math.hypot(cx - pcx, cy - pcy) / float(w)
                for cx, cy in curr_centroids
                for pcx, pcy in prev_centroids
            )
            if min_dist_w < 0.05:
                dwell = (1.0 - dwell_alpha) * dwell + dwell_alpha * 1.0
            else:
                dwell = (1.0 - dwell_alpha) * dwell
        elif not curr_centroids:
            dwell = (1.0 - dwell_alpha) * dwell

        prev_centroids = curr_centroids
        out[t, 0] = n_persons_norm
        out[t, 1] = max_motion
        out[t, 2] = max_torso
        out[t, 3] = dwell

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def pool_person_crop_embeddings(
    frames_rgb: Sequence[np.ndarray],
    boxes_per_frame: Sequence[Sequence[tuple[int, int, int, int]]],
    embedder: Any,
    *,
    pool: str = "mean",
) -> np.ndarray:
    """Embed cropped person patches per frame and pool into ``(T, D)`` float32.

    Frames with no person boxes receive an all-zero vector of shape ``(D,)``.
    """
    if pool not in ("mean", "max"):
        raise ValueError(f"pool must be 'mean' or 'max', got {pool!r}")
    if len(frames_rgb) == 0:
        raise ValueError("frames_rgb must be non-empty")
    if len(boxes_per_frame) != len(frames_rgb):
        raise ValueError(
            f"boxes_per_frame length ({len(boxes_per_frame)}) != "
            f"frames_rgb length ({len(frames_rgb)})"
        )

    all_patches: list[Image.Image] = []
    slices: list[tuple[int, int]] = []
    for frame, boxes in zip(frames_rgb, boxes_per_frame):
        start = len(all_patches)
        if boxes:
            all_patches.extend(crop_person_patches(frame, boxes))
        slices.append((start, len(all_patches)))

    n_frames = len(frames_rgb)
    if not all_patches:
        dim = getattr(embedder, "embedding_dim", None) or getattr(embedder, "dim", None)
        if dim is None:
            probe = embedder.embed_images([Image.new("RGB", (16, 16))])
            dim = int(probe.shape[1])
        return np.zeros((n_frames, int(dim)), dtype=np.float32)

    raw_embs = np.asarray(embedder.embed_images(all_patches), dtype=np.float32)
    if raw_embs.ndim != 2 or raw_embs.shape[0] != len(all_patches):
        raise RuntimeError(
            f"Embedder returned unexpected shape {raw_embs.shape} for {len(all_patches)} patches"
        )
    dim = int(raw_embs.shape[1])
    out = np.zeros((n_frames, dim), dtype=np.float32)
    for t, (start, end) in enumerate(slices):
        if end <= start:
            continue
        chunk = raw_embs[start:end]
        if pool == "mean":
            vec = chunk.mean(axis=0)
        else:
            vec = chunk.max(axis=0)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8 and math.isfinite(norm):
            vec = vec / norm
        out[t] = vec
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def decode_sampled_frames_rgb(
    video_path: str | Path,
    *,
    sample_fps: float = 2.0,
    max_side: int | None = None,
) -> list[np.ndarray]:
    """Sequentially sample RGB uint8 frames from a video at ``sample_fps``."""
    if not (math.isfinite(sample_fps) and sample_fps > 0.0):
        raise ValueError(f"sample_fps must be finite and > 0, got {sample_fps!r}")
    if max_side is not None and max_side <= 0:
        raise ValueError(f"max_side must be > 0 or None, got {max_side!r}")

    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")

    frames: list[np.ndarray] = []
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
                    if max_side is not None:
                        h, w = bgr.shape[:2]
                        longest = max(h, w)
                        if longest > max_side:
                            scale = float(max_side) / float(longest)
                            bgr = cv2.resize(
                                bgr,
                                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                                interpolation=cv2.INTER_AREA,
                            )
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                sample_k += 1
                next_target = int(round(sample_k * stride))
                if next_target <= frame_idx:
                    next_target = frame_idx + 1
            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {path}")
    return frames


def detect_person_boxes_yolo(
    frames_rgb: Sequence[np.ndarray],
    *,
    model_name: str = "yolo11n.pt",
    device: str | None = None,
    conf: float = 0.25,
    yolo_model: Any = None,
) -> list[list[tuple[int, int, int, int]]]:
    """Run lazy-loaded Ultralytics YOLO (person class 0) on RGB frames."""
    if len(frames_rgb) == 0:
        raise ValueError("frames_rgb must be non-empty")

    model = yolo_model
    if model is None:
        from ultralytics import YOLO

        model = YOLO(model_name)

    det_per_frame: list[list[tuple[int, int, int, int]]] = []
    for frame in frames_rgb:
        rgb = _validate_rgb_frame(frame)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        kwargs: dict[str, Any] = {"classes": [0], "conf": conf, "verbose": False}
        if device is not None:
            kwargs["device"] = device
        results = model.predict(bgr, **kwargs)
        boxes_t: list[tuple[int, int, int, int]] = []
        if results and getattr(results[0], "boxes", None) is not None:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            for row in xyxy:
                x0, y0, x1, y1 = (int(round(float(v))) for v in row[:4])
                if x1 > x0 and y1 > y0:
                    boxes_t.append((x0, y0, x1, y1))
        det_per_frame.append(boxes_t)
    return det_per_frame


def _save_atomic_fp16(arr: np.ndarray, video_id: str, out_dir: str | Path) -> Path:
    vid = _validate_video_id(video_id)
    arr32 = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr32).all():
        raise ValueError("Array contains NaN or Inf values")
    arr16 = arr32.astype(np.float16)
    if not np.isfinite(arr16).all():
        raise ValueError("Array overflows float16")

    out_path = Path(out_dir) / f"{vid}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr16)
    os.replace(tmp, out_path)
    return out_path


def save_person_crop_embeddings(
    emb: np.ndarray, video_id: str, out_dir: str | Path
) -> Path:
    """Atomically write ``(T, D)`` person-crop embeddings as float16 ``.npy``."""
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected (T>=1, D>=1) embeddings, got shape={arr.shape}")
    return _save_atomic_fp16(arr, video_id, out_dir)


def load_person_crop_embeddings(
    video_id: str, out_dir: str | Path
) -> np.ndarray | None:
    """Load cached ``(T, D)`` person-crop embeddings as float32; None if missing."""
    vid = _validate_video_id(video_id)
    path = Path(out_dir) / f"{vid}.npy"
    if not path.is_file():
        return None
    arr = np.load(path).astype(np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1 or not np.isfinite(arr).all():
        raise ValueError(f"Corrupt person-crop embeddings cache {path}: shape={arr.shape}")
    return arr


def save_person_kinematics(
    kin: np.ndarray, video_id: str, out_dir: str | Path
) -> Path:
    """Atomically write ``(T, 4)`` person interaction kinematics as float16 ``.npy``."""
    arr = np.asarray(kin, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != PERSON_KIN_DIM:
        raise ValueError(
            f"Expected (T>=1, {PERSON_KIN_DIM}) kinematics, got shape={arr.shape}"
        )
    return _save_atomic_fp16(arr, video_id, out_dir)


def load_person_kinematics(
    video_id: str, out_dir: str | Path
) -> np.ndarray | None:
    """Load cached ``(T, 4)`` person interaction kinematics as float32; None if missing."""
    vid = _validate_video_id(video_id)
    path = Path(out_dir) / f"{vid}.npy"
    if not path.is_file():
        return None
    arr = np.load(path).astype(np.float32)
    if (
        arr.ndim != 2
        or arr.shape[0] < 1
        or arr.shape[1] != PERSON_KIN_DIM
        or not np.isfinite(arr).all()
    ):
        raise ValueError(f"Corrupt person kinematics cache {path}: shape={arr.shape}")
    return arr
