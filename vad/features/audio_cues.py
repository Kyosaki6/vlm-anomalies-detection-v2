# -*- coding: utf-8 -*-
"""2-fps lightweight audio impulse & spectral cues extractor for XD-Violence (v8 Task 3).

Extracts 8 finite float32 channels per ``target_fps`` temporal bin of shape ``(T, 8)``:
  0: rms_energy        — log1p RMS amplitude in bin
  1: rms_onset_spike   — positive bin-to-bin RMS energy onset delta
  2: spectral_flux     — L2 spectral magnitude flux between consecutive bins
  3: spectral_centroid — normalized spectral centroid in [0, 1] (relative to Nyquist)
  4: high_freq_ratio   — fraction of spectral power above 3 kHz
  5: low_freq_boom     — fraction of spectral power below 300 Hz
  6: zcr               — zero-crossing rate in [0, 1]
  7: has_audio_flag    — 1.0 when non-silent audio is present, 0.0 on silent/audio-less clips
"""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np

AUDIO_CUES_DIM: int = 8
AUDIO_CUES_CHANNELS: tuple[str, ...] = (
    "rms_energy",
    "rms_onset_spike",
    "spectral_flux",
    "spectral_centroid",
    "high_freq_ratio",
    "low_freq_boom",
    "zcr",
    "has_audio_flag",
)

_SILENCE_EPS: float = 1e-7


def _validate_video_id(video_id: str) -> str:
    if (
        not isinstance(video_id, str)
        or not video_id.strip()
        or video_id in (".", "..")
        or "/" in video_id
        or "\\" in video_id
        or ".." in video_id
    ):
        raise ValueError(f"Unsafe video_id: {video_id!r}")
    return video_id


def _validate_audio_params(
    sr: int, target_fps: float, n_frames_hint: int | None
) -> int:
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or int(sr) <= 0:
        raise ValueError(f"sr must be a positive integer, got {sr!r}")
    if (
        isinstance(target_fps, bool)
        or not isinstance(target_fps, (int, float, np.floating, np.integer))
        or not (math.isfinite(float(target_fps)) and float(target_fps) > 0.0)
    ):
        raise ValueError(f"target_fps must be finite and > 0, got {target_fps!r}")
    if n_frames_hint is not None:
        if (
            isinstance(n_frames_hint, bool)
            or not isinstance(n_frames_hint, (int, np.integer))
            or int(n_frames_hint) <= 0
        ):
            raise ValueError(
                f"n_frames_hint must be a positive integer or None, got {n_frames_hint!r}"
            )
    return max(1, int(round(float(sr) / float(target_fps))))


def _to_mono_float32(pcm: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm)
    if arr.ndim == 0 or arr.ndim > 2:
        raise ValueError(f"Expected 1D or 2D PCM array, got shape={arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        if arr.size > 0 and not np.isfinite(arr).all():
            raise ValueError("PCM array contains NaN or Inf values")
        mono = arr.astype(np.float32, copy=False)
    elif np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        mono = arr.astype(np.float32) / scale
    else:
        raise ValueError(f"Unsupported PCM dtype: {arr.dtype}")

    if mono.ndim == 2:
        if mono.size == 0:
            return np.empty((0,), dtype=np.float32)
        # Mix channels along the smaller axis (supports both (N, C) and (C, N))
        ch_axis = 1 if mono.shape[1] <= mono.shape[0] else 0
        mono = mono.mean(axis=ch_axis, dtype=np.float32)
    return mono


def compute_audio_cues_from_pcm(
    pcm: np.ndarray,
    *,
    sr: int = 16000,
    target_fps: float = 2.0,
    n_frames_hint: int | None = None,
) -> np.ndarray:
    """Compute ``(T, 8)`` finite float32 audio impulse & spectral cues from PCM samples."""
    hop = _validate_audio_params(sr, target_fps, n_frames_hint)
    mono = _to_mono_float32(pcm)

    if mono.size == 0:
        n_bins = int(n_frames_hint) if n_frames_hint is not None else 1
        return np.zeros((n_bins, AUDIO_CUES_DIM), dtype=np.float32)

    n_bins_raw = max(1, int(math.ceil(mono.size / hop)))
    if float(np.max(np.abs(mono))) < _SILENCE_EPS:
        n_bins = int(n_frames_hint) if n_frames_hint is not None else n_bins_raw
        return np.zeros((n_bins, AUDIO_CUES_DIM), dtype=np.float32)

    sr_f = float(sr)
    nyquist = sr_f / 2.0
    freqs = np.fft.rfftfreq(hop, d=1.0 / sr_f).astype(np.float32)
    hi_mask = freqs > 3000.0
    lo_mask = freqs < 300.0
    hann_full = (
        np.hanning(hop).astype(np.float32)
        if hop > 1
        else np.ones(1, dtype=np.float32)
    )

    out = np.zeros((n_bins_raw, AUDIO_CUES_DIM), dtype=np.float32)
    prev_rms_energy = 0.0
    prev_mag: np.ndarray | None = None

    for b in range(n_bins_raw):
        seg = mono[b * hop : (b + 1) * hop]
        seg_len = seg.size

        rms = float(np.sqrt(np.mean(seg * seg)))
        rms_energy = float(math.log1p(rms))
        rms_onset_spike = max(0.0, rms_energy - prev_rms_energy) if b > 0 else 0.0

        if seg_len == hop:
            padded = seg * hann_full
        else:
            win = (
                np.hanning(seg_len).astype(np.float32)
                if seg_len > 1
                else np.ones(1, dtype=np.float32)
            )
            padded = np.zeros(hop, dtype=np.float32)
            padded[:seg_len] = seg * win

        mag = np.abs(np.fft.rfft(padded)).astype(np.float32) / float(seg_len)
        power = mag * mag

        spectral_flux = (
            float(np.linalg.norm(mag - prev_mag)) if prev_mag is not None else 0.0
        )

        mag_sum = float(mag.sum())
        if mag_sum > 1e-12 and nyquist > 0.0:
            spectral_centroid = float(np.dot(freqs, mag) / mag_sum / nyquist)
        else:
            spectral_centroid = 0.0

        power_sum = float(power.sum())
        if power_sum > 1e-12:
            high_freq_ratio = float(power[hi_mask].sum() / power_sum)
            low_freq_boom = float(power[lo_mask].sum() / power_sum)
        else:
            high_freq_ratio = 0.0
            low_freq_boom = 0.0

        zcr = float(np.mean((seg[:-1] * seg[1:]) < 0.0)) if seg_len >= 2 else 0.0

        out[b, 0] = rms_energy
        out[b, 1] = rms_onset_spike
        out[b, 2] = spectral_flux
        out[b, 3] = spectral_centroid
        out[b, 4] = high_freq_ratio
        out[b, 5] = low_freq_boom
        out[b, 6] = zcr
        out[b, 7] = 1.0

        prev_rms_energy = rms_energy
        prev_mag = mag

    if n_frames_hint is not None:
        target_len = int(n_frames_hint)
        if n_bins_raw > target_len:
            out = out[:target_len]
        elif n_bins_raw < target_len:
            pad = np.zeros((target_len - n_bins_raw, AUDIO_CUES_DIM), dtype=np.float32)
            pad[:, 7] = 1.0
            out = np.concatenate([out, pad], axis=0)

    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _estimate_video_bins(video_path: Path, target_fps: float) -> int:
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 1
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            n_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if math.isfinite(fps) and fps > 0.0 and math.isfinite(n_frames) and n_frames > 0.0:
                duration = n_frames / fps
                return max(1, int(round(duration * float(target_fps))))
        finally:
            cap.release()
    except Exception:
        pass
    return 1


def extract_audio_cues_video(
    video_path: str | Path,
    *,
    sr: int = 16000,
    target_fps: float = 2.0,
    n_frames_hint: int | None = None,
) -> np.ndarray:
    """Decode audio via ``ffmpeg`` and extract ``(T, 8)`` cues; returns clean zeros on silent/audio-less videos."""
    _validate_audio_params(sr, target_fps, n_frames_hint)
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    def _silent_fallback() -> np.ndarray:
        n_bins = (
            int(n_frames_hint)
            if n_frames_hint is not None
            else _estimate_video_bins(path, target_fps)
        )
        return np.zeros((n_bins, AUDIO_CUES_DIM), dtype=np.float32)

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sr)),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            check=False,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return _silent_fallback()

    if proc.returncode != 0 or not proc.stdout or len(proc.stdout) < 2:
        return _silent_fallback()

    n_bytes = (len(proc.stdout) // 2) * 2
    pcm = (
        np.frombuffer(proc.stdout[:n_bytes], dtype="<i2").astype(np.float32) / 32768.0
    )
    return compute_audio_cues_from_pcm(
        pcm, sr=sr, target_fps=target_fps, n_frames_hint=n_frames_hint
    )


def save_audio_cues(
    vec: np.ndarray, video_id: str, out_dir: str | Path
) -> Path:
    """Atomically write (T, 8) audio cues array as float16 .npy to <out_dir>/<video_id>.npy."""
    vid = _validate_video_id(video_id)
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != AUDIO_CUES_DIM:
        raise ValueError(
            f"Expected (T>=1, {AUDIO_CUES_DIM}) array, got shape={arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Audio cues array contains NaN or Inf values")

    arr16 = arr.astype(np.float16)
    if not np.isfinite(arr16).all():
        raise ValueError("Audio cues array overflows float16")

    out_path = Path(out_dir) / f"{vid}.npy"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr16)
    os.replace(tmp, out_path)
    return out_path


def load_audio_cues(
    video_id: str, out_dir: str | Path
) -> np.ndarray | None:
    """Load cached (T, 8) audio cues array as float32; returns None if missing."""
    vid = _validate_video_id(video_id)
    path = Path(out_dir) / f"{vid}.npy"
    if not path.is_file():
        return None
    arr = np.load(path).astype(np.float32)
    if (
        arr.ndim != 2
        or arr.shape[0] < 1
        or arr.shape[1] != AUDIO_CUES_DIM
        or not np.isfinite(arr).all()
    ):
        raise ValueError(f"Corrupt audio cues cache {path}: shape={arr.shape}")
    return arr
