# -*- coding: utf-8 -*-
"""XD-Violence: parse multi-label filenames and temporal annotations -> frame-level ground truth.

Filename convention:
    - Normal:  `<name>_label_A.mp4`
    - Violent: `<name>_label_<c1>-<c2>-<c3>.mp4` (sentinel `0` = unused slot)

Violence codes:
    A  -> Normal
    B1 -> Fighting
    B2 -> Shooting
    B4 -> Riot
    B5 -> Abuse
    B6 -> Car Accident (mapped to RoadAccidents in unified taxonomy)
    G  -> Explosion

Test annotation file (`annotations.txt`, space-separated):
    `<video_name> <start1> <end1> [<start2> <end2> ...]`
    0-indexed inclusive frame ranges `[start, end]`; normal test videos are omitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vad.datasets.ucf_crime import frame_labels
from vad.types import EventType

UNIFIED_CLASSES: tuple[str, ...] = (
    "Normal",
    "Abuse",
    "Arrest",
    "Arson",
    "Assault",
    "Burglary",
    "Explosion",
    "Fighting",
    "RoadAccidents",
    "Robbery",
    "Shooting",
    "Shoplifting",
    "Stealing",
    "Vandalism",
    "Riot",
)
UNIFIED_CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(UNIFIED_CLASSES)}

XD_CODE_TO_CLASS: dict[str, str] = {
    "A": "Normal",
    "B1": "Fighting",
    "B2": "Shooting",
    "B4": "Riot",
    "B5": "Abuse",
    "B6": "RoadAccidents",
    "G": "Explosion",
}


@dataclass(frozen=True)
class XDAnnotation:
    video_id: str
    labels: tuple[str, ...]
    segments: tuple[tuple[int, int], ...]

    @property
    def event_types(self) -> tuple[EventType, ...]:
        return tuple(EventType.from_label(lbl) for lbl in self.labels)


def _strip_video_ext(name: str) -> str:
    low = name.lower()
    for ext in (".mp4", ".avi", ".mkv", ".mov"):
        if low.endswith(ext):
            return name[: -len(ext)]
    return name


def _validate_video_id(video_id: str) -> str:
    if (
        not video_id
        or video_id in {".", ".."}
        or "/" in video_id
        or "\\" in video_id
        or "\x00" in video_id
    ):
        raise ValueError(f"Unsafe or empty video_id: {video_id!r}")
    return video_id


def parse_xd_filename_labels(video_id: str) -> tuple[str, ...]:
    """Parse XD-Violence multi-label codes from video_id (or filename) -> unified class names."""
    stem = _validate_video_id(_strip_video_ext(video_id.strip()))
    marker = "_label_"
    pos = stem.rfind(marker)
    if pos < 0:
        raise ValueError(f"Missing '_label_' suffix in XD-Violence video_id: {video_id!r}")
    raw_codes = stem[pos + len(marker) :].strip()
    if not raw_codes:
        raise ValueError(f"Empty '_label_' suffix in XD-Violence video_id: {video_id!r}")

    tokens = [tok.strip() for tok in raw_codes.split("-")]
    if tokens == ["A"]:
        return ("Normal",)

    seen: set[str] = set()
    mapped: list[str] = []
    for tok in tokens:
        if tok == "0":
            continue
        if tok not in XD_CODE_TO_CLASS or tok == "A":
            raise ValueError(f"Unknown or invalid XD-Violence code {tok!r} in {video_id!r}")
        cls_name = XD_CODE_TO_CLASS[tok]
        if cls_name not in seen:
            seen.add(cls_name)
            mapped.append(cls_name)
    if not mapped:
        raise ValueError(f"No active violence codes in XD-Violence video_id: {video_id!r}")
    return tuple(mapped)


def is_xd_normal(video_id: str) -> bool:
    """Return True if XD-Violence video_id has normal label 'A'."""
    return parse_xd_filename_labels(video_id) == ("Normal",)


def parse_xd_annotation_line(line: str) -> XDAnnotation | None:
    """Parse one line of XD-Violence annotations.txt -> XDAnnotation. Empty line -> None."""
    parts = line.split()
    if not parts:
        return None
    if len(parts) < 3 or (len(parts) - 1) % 2 != 0:
        raise ValueError(f"XD annotation line must have video_id + even frame pairs: {line!r}")
    video_id = _validate_video_id(_strip_video_ext(parts[0]))
    labels = parse_xd_filename_labels(video_id)
    try:
        nums = [int(x) for x in parts[1:]]
    except ValueError as e:
        raise ValueError(f"Non-integer frame index in XD annotation line: {line!r}") from e

    segments: list[tuple[int, int]] = []
    for i in range(0, len(nums), 2):
        start, end = nums[i], nums[i + 1]
        if start < 0 or end < 0:
            raise ValueError(f"Negative frame index in {video_id}: {start}..{end}")
        if end < start:
            raise ValueError(f"Reversed segment (end < start) in {video_id}: {start}..{end}")
        segments.append((start, end))
    return XDAnnotation(video_id=video_id, labels=labels, segments=tuple(segments))


def load_xd_annotations(path: str | Path) -> dict[str, XDAnnotation]:
    """Read XD-Violence annotations.txt -> {video_id: XDAnnotation} (utf-8-sig)."""
    out: dict[str, XDAnnotation] = {}
    with open(path, encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, start=1):
            try:
                ann = parse_xd_annotation_line(line)
            except ValueError as e:
                raise ValueError(f"{path}:{lineno}: {e}") from e
            if ann is not None:
                out[ann.video_id] = ann
    return out


def load_xd_gt(annotations: dict[str, XDAnnotation], video_id: str, n_frames: int) -> np.ndarray:
    """Frame-level bool GT for one XD-Violence video; missing video -> all False (normal)."""
    ann = annotations.get(video_id)
    return frame_labels(n_frames, ann.segments if ann else ())
