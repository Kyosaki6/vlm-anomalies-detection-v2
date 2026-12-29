# -*- coding: utf-8 -*-
"""Data_stec label hygiene, canonical clip deduplication, source-domain tagging, and CV grouping.

Zero heavy dependencies (stdlib only) so offline audits and unit tests run anywhere.
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

SOURCE_DOMAINS: tuple[str, ...] = (
    "smarthome_ring",
    "stec_guard_shoot",
    "parking_lot_bench",
    "other",
)

DEFAULT_LABEL_PRIORITY: dict[str, int] = {
    "external_gt": 3,
    "folder": 2,
    "unknown": 1,
}

_SMARTBENCH_RE = re.compile(r"(smartbench_\d+)", re.IGNORECASE)
_HASH_SUFFIX_RE = re.compile(r"_[0-9a-f]{8}$", re.IGNORECASE)
_GUARD_CLIP_DATE_RE = re.compile(r"clip_(\d{8})_\d{6}", re.IGNORECASE)
_PARKING_STEM_RE = re.compile(r"^\d+_\d{3}_[01]$")
_SUSPICIOUS_NORMAL_STEM_RE = re.compile(r"^\d+_\d{3}_0$")


def canonical_clip_stem(video_id: str, path: str = "") -> str:
    """Extract canonical clip stem across folder copies, stripping folder prefixes and 8-hex hashes."""
    vid = str(video_id or "").strip()
    pth = str(path or "").strip()
    if not vid and not pth:
        raise ValueError("video_id and path cannot both be empty")

    for candidate in (vid, pth):
        m = _SMARTBENCH_RE.search(candidate)
        if m:
            return m.group(1).lower()

    base = vid if vid else pth
    no_hash = _HASH_SUFFIX_RE.sub("", base)
    stem = no_hash.split("__")[-1].lstrip("_").strip().lower()
    if not stem:
        raise ValueError(f"Could not extract non-empty canonical stem from video_id={video_id!r}")
    return stem


def classify_source_domain(video_id: str, path: str = "", split: str = "") -> str:
    """Classify a Data_stec clip into its physical camera/dataset source domain."""
    combined = f"{video_id} {path} {split}".lower()
    if _SMARTBENCH_RE.search(combined) or "smarthome" in combined:
        return "smarthome_ring"
    if "security_guard" in combined or "security guard" in combined or _GUARD_CLIP_DATE_RE.search(combined):
        return "stec_guard_shoot"
    stem = canonical_clip_stem(video_id, path)
    if _PARKING_STEM_RE.match(stem):
        return "parking_lot_bench"
    return "other"


def extract_cv_group(video_id: str, path: str = "", split: str = "") -> str:
    """Assign a leak-free CV group ID so staged consecutive slices never span train and val folds."""
    domain = classify_source_domain(video_id, path, split)
    if domain == "stec_guard_shoot":
        combined = f"{video_id} {path}"
        m = _GUARD_CLIP_DATE_RE.search(combined)
        if m:
            return f"stec_guard_shoot_{m.group(1)}"
        return "stec_guard_shoot"
    return canonical_clip_stem(video_id, path)


def is_suspicious_normal_filename(video_id: str, path: str = "") -> bool:
    """Flag parking-lot benchmark clips ending in `_0` (normal tag) that appear inside anomaly folders."""
    stem = canonical_clip_stem(video_id, path)
    return bool(_SUSPICIOUS_NORMAL_STEM_RE.match(stem))


def deduplicate_datastec_records(
    records: Sequence[Mapping[str, Any]],
    label_source_priority: Mapping[str, int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate Data_stec records by canonical clip stem with deterministic priority tie-breaking.

    Higher-priority label sources (default: external_gt > folder > unknown) always win; ties
    break deterministically by sorted ``video_id`` so results never depend on input row order.
    """
    prio = dict(DEFAULT_LABEL_PRIORITY) if label_source_priority is None else dict(label_source_priority)
    by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        vid = str(rec.get("video_id") or "").strip()
        pth = str(rec.get("path") or "").strip()
        stem = canonical_clip_stem(vid, pth)
        item = dict(rec)
        item["canonical_stem"] = stem
        by_stem[stem].append(item)

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for stem in sorted(by_stem.keys()):
        group = by_stem[stem]
        group.sort(
            key=lambda r: (
                -int(prio.get(str(r.get("label_source") or "").strip().lower(), 0)),
                str(r.get("video_id") or ""),
            )
        )
        winner = group[0]
        kept.append(winner)
        win_ev = str(winner.get("event_type") or "")
        win_src = str(winner.get("label_source") or "")
        win_vid = str(winner.get("video_id") or "")
        for dup in group[1:]:
            dup_ev = str(dup.get("event_type") or "")
            dropped.append(
                {
                    "video_id": str(dup.get("video_id") or ""),
                    "canonical_stem": stem,
                    "dropped_event_type": dup_ev,
                    "dropped_label_source": str(dup.get("label_source") or ""),
                    "kept_video_id": win_vid,
                    "kept_event_type": win_ev,
                    "kept_label_source": win_src,
                    "label_conflict": bool(dup_ev and win_ev and dup_ev != win_ev),
                }
            )

    kept.sort(key=lambda r: str(r.get("video_id") or ""))
    dropped.sort(key=lambda r: (r["canonical_stem"], r["video_id"]))
    return kept, dropped
