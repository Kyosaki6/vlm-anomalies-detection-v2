# -*- coding: utf-8 -*-
"""Map official SmartHome-Bench human annotations onto Data_stec Unknown clips.

The 406 clips in ``Data_stec/SmartHome Bench LLM`` originate from the public CVPR
SmartHome-Bench dataset (``Xinyi-0724/SmartHome-Bench-LLM`` / ``violetcliff/SmartHome-Bench``,
``Videos/Video_Annotation.csv``). This script deterministically maps those human-verified
annotations to canonical S-TEC E-S-O-A-C classes for ``scripts/eval_datastec.py --external-labels``
and emits a full per-video audit CSV documenting every mapped and out-of-scope clip.

Usage:
    python scripts/map_smarthome_bench_labels.py \
        --annotations data/smarthome_bench_annotations.csv \
        --source results/datastec_unknown_triage.csv \
        --out-labels results/datastec_smarthome_gt_labels.csv \
        --out-audit results/datastec_smarthome_gt_audit.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_datastec import STEC_CLASS_PROMPTS, map_datastec_folder_to_event  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = ROOT / "data" / "smarthome_bench_annotations.csv"
DEFAULT_SOURCE = ROOT / "results" / "datastec_unknown_triage.csv"
DEFAULT_OUT_LABELS = ROOT / "results" / "datastec_smarthome_gt_labels.csv"
DEFAULT_OUT_AUDIT = ROOT / "results" / "datastec_smarthome_gt_audit.csv"

SMARTBENCH_ID_RE = re.compile(r"(smartbench_\d+)", re.IGNORECASE)

_FIRE_CUES = (
    "caught fire",
    "fire breaks out",
    "flames and thick smoke",
    "possible fire",
)

_FALL_CUES = (
    "slips and falls",
    "accidentally falls",
    "fall to the ground",
    "knocked her down",
    "knocked down",
)

_UNAUTH_ACCESS_CUES = (
    "attempted to break in",
    "stealthily enters a yard",
    "damaging the door with tools",
    "lurking suspiciously",
    "pry open a window",
    "removing the window screens",
    "peering through the window",
    "open the garage door",
    "open the fence gate",
    "enters the yard after opening the gate",
    "picking up a window screen",
    "observing the situation inside the house through the window",
)

_STEALING_CUES = (
    "theft",
    "steal",
    "stole",
    "attempting to enter a car",
    "rummaging",
    "took items without permission",
    "taken a package",
    "opened the package",
    "took the package",
    "open a vehicle",
    "opened a vehicle",
    "open the car door",
    "pry off the vehicle",
    "disassembling the front bumper",
    "cut the lock of a bicycle",
    "cut a bicycle lock",
    "loaded the wood",
    "leave with a rack",
    "take items from the mailbox",
    "smashed the car window",
)


def extract_smartbench_id(video_id_or_path: str) -> str | None:
    """Extract canonical ``smartbench_XXXX`` ID from a Data_stec video_id or path."""
    m = SMARTBENCH_ID_RE.search(str(video_id_or_path or ""))
    return m.group(1).lower() if m else None


def map_smarthome_annotation_to_stec(
    category: str,
    anomaly_tag: str,
    reasoning: str,
    *,
    normal_scope: str = "all",
) -> tuple[str | None, str]:
    """Deterministically map one SmartHome-Bench human annotation to (S-TEC class | None, reason).

    Returns ``(None, reason)`` for out-of-scope SmartHome-Bench incidents (wildlife, escaped pets,
    unsupervised kids, weather/pranks/costumes) so they are cleanly excluded rather than mislabeled.
    """
    if normal_scope not in ("all", "security"):
        raise ValueError(f"normal_scope must be 'all' or 'security', got {normal_scope!r}")

    cat = str(category or "").strip()
    tag = str(anomaly_tag or "").strip()
    reas = str(reasoning or "").strip().lower()

    if tag.lower() == "normal":
        if normal_scope == "security" and "security" not in cat.lower():
            return None, "out_of_scope_non_security_normal"
        return "Normal", "gt_normal"

    if "wildlife" in cat.lower():
        return None, "out_of_scope_wildlife"

    if "security" not in cat.lower():
        slug = re.sub(r"[^a-z0-9]+", "_", cat.lower()).strip("_") or "other"
        return None, f"out_of_scope_{slug}"

    if any(cue in reas for cue in _FIRE_CUES):
        return "Fire_Leak_Damage", "gt_security_fire"
    if any(cue in reas for cue in _FALL_CUES):
        return "Fallen_Person", "gt_security_fall"
    if any(cue in reas for cue in _UNAUTH_ACCESS_CUES):
        return "Unauthorized_Access", "gt_security_unauthorized_access"
    if any(cue in reas for cue in _STEALING_CUES):
        return "Stealing", "gt_security_stealing"

    return None, "out_of_scope_security_misc"


def _write_csv_atomic(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def generate_smarthome_labels(
    annotations_csv: str | Path,
    source_csv: str | Path,
    out_labels_csv: str | Path,
    out_audit_csv: str | Path | None = None,
    *,
    normal_scope: str = "all",
    only_unknown_folder: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    """Build verified S-TEC external-labels CSV and audit CSV from SmartHome-Bench annotations."""
    ann_path = Path(annotations_csv)
    src_path = Path(source_csv)
    if not ann_path.is_file():
        raise FileNotFoundError(f"SmartHome-Bench annotations CSV not found: {ann_path}")
    if not src_path.is_file():
        raise FileNotFoundError(f"Source video list CSV not found: {src_path}")

    by_id: dict[str, dict[str, str]] = {}
    with open(ann_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"Title", "Category", "Anomaly Tag", "Reasoning behind Normality/Anomalies"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Annotations CSV missing columns {sorted(missing)}: {ann_path}")
        for row in reader:
            sid = extract_smartbench_id(row.get("Title", ""))
            if sid:
                by_id[sid] = row

    with open(src_path, newline="", encoding="utf-8-sig") as f:
        src_rows = list(csv.DictReader(f))

    valid_stec = set(STEC_CLASS_PROMPTS.keys())
    label_rows: list[dict[str, str]] = []
    audit_rows: list[dict[str, str]] = []
    class_counts: Counter[str] = Counter()
    excluded_reasons: Counter[str] = Counter()
    unmatched: list[str] = []
    seen_vids: set[str] = set()
    total_considered = 0

    for row in src_rows:
        vid = (row.get("video_id") or "").strip()
        if not vid or vid in seen_vids:
            continue
        # If reading a full Data_stec manifest, restrict to Unknown-folder rows unless disabled
        if only_unknown_folder and "split" in row:
            ev, _ = map_datastec_folder_to_event(row.get("split") or row.get("path", ""))
            if ev != "Unknown":
                continue

        sid = extract_smartbench_id(vid) or extract_smartbench_id(row.get("path", ""))
        if sid is None:
            continue
        seen_vids.add(vid)
        total_considered += 1

        ann = by_id.get(sid)
        if ann is None:
            unmatched.append(vid)
            continue

        cat = (ann.get("Category") or "").strip()
        tag = (ann.get("Anomaly Tag") or "").strip()
        reas = (ann.get("Reasoning behind Normality/Anomalies") or "").strip()
        mapped_cls, reason = map_smarthome_annotation_to_stec(
            cat, tag, reas, normal_scope=normal_scope
        )
        if mapped_cls is not None:
            if mapped_cls not in valid_stec:
                raise ValueError(f"Mapped class {mapped_cls!r} is not in STEC_CLASS_PROMPTS")
            label_rows.append({"video_id": vid, "event_type": mapped_cls})
            class_counts[mapped_cls] += 1
        else:
            excluded_reasons[reason] += 1

        audit_rows.append({
            "video_id": vid,
            "smartbench_id": sid,
            "gt_category": cat,
            "gt_anomaly_tag": tag,
            "mapped_event_type": mapped_cls or "Out_Of_Scope",
            "mapping_reason": reason,
            "vlm_pred_event_type": (row.get("event_type") or "").strip(),
            "gt_reasoning": reas,
        })

    if strict and unmatched:
        raise ValueError(f"{len(unmatched)} SmartHome-Bench videos unmatched in {ann_path}: {unmatched[:5]}")

    label_rows.sort(key=lambda r: r["video_id"])
    audit_rows.sort(key=lambda r: r["video_id"])

    _write_csv_atomic(Path(out_labels_csv), ["video_id", "event_type"], label_rows)
    if out_audit_csv is not None:
        _write_csv_atomic(
            Path(out_audit_csv),
            [
                "video_id",
                "smartbench_id",
                "gt_category",
                "gt_anomaly_tag",
                "mapped_event_type",
                "mapping_reason",
                "vlm_pred_event_type",
                "gt_reasoning",
            ],
            audit_rows,
        )

    return {
        "total_source_videos": total_considered,
        "matched_annotations": total_considered - len(unmatched),
        "unmatched": len(unmatched),
        "mapped_stec_count": len(label_rows),
        "excluded_out_of_scope": sum(excluded_reasons.values()),
        "class_counts": dict(sorted(class_counts.items())),
        "excluded_reasons": dict(sorted(excluded_reasons.items())),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS))
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    p.add_argument("--out-labels", default=str(DEFAULT_OUT_LABELS))
    p.add_argument("--out-audit", default=str(DEFAULT_OUT_AUDIT))
    p.add_argument("--normal-scope", choices=("all", "security"), default="all")
    p.add_argument("--include-all-folders", action="store_true")
    p.add_argument("--allow-unmatched", action="store_true")
    args = p.parse_args(argv)

    summary = generate_smarthome_labels(
        annotations_csv=args.annotations,
        source_csv=args.source,
        out_labels_csv=args.out_labels,
        out_audit_csv=args.out_audit,
        normal_scope=args.normal_scope,
        only_unknown_folder=not args.include_all_folders,
        strict=not args.allow_unmatched,
    )
    print(
        f"SmartHome-Bench GT mapping: matched={summary['matched_annotations']}/{summary['total_source_videos']} "
        f"(unmatched={summary['unmatched']}) | mapped_stec={summary['mapped_stec_count']} | "
        f"out_of_scope={summary['excluded_out_of_scope']}"
    )
    print(f"  class_counts: {summary['class_counts']}")
    print(f"  excluded_reasons: {summary['excluded_reasons']}")
    print(f"  wrote: {args.out_labels} and {args.out_audit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
