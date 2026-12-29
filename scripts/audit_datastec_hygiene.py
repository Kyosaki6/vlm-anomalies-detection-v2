# -*- coding: utf-8 -*-
"""Audit Data_stec manifest or committed results for duplicates, label conflicts, and domain shortcuts.

Supports two modes:
  - ``--manifest manifests/datastec_videos.csv`` (full manifest on GB10 / workstation with Data_stec)
  - ``--from-results`` (offline mode using committed ``results/datastec_vlm_preds_labelled.jsonl`` +
    ``results/datastec_smarthome_gt_audit.csv`` + ``results/datastec_smarthome_gt_labels.csv``)

Usage:
    python scripts/audit_datastec_hygiene.py --from-results \
        --out-json results/datastec_hygiene_audit.json \
        --out-dupes results/datastec_hygiene_duplicates.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.datasets.datastec_hygiene import (  # noqa: E402
    classify_source_domain,
    deduplicate_datastec_records,
    extract_cv_group,
    is_suspicious_normal_filename,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "manifests" / "datastec_videos.csv"
DEFAULT_EXTERNAL_LABELS = ROOT / "results" / "datastec_smarthome_gt_labels.csv"
DEFAULT_LABELLED_JSONL = ROOT / "results" / "datastec_vlm_preds_labelled.jsonl"
DEFAULT_SMARTHOME_AUDIT = ROOT / "results" / "datastec_smarthome_gt_audit.csv"
DEFAULT_OUT_JSON = ROOT / "results" / "datastec_hygiene_audit.json"
DEFAULT_OUT_DUPES = ROOT / "results" / "datastec_hygiene_duplicates.csv"


def _infer_event_from_video_id_prefix(video_id: str, *, strict_guard_policy: bool = True) -> tuple[str, str]:
    """Infer (split_label, event_type) from a sanitized Data_stec video_id in offline --from-results mode."""
    prefix = video_id.split("__")[0]
    if prefix == "stec":
        parts = video_id.split("__")
        sub = parts[1] if len(parts) > 1 else ""
        if sub == "n_tr_m":
            return "Ăn trộm", "Stealing"
        if sub == "nh_nhau":
            return "Đánh nhau", "Fighting"
        return sub or "unknown", "Unknown"
    if prefix == "stec_TR_M_C_P":
        return "TRỘM CẮP", "Stealing"
    if prefix == "stec_Fallen_person":
        return "Fallen_person", "Fallen_Person"
    if prefix == "stec_NG":
        return "NGÃ/NGỦ", "Fallen_Person"
    if prefix == "stec_NH_Y":
        return "NHẢY", "Unauthorized_Access"
    if prefix.startswith("stec_Security_guard_"):
        folder = prefix[len("stec_") :]
        low = folder.lower()
        if "phone" in low or "absent" in low or "leaving" in low:
            return folder, "Sleeping_On_Duty"
        if strict_guard_policy and any(tok in low for tok in ("smoking", "unprofessional", "posture", "motorbike", "sitting")):
            return folder, "Guard_Policy_Violation"
        return folder, "Normal"
    if prefix == "stec_SmartHome_Bench_LLM":
        return "SmartHome Bench LLM", "Unknown"
    return prefix, "Unknown"


def _load_external_labels_fast(path: Path | None) -> dict[str, str]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vid = (row.get("video_id") or "").strip()
            ev = (row.get("event_type") or "").strip()
            if vid and ev:
                out[vid] = ev
    return out


def load_records_from_results(
    labelled_jsonl: Path = DEFAULT_LABELLED_JSONL,
    smarthome_audit_csv: Path = DEFAULT_SMARTHOME_AUDIT,
    external_labels_csv: Path | None = DEFAULT_EXTERNAL_LABELS,
    *,
    strict_guard_policy: bool = True,
) -> list[dict[str, Any]]:
    """Reconstruct the full 547-video Data_stec record list offline from committed results/ files."""
    ext = _load_external_labels_fast(external_labels_csv)
    records: list[dict[str, Any]] = []

    if not labelled_jsonl.is_file():
        raise FileNotFoundError(f"Labelled JSONL not found: {labelled_jsonl}")
    with open(labelled_jsonl, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            vid = str(d["video_id"]).strip()
            split, ev = _infer_event_from_video_id_prefix(vid, strict_guard_policy=strict_guard_policy)
            if vid in ext:
                records.append({"video_id": vid, "split": split, "event_type": ext[vid], "label_source": "external_gt"})
            else:
                src = "unknown" if ev == "Unknown" else "folder"
                records.append({"video_id": vid, "split": split, "event_type": ev, "label_source": src})

    if not smarthome_audit_csv.is_file():
        raise FileNotFoundError(f"SmartHome audit CSV not found: {smarthome_audit_csv}")
    with open(smarthome_audit_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vid = str(row["video_id"]).strip()
            if vid in ext:
                records.append(
                    {
                        "video_id": vid,
                        "split": "SmartHome Bench LLM",
                        "event_type": ext[vid],
                        "label_source": "external_gt",
                    }
                )
            else:
                records.append(
                    {
                        "video_id": vid,
                        "split": "SmartHome Bench LLM",
                        "event_type": "Unknown",
                        "label_source": "unknown",
                    }
                )
    return records


def load_records_from_manifest(
    manifest_csv: Path,
    external_labels_csv: Path | None = DEFAULT_EXTERNAL_LABELS,
    *,
    strict_guard_policy: bool = True,
) -> list[dict[str, Any]]:
    """Load Data_stec records directly from manifests/datastec_videos.csv."""
    from scripts.eval_datastec import load_external_labels, map_datastec_folder_to_event

    if not manifest_csv.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")
    ext = load_external_labels(external_labels_csv) if (external_labels_csv and external_labels_csv.is_file()) else {}
    records: list[dict[str, Any]] = []
    with open(manifest_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            vid = str(r["video_id"]).strip()
            pth = str(r.get("path") or "").strip()
            raw_folder = str(r.get("split") or pth).strip()
            if vid in ext:
                ev = ext[vid]
                src = "external_gt"
            else:
                ev, _ = map_datastec_folder_to_event(raw_folder, strict_guard_policy=strict_guard_policy)
                src = "unknown" if ev == "Unknown" else "folder"
            records.append(
                {
                    "video_id": vid,
                    "path": pth,
                    "split": raw_folder,
                    "event_type": ev,
                    "label_source": src,
                }
            )
    return records


def audit_datastec_hygiene(
    records: Sequence[Mapping[str, Any]],
    *,
    source_mode: str = "records",
    caveats: Sequence[str] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full duplicate, label-conflict, source-domain, CV-group, and suspicious-filename audit."""
    kept, dropped = deduplicate_datastec_records(records)
    domain_counts: Counter[str] = Counter()
    event_counts_dedup: Counter[str] = Counter()
    cv_group_sizes: Counter[str] = Counter()
    class_to_groups: dict[str, set[str]] = defaultdict(set)
    suspicious_zero: list[str] = []

    for r in kept:
        vid = str(r["video_id"])
        pth = str(r.get("path") or "")
        spl = str(r.get("split") or "")
        ev = str(r.get("event_type") or "Unknown")
        dom = classify_source_domain(vid, pth, spl)
        grp = extract_cv_group(vid, pth, spl)
        domain_counts[dom] += 1
        event_counts_dedup[ev] += 1
        cv_group_sizes[grp] += 1
        class_to_groups[ev].add(grp)
        if ev not in ("Normal", "Unknown") and is_suspicious_normal_filename(vid, pth):
            suspicious_zero.append(vid)

    multi_clip_groups = {g: c for g, c in sorted(cv_group_sizes.items()) if c > 1}
    single_group_classes = sorted(ev for ev, gs in class_to_groups.items() if ev != "Unknown" and len(gs) <= 1)
    n_conflicts = sum(1 for d in dropped if d["label_conflict"])

    summary = {
        "source_mode": str(source_mode),
        "caveats": list(caveats),
        "n_total_records": len(records),
        "n_unique_stems": len(kept),
        "n_duplicates": len(dropped),
        "n_label_conflicts": n_conflicts,
        "domain_counts": dict(sorted(domain_counts.items())),
        "dedup_event_counts": dict(sorted(event_counts_dedup.items())),
        "multi_clip_cv_groups": multi_clip_groups,
        "single_group_classes": single_group_classes,
        "suspicious_normal_filenames": sorted(suspicious_zero),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return summary, dropped


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def _write_csv_atomic(path: Path, fieldnames: list[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--from-results", action="store_true", help="Audit offline from committed results/ files")
    p.add_argument("--external-labels", default=str(DEFAULT_EXTERNAL_LABELS))
    p.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    p.add_argument("--out-dupes", default=str(DEFAULT_OUT_DUPES))
    p.add_argument("--assert-clean", action="store_true", help="Exit 1 if any duplicates or label conflicts exist")
    args = p.parse_args(argv)

    ext_path = Path(args.external_labels) if args.external_labels else None
    if args.from_results:
        records = load_records_from_results(external_labels_csv=ext_path)
        source_mode = "from_results"
        caveats = [
            "Offline --from-results reconstructs folder labels from sanitized video_id prefixes; "
            "NGÃ and NGỦ both sanitize to stec_NG (17 clips mapped to Fallen_Person, hiding 1 NGÃ/NGỦ conflict), "
            "and 1 unreadable corrupt MP4 (smartbench_0136) is absent from labelled/audit JSONL/CSV (547 vs 548 manifest rows)."
        ]
    else:
        records = load_records_from_manifest(Path(args.manifest), external_labels_csv=ext_path)
        source_mode = "manifest"
        caveats = []

    summary, dupes = audit_datastec_hygiene(records, source_mode=source_mode, caveats=caveats)
    _write_json_atomic(Path(args.out_json), summary)
    _write_csv_atomic(
        Path(args.out_dupes),
        [
            "video_id",
            "canonical_stem",
            "dropped_event_type",
            "dropped_label_source",
            "kept_video_id",
            "kept_event_type",
            "kept_label_source",
            "label_conflict",
        ],
        dupes,
    )
    print(
        f"Data_stec hygiene audit: total={summary['n_total_records']} unique={summary['n_unique_stems']} "
        f"duplicates={summary['n_duplicates']} conflicts={summary['n_label_conflicts']} "
        f"suspicious_0={len(summary['suspicious_normal_filenames'])} -> {args.out_json}"
    )
    if args.assert_clean and (summary["n_duplicates"] > 0 or summary["n_label_conflicts"] > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
