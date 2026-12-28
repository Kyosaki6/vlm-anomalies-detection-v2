# -*- coding: utf-8 -*-
"""Unit tests for scripts/map_smarthome_bench_labels.py (CPU-only, offline)."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.eval_datastec import load_external_labels
from scripts.map_smarthome_bench_labels import (
    extract_smartbench_id,
    generate_smarthome_labels,
    map_smarthome_annotation_to_stec,
)


def test_extract_smartbench_id_parses_datastec_and_raw_ids():
    assert extract_smartbench_id("stec_SmartHome_Bench_LLM__smartbench_0238_7d64f663") == "smartbench_0238"
    assert extract_smartbench_id("smartbench_0048.mp4") == "smartbench_0048"
    assert extract_smartbench_id("stec_NG___clip_01_abcd1234") is None


def test_map_smarthome_annotation_to_stec_all_canonical_and_out_of_scope_cases():
    # 1. Official Normal -> Normal (regardless of household category)
    assert map_smarthome_annotation_to_stec("Security", "Normal", "Normal walking") == ("Normal", "gt_normal")
    assert map_smarthome_annotation_to_stec("Pet Monitoring", "Normal", "Dog on couch") == ("Normal", "gt_normal")

    # 2. Wildlife / Pet / Kid anomalies -> Out of scope (None) so they stay excluded, not mislabeled
    cls, reason = map_smarthome_annotation_to_stec("Wildlife", "Abnormal", "A black bear appeared in the yard.")
    assert cls is None and "wildlife" in reason
    cls, reason = map_smarthome_annotation_to_stec("Security, Wildlife", "Abnormal", "A bear climbed the fence.")
    assert cls is None and "wildlife" in reason
    cls, reason = map_smarthome_annotation_to_stec("Pet Monitoring", "Abnormal", "A dog escaped outside.")
    assert cls is None and "pet_monitoring" in reason
    cls, reason = map_smarthome_annotation_to_stec("Kid Monitoring", "Abnormal", "Child alone at front door.")
    assert cls is None and "kid_monitoring" in reason

    # 3. Canonical S-TEC Security incident classes
    assert map_smarthome_annotation_to_stec(
        "Security", "Abnormal", "The wooden fence caught fire and a man used a hose."
    )[0] == "Fire_Leak_Damage"
    assert map_smarthome_annotation_to_stec(
        "Security", "Vague Abnormal", "A man exercising on a treadmill accidentally falls."
    )[0] == "Fallen_Person"
    assert map_smarthome_annotation_to_stec(
        "Security", "Abnormal", "In the video, a man stealthily enters a yard and flees after alarm."
    )[0] == "Unauthorized_Access"
    assert map_smarthome_annotation_to_stec(
        "Security", "Abnormal", "Someone surreptitiously removing the window screens."
    )[0] == "Unauthorized_Access"
    assert map_smarthome_annotation_to_stec(
        "Security", "Abnormal", "Someone smashed the car window in preparation for theft."
    )[0] == "Stealing"
    assert map_smarthome_annotation_to_stec(
        "Security", "Abnormal", "A woman takes a package from the doorstep without permission, indicating theft."
    )[0] == "Stealing"

    # 4. Ambiguous/prank/weather Security clips -> Out of scope (None)
    cls, reason = map_smarthome_annotation_to_stec(
        "Security", "Vague Abnormal", "A woman was hit by falling snow from the roof."
    )
    assert cls is None and reason == "out_of_scope_security_misc"

    # 5. Optional normal_scope="security" excludes non-Security Normal clips
    cls, reason = map_smarthome_annotation_to_stec(
        "Pet Monitoring", "Normal", "Dog resting calmly", normal_scope="security"
    )
    assert cls is None and reason == "out_of_scope_non_security_normal"


def test_generate_smarthome_labels_end_to_end_and_compatible_with_load_external_labels(tmp_path: Path):
    ann_csv = tmp_path / "Video_Annotation.csv"
    with open(ann_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["Title", "Category", "Anomaly Tag", "Video Description", "Reasoning behind Normality/Anomalies"],
        )
        w.writeheader()
        w.writerows([
            {
                "Title": "smartbench_0011",
                "Category": "Security",
                "Anomaly Tag": "Normal",
                "Video Description": "Woman on porch",
                "Reasoning behind Normality/Anomalies": "Normal everyday routine.",
            },
            {
                "Title": "smartbench_0238",
                "Category": "Wildlife",
                "Anomaly Tag": "Abnormal",
                "Video Description": "Praying mantis on wall",
                "Reasoning behind Normality/Anomalies": "A praying mantis appears at entrance.",
            },
            {
                "Title": "smartbench_0440",
                "Category": "Security",
                "Anomaly Tag": "Abnormal",
                "Video Description": "Man climbs fence into yard",
                "Reasoning behind Normality/Anomalies": "In the video, a man stealthily enters a yard and flees.",
            },
            {
                "Title": "smartbench_0420",
                "Category": "Security",
                "Anomaly Tag": "Abnormal",
                "Video Description": "Person taking items",
                "Reasoning behind Normality/Anomalies": "Someone took items without permission, indicating theft.",
            },
            {
                "Title": "smartbench_0546",
                "Category": "Security",
                "Anomaly Tag": "Abnormal",
                "Video Description": "Fire at house entrance",
                "Reasoning behind Normality/Anomalies": "In the video, a fire breaks out at the entrance of a house.",
            },
        ])

    source_csv = tmp_path / "triage.csv"
    with open(source_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "event_type", "confidence", "caption"])
        w.writeheader()
        w.writerows([
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0011_aaaa", "event_type": "Normal", "confidence": "0.98", "caption": "ok"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0238_bbbb", "event_type": "Unauthorized_Access", "confidence": "0.97", "caption": "hallucinated"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0440_cccc", "event_type": "Unauthorized_Access", "confidence": "0.97", "caption": "climb"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0420_dddd", "event_type": "Normal", "confidence": "0.98", "caption": "missed theft"},
            {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0546_eeee", "event_type": "Normal", "confidence": "0.98", "caption": "missed fire"},
        ])

    out_labels = tmp_path / "gt_labels.csv"
    out_audit = tmp_path / "gt_audit.csv"
    summary = generate_smarthome_labels(
        annotations_csv=ann_csv,
        source_csv=source_csv,
        out_labels_csv=out_labels,
        out_audit_csv=out_audit,
    )

    assert summary["total_source_videos"] == 5
    assert summary["matched_annotations"] == 5
    assert summary["unmatched"] == 0
    assert summary["mapped_stec_count"] == 4
    assert summary["excluded_out_of_scope"] == 1
    assert summary["class_counts"] == {
        "Fire_Leak_Damage": 1,
        "Normal": 1,
        "Stealing": 1,
        "Unauthorized_Access": 1,
    }

    # Must load cleanly via eval_datastec.load_external_labels without errors
    loaded = load_external_labels(out_labels)
    assert loaded == {
        "stec_SmartHome_Bench_LLM__smartbench_0011_aaaa": "Normal",
        "stec_SmartHome_Bench_LLM__smartbench_0440_cccc": "Unauthorized_Access",
        "stec_SmartHome_Bench_LLM__smartbench_0420_dddd": "Stealing",
        "stec_SmartHome_Bench_LLM__smartbench_0546_eeee": "Fire_Leak_Damage",
    }
    assert "stec_SmartHome_Bench_LLM__smartbench_0238_bbbb" not in loaded

    # Audit CSV must retain all 5 rows including the excluded wildlife clip
    with open(out_audit, newline="", encoding="utf-8") as f:
        audit_rows = list(csv.DictReader(f))
    assert len(audit_rows) == 5
    by_sid = {r["smartbench_id"]: r for r in audit_rows}
    assert by_sid["smartbench_0238"]["mapped_event_type"] == "Out_Of_Scope"
    assert by_sid["smartbench_0238"]["vlm_pred_event_type"] == "Unauthorized_Access"


def test_generate_smarthome_labels_rejects_unmatched_strict(tmp_path: Path):
    ann_csv = tmp_path / "ann.csv"
    ann_csv.write_text("Title,Category,Anomaly Tag,Video Description,Reasoning behind Normality/Anomalies\n", encoding="utf-8")
    src_csv = tmp_path / "src.csv"
    src_csv.write_text("video_id\nstec_SmartHome_Bench_LLM__smartbench_9999_xxxx\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unmatched"):
        generate_smarthome_labels(ann_csv, src_csv, tmp_path / "out.csv", strict=True)
