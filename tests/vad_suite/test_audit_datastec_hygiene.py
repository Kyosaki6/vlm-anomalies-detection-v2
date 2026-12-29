# -*- coding: utf-8 -*-
"""Unit tests for scripts/audit_datastec_hygiene.py (CPU-only, offline)."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.audit_datastec_hygiene import audit_datastec_hygiene, main


def test_audit_datastec_hygiene_detects_duplicates_conflicts_and_suspicious_filenames():
    records = [
        {
            "video_id": "stec__n_tr_m__smartbench_0292_75d58ec2",
            "split": "Ăn trộm",
            "event_type": "Stealing",
            "label_source": "folder",
        },
        {
            "video_id": "stec_SmartHome_Bench_LLM__smartbench_0292_3d836d1c",
            "split": "SmartHome Bench LLM",
            "event_type": "Unauthorized_Access",
            "label_source": "external_gt",
        },
        {
            "video_id": "stec_TR_M_C_P__1_051_0_f592738e",
            "split": "TRỘM CẮP",
            "event_type": "Stealing",
            "label_source": "folder",
        },
        {
            "video_id": "stec_Security_guard_smoking__clip_20260806_151046_217d6e03",
            "split": "Security_guard_smoking",
            "event_type": "Guard_Policy_Violation",
            "label_source": "folder",
        },
    ]
    summary, dupes = audit_datastec_hygiene(records)
    assert summary["n_total_records"] == 4
    assert summary["n_unique_stems"] == 3
    assert summary["n_duplicates"] == 1
    assert summary["n_label_conflicts"] == 1
    assert summary["suspicious_normal_filenames"] == ["stec_TR_M_C_P__1_051_0_f592738e"]
    assert summary["domain_counts"]["smarthome_ring"] == 1
    assert len(dupes) == 1


def test_audit_cli_from_results_on_real_committed_files_and_assert_clean_fails(tmp_path: Path):
    out_json = tmp_path / "hygiene.json"
    out_dupes = tmp_path / "dupes.csv"
    rc = main(["--from-results", "--out-json", str(out_json), "--out-dupes", str(out_dupes)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["source_mode"] == "from_results"
    assert len(data["caveats"]) >= 1
    assert data["n_total_records"] == 547
    assert data["n_unique_stems"] == 505
    assert data["n_duplicates"] == 42
    assert data["n_label_conflicts"] >= 10
    assert len(data["suspicious_normal_filenames"]) == 3
    # --assert-clean returns non-zero when duplicates exist
    rc_strict = main(["--from-results", "--out-json", str(out_json), "--out-dupes", str(out_dupes), "--assert-clean"])
    assert rc_strict == 1
