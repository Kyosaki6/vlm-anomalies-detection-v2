# -*- coding: utf-8 -*-
"""Unit tests for vad/datasets/datastec_hygiene.py (CPU-only, offline)."""
from __future__ import annotations

import pytest

from vad.datasets.datastec_hygiene import (
    SOURCE_DOMAINS,
    canonical_clip_stem,
    classify_source_domain,
    deduplicate_datastec_records,
    extract_cv_group,
    is_suspicious_normal_filename,
)


def test_canonical_clip_stem_matches_cross_folder_duplicates():
    # SmartHome-Bench duplicate across Ăn trộm/ and SmartHome Bench LLM/
    assert (
        canonical_clip_stem("stec__n_tr_m__smartbench_0234_7eff5e62")
        == canonical_clip_stem("stec_SmartHome_Bench_LLM__smartbench_0234_2daa087d")
        == "smartbench_0234"
    )
    # Fallen_person/NGÃ vs NGÃ duplicate
    assert (
        canonical_clip_stem("stec_Fallen_person__NG___1_078_1_4f2b5892")
        == canonical_clip_stem("stec_NG___1_078_1_cda1d7a6")
        == "1_078_1"
    )
    # NGÃ vs TRỘM CẮP duplicate
    assert (
        canonical_clip_stem("stec_NG___2_071_1_e8aab42a")
        == canonical_clip_stem("stec_TR_M_C_P__2_071_1_65b4436c")
        == "2_071_1"
    )
    # Staged security guard clip
    assert (
        canonical_clip_stem("stec_Security_guard_smoking__clip_20260806_151046_217d6e03")
        == "clip_20260806_151046"
    )
    with pytest.raises(ValueError):
        canonical_clip_stem("   ")


def test_classify_source_domain_and_cv_groups():
    assert set(SOURCE_DOMAINS) == {"smarthome_ring", "stec_guard_shoot", "parking_lot_bench", "other"}
    assert classify_source_domain("stec__n_tr_m__smartbench_0234_7eff5e62") == "smarthome_ring"
    assert classify_source_domain("stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261") == "smarthome_ring"
    assert classify_source_domain("stec_Security_guard_smoking__clip_20260806_151046_217d6e03") == "stec_guard_shoot"
    assert classify_source_domain("stec__nh_nhau__1_069_1_1ffaa30b") == "parking_lot_bench"
    assert classify_source_domain("stec_custom_cam__weird_clip_12345678") == "other"

    # Consecutive 30s slices from the same 20260806 guard shoot share ONE CV group
    g1 = extract_cv_group("stec_Security_guard_smoking__clip_20260806_151046_217d6e03")
    g2 = extract_cv_group("stec_Security_guard_using_phone__clip_20260806_150656_1faf21d0")
    assert g1 == g2 == "stec_guard_shoot_20260806"

    # Distinct Ring clips have distinct CV groups keyed by canonical stem
    assert extract_cv_group("stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261") == "smartbench_0011"
    assert extract_cv_group("stec__n_tr_m__smartbench_0234_7eff5e62") == "smartbench_0234"


def test_is_suspicious_normal_filename_flags_zero_suffix_clips():
    assert is_suspicious_normal_filename("stec_TR_M_C_P__1_051_0_f592738e") is True
    assert is_suspicious_normal_filename("stec_TR_M_C_P__1_073_1_79d71009") is False
    assert is_suspicious_normal_filename("stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261") is False


def test_deduplicate_prefers_external_gt_and_flags_conflicts_deterministically():
    # Order 1: folder row appears BEFORE external_gt row
    rec_folder = {
        "video_id": "stec__n_tr_m__smartbench_0292_75d58ec2",
        "event_type": "Stealing",
        "label_source": "folder",
    }
    rec_ext = {
        "video_id": "stec_SmartHome_Bench_LLM__smartbench_0292_3d836d1c",
        "event_type": "Unauthorized_Access",
        "label_source": "external_gt",
    }
    # Same-priority folder conflict (Review Focus #1): deterministic tie-break regardless of order
    rec_f1 = {"video_id": "stec_NG___2_071_1_e8aab42a", "event_type": "Fallen_Person", "label_source": "folder"}
    rec_f2 = {"video_id": "stec_TR_M_C_P__2_071_1_65b4436c", "event_type": "Stealing", "label_source": "folder"}

    kept_a, dropped_a = deduplicate_datastec_records([rec_folder, rec_ext, rec_f2, rec_f1])
    kept_b, dropped_b = deduplicate_datastec_records([rec_ext, rec_folder, rec_f1, rec_f2])

    assert [r["video_id"] for r in kept_a] == [r["video_id"] for r in kept_b]
    kept_by_stem = {r["canonical_stem"]: r for r in kept_a}
    assert kept_by_stem["smartbench_0292"]["event_type"] == "Unauthorized_Access"
    assert kept_by_stem["smartbench_0292"]["label_source"] == "external_gt"
    assert kept_by_stem["2_071_1"]["video_id"] == "stec_NG___2_071_1_e8aab42a"

    assert len(dropped_a) == 2
    assert all(d["label_conflict"] is True for d in dropped_a)
