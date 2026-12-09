# -*- coding: utf-8 -*-
"""Unit tests for vad/graph/graphrag.py and configs/graphrag_sop.yaml (CPU-only)."""
from __future__ import annotations

from pathlib import Path

import pytest

from vad.graph.graphrag import (
    ESOACInput,
    SurveillanceGraphRAG,
    compute_esoac_risk,
    load_graphrag_config,
)
from vad.rag.store import PastEventMatch, PastEventRecord
from vad.types import EventType

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_100_percent_sop_coverage_all_events():
    grag = SurveillanceGraphRAG()
    assert grag.verify_sop_coverage() == []

    # All 13 UCF-Crime anomaly EventTypes + Unknown must exist in GraphRAG
    for ev in EventType:
        if ev == EventType.NORMAL:
            continue
        assert ("event", ev.value) in grag.graph, f"Missing EventType node for {ev.value}"


def test_graphrag_rejects_test_split_leakage():
    grag = SurveillanceGraphRAG()
    rec = PastEventRecord("Abuse028_x264_p0", "Abuse028_x264", "Abuse", 5.0, 11.0, 0.91, 0)
    with pytest.raises(ValueError, match="leakage"):
        grag.add_past_events([rec], forbidden_video_ids={"Abuse028_x264"})

    # Clean train_kb record succeeds and passes zero-leakage assertion
    clean_rec = PastEventRecord("Abuse001_x264_p0", "Abuse001_x264", "Abuse", 2.0, 8.0, 0.88, 0)
    assert grag.add_past_events([clean_rec], forbidden_video_ids={"Abuse028_x264"}) == 1
    grag.assert_no_test_leakage({"Abuse028_x264"})


def test_deterministic_2hop_context_packet_and_escalation():
    grag = SurveillanceGraphRAG()
    r1 = PastEventRecord(
        "Shoplifting001_p0", "Shoplifting001", "Shoplifting", 10.0, 16.0, 0.85, 0,
        caption_en="Customer conceals bottle inside jacket",
        caption_vi="Khách hàng giấu chai hàng vào áo khoác",
    )
    r2 = PastEventRecord(
        "Fighting002_p0", "Fighting002", "Fighting", 20.0, 26.0, 0.78, 1,
        caption_en="Two subjects exchange punches near exit",
        caption_vi="Hai đối tượng xô xát gần lối ra",
    )
    grag.add_past_events([r1, r2])

    matches = [
        PastEventMatch(record=r1, similarity=0.89),
        PastEventMatch(record=r2, similarity=0.61),
    ]
    esoac_in = ESOACInput(
        environment_time="late_night",
        environment_lighting="low_light_rain_severe",
        space_zone="restricted_zone",
        space_security="security_zone",
        object_type="dangerous_person",
        object_status="fire_weapon_self_harm",
        action_trajectory="dangerous_execution",
    )
    p1 = grag.build_context_packet(matches, zone="school_gate", hour=23, esoac_input=esoac_in)
    p2 = grag.build_context_packet(matches, zone="school_gate", hour=23, esoac_input=esoac_in)
    assert p1 == p2  # strictly deterministic
    assert p1.top_event_types[0] == "Shoplifting"
    assert len(p1.visual_cues) >= 3
    assert any(c["normal_activity"] == "Normal_Shopping" for c in p1.confused_with_checks)
    assert p1.time_band == "late_night"
    assert p1.severity == "high"  # low + school_gate(+1) + late_night(+1) = high
    assert p1.esoac is not None and p1.esoac.alert_tier == "Red Alert"
    assert p1.esoac.total_score == 94

    prompt_txt = p1.to_prompt_text()
    assert "Shoplifting001_p0" in prompt_txt
    assert "Normal_Shopping" in prompt_txt
    assert "Red Alert" in prompt_txt


def test_esoac_risk_tiers_yellow_orange_red():
    rubric = load_graphrag_config()["esoac_rubric"]

    yellow = compute_esoac_risk(
        ESOACInput("day", "bright_good", "open_space", "general_access",
                   "general_personnel", "minor_anomaly", "anomaly_signs"),
        rubric,
    )
    assert yellow.total_score == 31
    assert yellow.alert_tier == "Yellow Alert"

    orange = compute_esoac_risk(
        ESOACInput("night", "indoor_general", "general_work_area", "access_controlled",
                   "anomalous_person", "theft_unauthorized_removal", "suspicious_in_progress"),
        rubric,
    )
    assert orange.total_score == 63
    assert orange.alert_tier == "Orange Alert"

    red = compute_esoac_risk(
        ESOACInput("late_night", "severe_visibility_restriction", "hazardous_facility", "critical_core_facility",
                   "internal_facility_hazard", "fire_weapon_self_harm", "dangerous_execution"),
        rubric,
    )
    assert red.total_score == 100
    assert red.alert_tier == "Red Alert"

    with pytest.raises(ValueError, match="Unknown E-S-O-A-C key"):
        compute_esoac_risk(ESOACInput(environment_time="midnight_invalid"), rubric)


def test_load_stec_navi_excel_if_present():
    xlsx = REPO_ROOT / "data" / "STEC_NAVI_ESOAC_EN.xlsx"
    if not xlsx.is_file():
        pytest.skip("STEC_NAVI_ESOAC_EN.xlsx not present")
    grag = SurveillanceGraphRAG()
    n_loaded = grag.load_stec_navi_cases(xlsx)
    assert n_loaded >= 450
    assert grag.verify_sop_coverage() == []
