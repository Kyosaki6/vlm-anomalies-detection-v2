# -*- coding: utf-8 -*-
"""Unit tests for app/graphrag_view.py (schema_version=1 compatibility + archive feedback)."""
from __future__ import annotations

from pathlib import Path

from app import data, graphrag_view
from vad.graph.graphrag import ESOACInput
from vad.types import Alert, EventType


def test_build_alert_graphrag_panel_on_schema_v1_run():
    run = data.demo_run()
    assert run.schema_version == 1
    alert = Alert(
        video_id=run.video_id,
        start_s=10.0,
        end_s=16.0,
        event_type=EventType.ROBBERY,
        severity="high",
        responders=("police", "security"),
        protocol="P-THEFT",
        path=("event:Robbery", "protocol:P-THEFT"),
        caption="Suspect confronts clerk at counter.",
        confidence=0.88,
    )

    panel = graphrag_view.build_alert_graphrag_panel(
        run,
        alert=alert,
        zone="school_gate",
        hour=23,
        esoac_input=ESOACInput(
            environment_time="late_night",
            environment_lighting="low_light_rain_severe",
            space_zone="restricted_zone",
            space_security="security_zone",
            object_type="dangerous_person",
            object_status="fire_weapon_self_harm",
            action_trajectory="dangerous_execution",
        ),
    )
    assert panel["esoac"]["total_score"] == 94
    assert panel["esoac"]["alert_tier"] == "Red Alert"
    assert len(panel["handling_sop_en"]) >= 1
    assert len(panel["handling_sop_vi"]) >= 1
    assert len(panel["subgraph_edges"]) >= 1


def test_archive_confirmed_event_roundtrip(tmp_path: Path):
    alert = Alert(
        video_id="Robbery001_x264",
        start_s=12.0,
        end_s=20.0,
        event_type=EventType.ROBBERY,
        severity="high",
        responders=("police",),
        protocol="P-THEFT",
        path=("event:Robbery",),
        caption="Armed robbery at register.",
        confidence=0.92,
    )
    archive_file = tmp_path / "archived.jsonl"
    rec = graphrag_view.archive_confirmed_event(alert, archive_path=archive_file, operator_note="Verified by guard")
    assert rec["source"] == "operator_confirmed"
    loaded = graphrag_view.load_archived_events(archive_file)
    assert len(loaded) == 1
    assert loaded[0]["past_event_id"] == rec["past_event_id"]
    assert loaded[0]["operator_note"] == "Verified by guard"
