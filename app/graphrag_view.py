# -*- coding: utf-8 -*-
"""Pure-Python GraphRAG + S-TEC E-S-O-A-C helpers for the Streamlit dashboard (NO streamlit import).

Preserves full RunResult schema_version=1 compatibility while powering:
  - Past Event Precedents
  - GraphRAG 2-Hop Subgraph
  - Bilingual VI/EN SOP Checklist
  - S-TEC 100-Point Risk Gauge
  - "Confirm & Archive to Past Events" online memory feedback persistence
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from vad.graph.graphrag import ESOACInput, SurveillanceGraphRAG
from vad.rag.store import PastEventMatch, PastEventRecord
from vad.results import RunResult
from vad.types import Alert

DEFAULT_ARCHIVE_PATH = Path(__file__).resolve().parents[1] / "results" / "archived_past_events.jsonl"


def build_alert_graphrag_panel(
    run: RunResult,
    alert: Alert | None = None,
    zone: str = "default",
    hour: int | None = None,
    esoac_input: ESOACInput | None = None,
    graphrag: SurveillanceGraphRAG | None = None,
) -> dict[str, Any]:
    """Build GraphRAG 2-hop + S-TEC E-S-O-A-C panel data for a RunResult (schema_version=1 safe)."""
    grag = graphrag if graphrag is not None else SurveillanceGraphRAG()
    esoac = esoac_input if esoac_input is not None else ESOACInput()

    # Use precomputed precedents from run.metadata if present, else synthesize from alert / event_type
    raw_prec = run.metadata.get("past_event_precedents") if isinstance(run.metadata, dict) else None
    matches: list[PastEventMatch] = []
    if isinstance(raw_prec, list) and raw_prec:
        for i, item in enumerate(raw_prec[:5]):
            rec = PastEventRecord(
                past_event_id=str(item.get("past_event_id", f"precedent_{i}")),
                video_id=str(item.get("video_id", "unknown")),
                class_label=str(item.get("class_label", "Unknown")),
                t_start=float(item.get("t_start", 0.0)),
                t_end=float(item.get("t_end", 0.0)),
                mil_score=float(item.get("mil_score", item.get("similarity", 0.5))),
                vis_emb_idx=i,
                caption_en=str(item.get("caption_en", "")),
                caption_vi=str(item.get("caption_vi", "")),
                source=str(item.get("source", "rag_kb")),
            )
            matches.append(PastEventMatch(record=rec, similarity=float(item.get("similarity", 0.8))))
    elif alert is not None:
        ev_label = alert.event_type.value
        rec = PastEventRecord(
            past_event_id=f"alert_{alert.video_id}_{int(alert.start_s)}s",
            video_id=alert.video_id,
            class_label=ev_label,
            t_start=float(alert.start_s),
            t_end=float(alert.end_s),
            mil_score=float(alert.confidence),
            vis_emb_idx=0,
            caption_en=alert.caption or f"Detected {ev_label} incident",
            caption_vi="",
            source="current_alert",
        )
        matches.append(PastEventMatch(record=rec, similarity=float(alert.confidence)))

    pkt = grag.build_context_packet(matches, zone=zone, hour=hour, esoac_input=esoac)
    return pkt.to_dict()


def archive_confirmed_event(
    alert: Alert,
    archive_path: str | Path = DEFAULT_ARCHIVE_PATH,
    operator_note: str = "",
) -> dict[str, Any]:
    """Append a human-confirmed incident to the online Past Events JSONL archive."""
    path = Path(archive_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {
        "past_event_id": f"archived_{alert.video_id}_{int(alert.start_s)}_{int(alert.end_s)}",
        "video_id": alert.video_id,
        "class_label": alert.event_type.value,
        "t_start": float(alert.start_s),
        "t_end": float(alert.end_s),
        "mil_score": float(alert.confidence),
        "caption_en": alert.caption,
        "operator_note": operator_note.strip(),
        "severity": alert.severity,
        "protocol": alert.protocol,
        "source": "operator_confirmed",
        "archived_at": ts,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_archived_events(archive_path: str | Path = DEFAULT_ARCHIVE_PATH) -> list[dict[str, Any]]:
    """Read all operator-confirmed archived Past Events from JSONL."""
    path = Path(archive_path)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
