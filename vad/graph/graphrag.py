# -*- coding: utf-8 -*-
"""True 2-Hop Surveillance GraphRAG + S-TEC E-S-O-A-C Knowledge Graph (Phase 3 & 6.1).

Graph Schema (NetworkX MultiDiGraph):
  Node kinds:
    - EventType         ("event", name)
    - PastEvent         ("past_event", past_event_id)
    - VisualCue         ("cue", cue_id)
    - HandlingProcedure ("sop", protocol_id)
    - Context           ("zone", zone_name) | ("time_band", band_name)
  Edge kinds:
    - INSTANCE_OF    (PastEvent -> EventType)
    - SIMILAR_TO     (PastEvent <-> PastEvent, optional)
    - HAS_CUE        (EventType -> VisualCue)
    - CONFUSED_WITH  (EventType -> ("normal_activity", name), attr: differentiator)
    - ESCALATES_TO   (EventType <-> EventType, attr: add_responders, severity_shift)
    - HANDLED_BY     (EventType -> HandlingProcedure)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import networkx as nx
import yaml

from vad.rag.store import PastEventMatch, PastEventRecord

DEFAULT_GRAPHRAG_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "graphrag_sop.yaml"


@dataclass(frozen=True)
class ESOACInput:
    """Inputs for S-TEC deterministic 100-point E-S-O-A-C Risk Score."""

    environment_time: str = "day"               # day | night | late_night
    environment_lighting: str = "indoor_general"  # bright_good | indoor_general | low_light_rain_severe | severe_visibility_restriction
    space_zone: str = "open_space"              # open_space | general_work_area | restricted_zone | hazardous_facility
    space_security: str = "general_access"      # general_access | access_controlled | security_zone | critical_core_facility
    object_type: str = "anomalous_person"       # general_personnel | anomalous_person | dangerous_person | internal_facility_hazard
    object_status: str = "minor_anomaly"        # minor_anomaly | theft_unauthorized_removal | tool_usage | fire_weapon_self_harm
    action_trajectory: str = "anomaly_signs"    # anomaly_signs | suspicious_in_progress | execution_stage | dangerous_execution


@dataclass(frozen=True)
class ESOACScore:
    """Deterministic S-TEC 100-point risk score + alert tier + bilingual SOP."""

    total_score: int
    environment_score: int
    space_score: int
    object_score: int
    action_score: int
    alert_tier: str
    sop_en: str
    sop_vi: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_score": self.total_score,
            "breakdown": {
                "E_environment": self.environment_score,
                "S_space": self.space_score,
                "O_object": self.object_score,
                "A_action": self.action_score,
            },
            "alert_tier": self.alert_tier,
            "sop_en": self.sop_en,
            "sop_vi": self.sop_vi,
        }


@dataclass(frozen=True)
class GraphRAGContextPacket:
    """Compact 2-hop retrieved context packet used to ground Qwen3-VL and populate the dashboard."""

    top_event_types: tuple[str, ...]
    precedents: tuple[dict[str, Any], ...]
    visual_cues: tuple[str, ...]
    confused_with_checks: tuple[dict[str, str], ...]
    escalation_warnings: tuple[str, ...]
    severity: str
    protocol: str
    responders: tuple[str, ...]
    handling_sop_en: tuple[str, ...]
    handling_sop_vi: tuple[str, ...]
    zone: str = "default"
    time_band: str | None = None
    esoac: ESOACScore | None = None
    subgraph_edges: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_event_types": list(self.top_event_types),
            "precedents": list(self.precedents),
            "visual_cues": list(self.visual_cues),
            "confused_with_checks": list(self.confused_with_checks),
            "escalation_warnings": list(self.escalation_warnings),
            "severity": self.severity,
            "protocol": self.protocol,
            "responders": list(self.responders),
            "handling_sop_en": list(self.handling_sop_en),
            "handling_sop_vi": list(self.handling_sop_vi),
            "zone": self.zone,
            "time_band": self.time_band,
            "esoac": self.esoac.to_dict() if self.esoac is not None else None,
            "subgraph_edges": [list(e) for e in self.subgraph_edges],
        }

    def to_prompt_text(self) -> str:
        """Render a compact, structured grounding block for Qwen3-VL verification."""
        lines = [
            f"[GraphRAG Context | Zone={self.zone} | TimeBand={self.time_band or 'unspecified'}]",
            f"Candidate Event Types: {', '.join(self.top_event_types) if self.top_event_types else 'Unknown'}",
        ]
        if self.precedents:
            lines.append("Retrieved Historical Precedents:")
            for p in self.precedents[:5]:
                cap = p.get("caption_en") or p.get("class_label")
                lines.append(
                    f"  - [{p['past_event_id']}] ({p['class_label']}, sim={p['similarity']:.2f}): {cap}"
                )
        if self.visual_cues:
            lines.append("Key Visual Cues to Verify: " + ", ".join(self.visual_cues[:8]))
        if self.confused_with_checks:
            lines.append("False-Alarm Differentiators (CONFUSED_WITH):")
            for c in self.confused_with_checks[:4]:
                lines.append(f"  - vs {c['normal_activity']}: {c['differentiator']}")
        if self.escalation_warnings:
            lines.append("Escalation Warnings: " + "; ".join(self.escalation_warnings))
        lines.append(
            f"Matched SOP ({self.protocol} | severity={self.severity} | responders={', '.join(self.responders)}):"
        )
        for step in self.handling_sop_en[:3]:
            lines.append(f"  - {step}")
        if self.esoac is not None:
            lines.append(
                f"S-TEC Risk Score: {self.esoac.total_score}/100 ({self.esoac.alert_tier})"
            )
        return "\n".join(lines)


def load_graphrag_config(path: str | Path = DEFAULT_GRAPHRAG_CONFIG) -> dict[str, Any]:
    with open(path, encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)
    for req in ("severity_order", "esoac_rubric", "events", "zones", "time_bands", "escalations"):
        if req not in cfg:
            raise ValueError(f"graphrag_sop.yaml missing required key: {req!r}")
    return cfg


def compute_esoac_risk(inp: ESOACInput, rubric: dict[str, Any]) -> ESOACScore:
    """Deterministic S-TEC 100-point E-S-O-A-C risk score calculation."""
    def _lookup(section: str, key: str) -> int:
        table = rubric[section]
        if key not in table:
            raise ValueError(f"Unknown E-S-O-A-C key {key!r} in section {section!r}; valid={sorted(table)}")
        return int(table[key])

    e_score = _lookup("environment_time", inp.environment_time) + _lookup("environment_lighting", inp.environment_lighting)
    s_score = _lookup("space_zone", inp.space_zone) + _lookup("space_security", inp.space_security)
    o_score = _lookup("object_type", inp.object_type) + _lookup("object_status", inp.object_status)
    a_score = _lookup("action_trajectory", inp.action_trajectory)
    total = min(int(rubric.get("max_score", 100)), e_score + s_score + o_score + a_score)

    chosen_tier = rubric["alert_tiers"][-1]
    for tier in rubric["alert_tiers"]:
        if int(tier["min_score"]) <= total <= int(tier["max_score"]):
            chosen_tier = tier
            break

    return ESOACScore(
        total_score=total,
        environment_score=e_score,
        space_score=s_score,
        object_score=o_score,
        action_score=a_score,
        alert_tier=str(chosen_tier["name"]),
        sop_en=str(chosen_tier["sop_en"]),
        sop_vi=str(chosen_tier["sop_vi"]),
    )


def _time_band_of(hour: int, cfg: dict[str, Any]) -> str | None:
    if not 0 <= hour <= 23:
        raise ValueError(f"hour must be in 0..23, got {hour}")
    for name, spec in cfg["time_bands"].items():
        s, e = int(spec["start"]), int(spec["end"])
        inside = (s <= hour < e) if s < e else (hour >= s or hour < e)
        if inside:
            return name
    return None


class SurveillanceGraphRAG:
    """Active 2-hop GraphRAG Knowledge Graph for Surveillance + S-TEC E-S-O-A-C."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config if config is not None else load_graphrag_config()
        self.graph = nx.MultiDiGraph()
        self._order: list[str] = list(self.config["severity_order"])
        self._past_event_video_ids: set[str] = set()
        self._build_base_graph()

    def _build_base_graph(self) -> None:
        g = self.graph
        for zone, spec in self.config["zones"].items():
            g.add_node(("zone", zone), kind="Context", context_type="Zone", **spec)
        for band, spec in self.config["time_bands"].items():
            g.add_node(("time_band", band), kind="Context", context_type="TimeBand", **spec)

        for ev_name, spec in self.config["events"].items():
            ev_node = ("event", ev_name)
            g.add_node(
                ev_node,
                kind="EventType",
                severity=spec["severity"],
                responders=tuple(spec.get("responders", [])),
                protocol=spec["protocol"],
            )
            sop_node = ("sop", f"{ev_name}:{spec['protocol']}")
            g.add_node(
                sop_node,
                kind="HandlingProcedure",
                protocol=spec["protocol"],
                sop_en=tuple(spec.get("sop_en", [])),
                sop_vi=tuple(spec.get("sop_vi", [])),
            )
            g.add_edge(ev_node, sop_node, kind="HANDLED_BY")

            for cue in spec.get("visual_cues", []):
                cue_node = ("cue", cue)
                g.add_node(cue_node, kind="VisualCue", label=cue)
                g.add_edge(ev_node, cue_node, kind="HAS_CUE")

            for conf in spec.get("confused_with", []):
                norm_node = ("normal_activity", conf["normal_activity"])
                g.add_node(norm_node, kind="NormalActivity", label=conf["normal_activity"])
                g.add_edge(
                    ev_node,
                    norm_node,
                    kind="CONFUSED_WITH",
                    differentiator=conf["differentiator"],
                )

        for esc in self.config["escalations"]:
            a, b = esc["when"]
            for src, dst in ((a, b), (b, a)):
                if ("event", src) in g and ("event", dst) in g:
                    g.add_edge(
                        ("event", src),
                        ("event", dst),
                        kind="ESCALATES_TO",
                        add_responders=tuple(esc.get("add_responders", [])),
                        severity_shift=int(esc.get("severity_shift", 0)),
                    )

    def _clamp_severity(self, idx: int) -> str:
        return self._order[max(0, min(idx, len(self._order) - 1))]

    def add_past_events(
        self,
        records: Sequence[PastEventRecord],
        forbidden_video_ids: Iterable[str] = (),
    ) -> int:
        """Insert PastEvent nodes and INSTANCE_OF edges, rejecting any forbidden test-split IDs."""
        forbidden = set(forbidden_video_ids)
        if forbidden:
            leaked = sorted({r.video_id for r in records if r.video_id in forbidden})
            if leaked:
                raise ValueError(
                    f"Data leakage: {len(leaked)} forbidden test video_ids cannot enter GraphRAG: {leaked[:10]}"
                )

        added = 0
        for rec in records:
            ev_name = rec.class_label if ("event", rec.class_label) in self.graph else "Unknown"
            pe_node = ("past_event", rec.past_event_id)
            self.graph.add_node(
                pe_node,
                kind="PastEvent",
                past_event_id=rec.past_event_id,
                video_id=rec.video_id,
                class_label=ev_name,
                t_start=rec.t_start,
                t_end=rec.t_end,
                mil_score=rec.mil_score,
                caption_en=rec.caption_en,
                caption_vi=rec.caption_vi,
                source=rec.source,
            )
            self.graph.add_edge(pe_node, ("event", ev_name), kind="INSTANCE_OF")
            self._past_event_video_ids.add(rec.video_id)
            added += 1
        return added

    def load_stec_navi_cases(self, xlsx_path: str | Path) -> int:
        """Load translated S-TEC NAVI E-S-O-A-C historical cases from Excel as PastEvent nodes."""
        import openpyxl

        cat_map = self.config.get("stec_category_map", {})
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        ws = wb["Prevention_ESOAC_Analysis"]
        count = 0
        for r in ws.iter_rows(min_row=4, values_only=True):
            incident_id = r[1]
            major_cat = r[2]
            if not incident_id or not major_cat:
                continue
            pid = str(incident_id).strip()
            cat_str = str(major_cat).strip()
            ev_name = cat_map.get(cat_str, "Unknown")
            if ("event", ev_name) not in self.graph:
                ev_name = "Unknown"

            raw_desc = str(r[6]).strip() if len(r) > 6 and r[6] else ""
            action_rx = str(r[16]).strip() if len(r) > 16 and r[16] else ""
            site_type = str(r[4]).strip() if len(r) > 4 and r[4] else ""

            pe_node = ("past_event", pid)
            self.graph.add_node(
                pe_node,
                kind="PastEvent",
                past_event_id=pid,
                video_id=pid,
                class_label=ev_name,
                stec_category=cat_str,
                site_type=site_type,
                caption_en=raw_desc[:300],
                prescription_en=action_rx[:300],
                source="stec_navi_esoac",
            )
            self.graph.add_edge(pe_node, ("event", ev_name), kind="INSTANCE_OF")
            count += 1
        wb.close()
        return count

    def verify_sop_coverage(self) -> list[str]:
        """Return EventType names missing a HANDLED_BY SOP or with empty bilingual SOPs."""
        missing: list[str] = []
        for node, data in self.graph.nodes(data=True):
            if data.get("kind") != "EventType":
                continue
            sop_edges = [
                dst for _, dst, edata in self.graph.out_edges(node, data=True)
                if edata.get("kind") == "HANDLED_BY"
            ]
            if not sop_edges:
                missing.append(node[1])
                continue
            sop_data = self.graph.nodes[sop_edges[0]]
            if not sop_data.get("sop_en") or not sop_data.get("sop_vi"):
                missing.append(node[1])
        return missing

    def assert_no_test_leakage(self, test_video_ids: Iterable[str]) -> None:
        forbidden = set(test_video_ids)
        leaked = sorted(self._past_event_video_ids.intersection(forbidden))
        if leaked:
            raise ValueError(f"GraphRAG PastEvent leakage: {len(leaked)} test IDs found: {leaked[:10]}")

    def build_context_packet(
        self,
        retrieved_matches: Sequence[PastEventMatch],
        zone: str = "default",
        hour: int | None = None,
        co_events: Sequence[str] = (),
        esoac_input: ESOACInput | None = None,
    ) -> GraphRAGContextPacket:
        """Deterministic 2-hop traversal from Top-K retrieved PastEvent matches -> Context Packet.

        Hop 1: PastEvent --INSTANCE_OF--> EventType (ranked by aggregate retrieval similarity).
        Hop 2: EventType --{HAS_CUE, CONFUSED_WITH, ESCALATES_TO, HANDLED_BY}--> Cues, Differentiators, SOP.
        """
        event_scores: dict[str, float] = {}
        precedents: list[dict[str, Any]] = []
        subgraph_edges: list[tuple[str, str, str]] = []

        for m in retrieved_matches:
            rec = m.record
            pe_node = ("past_event", rec.past_event_id)
            ev_name = rec.class_label if ("event", rec.class_label) in self.graph else "Unknown"
            if pe_node in self.graph:
                for _, dst, edata in self.graph.out_edges(pe_node, data=True):
                    if edata.get("kind") == "INSTANCE_OF":
                        ev_name = dst[1]
                        break
            event_scores[ev_name] = event_scores.get(ev_name, 0.0) + max(0.0, float(m.similarity))
            subgraph_edges.append((f"past_event:{rec.past_event_id}", "INSTANCE_OF", f"event:{ev_name}"))
            precedents.append({
                "past_event_id": rec.past_event_id,
                "video_id": rec.video_id,
                "class_label": ev_name,
                "t_start": rec.t_start,
                "t_end": rec.t_end,
                "similarity": round(float(m.similarity), 4),
                "caption_en": rec.caption_en,
                "caption_vi": rec.caption_vi,
            })

        ranked_events = sorted(event_scores.keys(), key=lambda e: (-event_scores[e], e))
        if not ranked_events:
            ranked_events = ["Unknown"]
        primary_event = ranked_events[0]
        primary_node = ("event", primary_event)
        primary_data = self.graph.nodes[primary_node]

        # Hop 2: gather cues, confused_with differentiators, escalations, and SOP
        visual_cues: list[str] = []
        confused_checks: list[dict[str, str]] = []
        escalation_warnings: list[str] = []
        seen_cues: set[str] = set()
        seen_conf: set[str] = set()

        for ev in ranked_events[:2]:
            ev_node = ("event", ev)
            for _, dst, edata in sorted(self.graph.out_edges(ev_node, data=True), key=lambda x: str(x[1])):
                kind = edata.get("kind")
                if kind == "HAS_CUE" and dst[1] not in seen_cues:
                    seen_cues.add(dst[1])
                    visual_cues.append(dst[1])
                    subgraph_edges.append((f"event:{ev}", "HAS_CUE", f"cue:{dst[1]}"))
                elif kind == "CONFUSED_WITH" and dst[1] not in seen_conf:
                    seen_conf.add(dst[1])
                    confused_checks.append({
                        "event": ev,
                        "normal_activity": dst[1],
                        "differentiator": str(edata.get("differentiator", "")),
                    })
                    subgraph_edges.append((f"event:{ev}", "CONFUSED_WITH", f"normal:{dst[1]}"))

        sev_idx = self._order.index(primary_data["severity"])
        responders = list(primary_data["responders"])

        zone_name = zone if zone in self.config["zones"] else "default"
        z_shift = int(self.config["zones"][zone_name].get("severity_shift", 0))
        sev_idx += z_shift

        band_name = _time_band_of(hour, self.config) if hour is not None else None
        if band_name is not None:
            sev_idx += int(self.config["time_bands"][band_name].get("severity_shift", 0))

        co_set = set(co_events) | set(ranked_events[1:])
        for _, dst, edata in sorted(self.graph.out_edges(primary_node, data=True), key=lambda x: str(x[1])):
            if edata.get("kind") == "ESCALATES_TO" and dst[1] in co_set:
                sev_idx += int(edata.get("severity_shift", 0))
                for r in edata.get("add_responders", ()):
                    if r not in responders:
                        responders.append(r)
                escalation_warnings.append(f"{primary_event} + {dst[1]} -> escalated")
                subgraph_edges.append((f"event:{primary_event}", "ESCALATES_TO", f"event:{dst[1]}"))

        sop_en: tuple[str, ...] = ()
        sop_vi: tuple[str, ...] = ()
        for _, dst, edata in self.graph.out_edges(primary_node, data=True):
            if edata.get("kind") == "HANDLED_BY":
                sop_data = self.graph.nodes[dst]
                sop_en = tuple(sop_data.get("sop_en", ()))
                sop_vi = tuple(sop_data.get("sop_vi", ()))
                subgraph_edges.append((f"event:{primary_event}", "HANDLED_BY", f"sop:{sop_data['protocol']}"))
                break

        esoac_score = None
        if esoac_input is not None:
            esoac_score = compute_esoac_risk(esoac_input, self.config["esoac_rubric"])

        return GraphRAGContextPacket(
            top_event_types=tuple(ranked_events[:3]),
            precedents=tuple(precedents[:5]),
            visual_cues=tuple(visual_cues),
            confused_with_checks=tuple(confused_checks),
            escalation_warnings=tuple(escalation_warnings),
            severity=self._clamp_severity(sev_idx),
            protocol=str(primary_data["protocol"]),
            responders=tuple(responders),
            handling_sop_en=sop_en,
            handling_sop_vi=sop_vi,
            zone=zone_name,
            time_band=band_name,
            esoac=esoac_score,
            subgraph_edges=tuple(subgraph_edges),
        )
