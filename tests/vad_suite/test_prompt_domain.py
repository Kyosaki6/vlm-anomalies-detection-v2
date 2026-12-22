# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest

from vad.verify.qwen3_soft import PROMPT_DOMAINS, Qwen3SoftVerifier


def test_qwen3_soft_verifier_prompt_domain_cctv_vs_general():
    seen_prompts = []

    def fake_logit_runner(sys_prompt, user_prompt, frames):
        seen_prompts.append((sys_prompt, user_prompt))
        return 2.0, 0.5

    v_cctv = Qwen3SoftVerifier(logit_runner=fake_logit_runner, prompt_domain="cctv")
    v_gen = Qwen3SoftVerifier(logit_runner=fake_logit_runner, prompt_domain="general")

    v_cctv.score_clip(frames=["f1"])
    v_gen.score_clip(frames=["f1"])

    assert "CCTV" in seen_prompts[0][0] or "CCTV" in seen_prompts[0][1]
    assert "CCTV" not in seen_prompts[1][0] and "CCTV" not in seen_prompts[1][1]

    with pytest.raises(ValueError):
        Qwen3SoftVerifier(logit_runner=fake_logit_runner, prompt_domain="invalid")


def test_qwen3_soft_verifier_prompt_domain_cctv_subtle():
    assert "cctv_subtle" in PROMPT_DOMAINS
    seen = {}

    def make_runner(key):
        def _runner(sys_prompt, user_prompt, frames):
            seen[key] = (sys_prompt, user_prompt)
            return 1.5, 0.5
        return _runner

    Qwen3SoftVerifier(logit_runner=make_runner("cctv"), prompt_domain="cctv").score_clip(frames=["f1"])
    Qwen3SoftVerifier(logit_runner=make_runner("cctv_subtle"), prompt_domain="cctv_subtle").score_clip(frames=["f1"])

    subtle_text = (seen["cctv_subtle"][0] + "\n" + seen["cctv_subtle"][1]).lower()
    assert seen["cctv_subtle"] != seen["cctv"]
    assert "conceal" in subtle_text
    assert "low-light" in subtle_text or "forced entry" in subtle_text
    assert "vehicle" in subtle_text or "collision" in subtle_text


def test_qwen3_soft_verifier_prompt_domain_cctv_subtle_v2():
    assert "cctv_subtle_v2" in PROMPT_DOMAINS
    seen = {}

    def make_runner(key):
        def _runner(sys_prompt, user_prompt, frames):
            seen[key] = (sys_prompt, user_prompt)
            return 1.5, 0.5
        return _runner

    Qwen3SoftVerifier(logit_runner=make_runner("cctv_subtle"), prompt_domain="cctv_subtle").score_clip(frames=["f1"])
    Qwen3SoftVerifier(logit_runner=make_runner("cctv_subtle_v2"), prompt_domain="cctv_subtle_v2").score_clip(frames=["f1"])

    v2_text = (seen["cctv_subtle_v2"][0] + "\n" + seen["cctv_subtle_v2"][1]).lower()
    assert seen["cctv_subtle_v2"] != seen["cctv_subtle"]
    assert "fire" in v2_text or "flame" in v2_text or "smoke" in v2_text
    assert "conceal" in v2_text
    assert "low-light" in v2_text or "forced entry" in v2_text
    assert "vehicle" in v2_text or "collision" in v2_text


def test_caption_rag_kb_auto_domain_switches_between_xd_and_ucf():
    from scripts.caption_rag_kb import CAPTION_SYSTEM, CAPTION_SYSTEM_GENERAL, resolve_caption_system_prompt

    assert resolve_caption_system_prompt("general", default_domain="general") == CAPTION_SYSTEM_GENERAL
    # Regression: even if runner was initialized on an XD ('general') record first,
    # a subsequent UCF ('cctv') record MUST receive CAPTION_SYSTEM, not CAPTION_SYSTEM_GENERAL.
    assert resolve_caption_system_prompt("cctv", default_domain="general") == CAPTION_SYSTEM
    assert resolve_caption_system_prompt(None, default_domain="general") == CAPTION_SYSTEM_GENERAL
    assert resolve_caption_system_prompt(None, default_domain="cctv") == CAPTION_SYSTEM
    with pytest.raises(ValueError):
        resolve_caption_system_prompt("bad_domain", default_domain="cctv")


def test_vera_decomposed_prompt_domain_and_graphrag_routing():
    from vad.graph.graphrag import GraphRAGContextPacket
    from vad.verify.qwen3_soft import build_graphrag_guiding_questions

    assert "vera_decomposed" in PROMPT_DOMAINS

    burglary_pkt = GraphRAGContextPacket(
        top_event_types=("Burglary",),
        precedents=(),
        visual_cues=("prying_forcing_door_window_or_shutter", "flashlight_beam_sweeping_dark_interior_or_closed_shop"),
        confused_with_checks=({"normal_activity": "Authorized_After_Hours_Maintenance", "differentiator": "Burglary exhibits forced entry without badge."},),
        escalation_warnings=(),
        severity="high",
        protocol="P-THEFT",
        responders=("police",),
        handling_sop_en=(),
        handling_sop_vi=(),
    )
    q_burg = build_graphrag_guiding_questions(burglary_pkt, top_k=3)
    assert len(q_burg) == 3
    assert "door/window/lock" in q_burg[0].lower() or "flashlight" in q_burg[0].lower()
    joined_burg = " ".join(q_burg).lower()
    assert "prying forcing door" in joined_burg or "flashlight beam" in joined_burg

    arson_pkt = GraphRAGContextPacket(
        top_event_types=("Arson",),
        precedents=(),
        visual_cues=("deliberate_ignition_with_lighter_or_torch", "sudden_bright_flame_flare_and_smoke_plume"),
        confused_with_checks=(),
        escalation_warnings=(),
        severity="critical",
        protocol="P-FIRE",
        responders=("fire_dept",),
        handling_sop_en=(),
        handling_sop_vi=(),
    )
    q_arson = build_graphrag_guiding_questions(arson_pkt, top_k=3)
    assert len(q_arson) == 3
    assert "flame" in q_arson[0].lower() or "ignition" in q_arson[0].lower()

    # None context_packet still returns top_k unique base questions
    q_none = build_graphrag_guiding_questions(None, top_k=3)
    assert len(q_none) == 3 and len(set(q_none)) == 3

    with pytest.raises(ValueError):
        build_graphrag_guiding_questions(None, top_k=0)
