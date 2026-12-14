# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest

from vad.verify.qwen3_soft import Qwen3SoftVerifier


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
