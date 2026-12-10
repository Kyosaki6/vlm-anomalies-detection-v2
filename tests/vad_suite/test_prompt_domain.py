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
