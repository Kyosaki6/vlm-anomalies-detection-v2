# -*- coding: utf-8 -*-
"""notes/prompt-gap.md phải trích đúng prompt, nêu 2026-11-25, và đề xuất đúng một thay đổi."""
from __future__ import annotations

from pathlib import Path

NOTE = Path("notes/prompt-gap.md")
PROMPT = "Name the event and cite the clip, or say Normal.\nRetrieved clips:"


def test_note_quotes_the_prompt_and_the_adapter_date():
    text = NOTE.read_text(encoding="utf-8")
    assert PROMPT in text
    assert "2026-11-25" in text
    assert "0.0211" in text


def test_note_recommends_exactly_one_change():
    text = NOTE.read_text(encoding="utf-8")
    body = text.split("## One change", 1)
    assert len(body) == 2, "thiếu mục '## One change'"
    change = body[1].strip()
    assert change, "mục thay đổi trống"
    assert change.count("\n\n") == 0, "nhiều hơn một thay đổi"
