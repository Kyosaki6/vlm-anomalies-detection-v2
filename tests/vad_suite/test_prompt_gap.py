# -*- coding: utf-8 -*-
"""Note prompt gap (GAP-1): prompt lúc train và prompt lúc chấm phải là một."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTE = REPO / "notes" / "prompt-gap.md"

PROMPT_SENTENCE = "Name the event and cite the clip, or say Normal."


def _recommendations(text: str) -> list[str]:
    """Các mục đánh số trong `## Khuyến nghị`; mục khác không tính."""
    in_section = False
    items: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            in_section = stripped.casefold().startswith("## khuyến nghị")
            continue
        if in_section and re.match(r"^\d+\.\s+\S", stripped):
            items.append(stripped)
    return items


def test_note_quotes_prompt_and_answers_three_fields():
    text = NOTE.read_text(encoding="utf-8-sig")

    assert PROMPT_SENTENCE in text
    assert "Retrieved clips:" in text
    assert "2026-11-25" in text

    assert "| Có tên lớp trong prompt | Không |" in text
    assert "| Adapter chấm 2026-11-26 được train trên prompt này | Không |" in text
    assert len(_recommendations(text)) == 1


def test_recommendations_must_be_exactly_one():
    assert _recommendations("## Khuyến nghị\n\n1. A\n") == ["1. A"]
    assert _recommendations("## Khuyến nghị\n\nKhông đổi gì.\n") == []
    assert len(_recommendations("## Khuyến nghị\n\n1. A\n2. B\n")) == 2
