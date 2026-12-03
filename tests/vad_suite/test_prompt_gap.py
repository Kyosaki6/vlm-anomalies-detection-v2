# -*- coding: utf-8 -*-
"""Note prompt gap (GAP-1): prompt lúc train và prompt lúc chấm phải là một.

Khối ```text đầu tiên của note phải bằng đúng `prompt_text` trên ví dụ hai clip mà
note trích. Đổi prompt hoặc đổi câu trích mà không đổi cái kia thì test fail.
"""
from __future__ import annotations

import re
from pathlib import Path

from vad.train.citation import prompt_text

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


def _quoted_prompt(text: str) -> str:
    """Khối ```text đầu tiên. Note trích prompt ở đó. Không có khối -> fail."""
    match = re.search(r"```text\n(.*?)```", text, re.DOTALL)
    assert match, "note không có khối ```text nào để trích prompt"
    return match.group(1).strip("\n")


def test_note_quotes_prompt_and_answers_three_fields():
    text = NOTE.read_text(encoding="utf-8-sig")

    assert PROMPT_SENTENCE in text
    assert "Retrieved clips:" in text
    assert "2026-11-25" in text

    assert "| Có tên lớp trong prompt | Không |" in text
    assert "| Adapter chấm 2026-11-26 được train trên prompt này | Không |" in text
    assert len(_recommendations(text)) == 1


def test_quoted_prompt_equals_prompt_text():
    quoted = _quoted_prompt(NOTE.read_text(encoding="utf-8-sig"))
    example = {
        "retrieved": [
            {"rank": 1, "video_id": "Abuse001_x264", "role": "golden"},
            {"rank": 2, "video_id": "Arrest002_x264", "role": "distractor"},
        ]
    }
    assert quoted == prompt_text(example)
