# -*- coding: utf-8 -*-
"""notes/retrain-decision.md: đúng một quyết định, nêu 0.0211, và chỉ đúng một note nguồn."""
from __future__ import annotations

from pathlib import Path

NOTE = Path("notes/retrain-decision.md")


def test_one_decision_one_source_note():
    text = NOTE.read_text(encoding="utf-8")
    assert "do not retrain" in text or "\nretrain\n" in f"\n{text}\n"
    assert not ("do not retrain" in text and "\nretrain\n" in f"\n{text}\n")
    assert "0.0211" in text
    names_prompt = "prompt-gap.md" in text
    names_index = "index-neighbours.md" in text
    assert names_prompt ^ names_index
