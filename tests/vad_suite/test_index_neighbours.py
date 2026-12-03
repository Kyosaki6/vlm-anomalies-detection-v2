# -*- coding: utf-8 -*-
"""same_class_rate trên chỉ mục giả bốn clip, và note ghi một phân số cùng một tên lớp."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vad.index.siglip import build
from vad.train.neighbours import same_class_rate
from vad.train.raft import Clip

NOTE = Path("notes/index-neighbours.md")


def _index():
    # q_same gần a_same (cùng lớp), q_other gần b_other (khác lớp).
    # Hai query còn lại làm láng giềng của nhau, cùng lớp.
    vectors = {
        "q_same": np.array([1.0, 0.0]),
        "a_same": np.array([0.9, 0.1]),
        "q_other": np.array([0.0, 1.0]),
        "b_other": np.array([0.1, 0.9]),
    }
    catalog = {
        "q_same": Clip("q_same", "Abuse"),
        "a_same": Clip("a_same", "Abuse"),
        "q_other": Clip("q_other", "Arrest"),
        "b_other": Clip("b_other", "Burglary"),
    }
    return build(vectors, "fake", 1.0, test_ids=set()), catalog


def test_fraction_is_exact_on_the_fake_index():
    index, catalog = _index()
    fraction, same, worst = same_class_rate(index, catalog)
    # q_same -> a_same (khớp), a_same -> q_same (khớp),
    # q_other -> b_other (lệch), b_other -> q_other (lệch): 2/4.
    assert fraction == 0.5
    assert same == 2
    assert worst == "Arrest"


def test_query_that_retrieves_itself_fails():
    import pytest

    from vad.index.siglip import Hit

    index, catalog = _index()

    def _self(embedding, k, exclude_video_id):
        return (Hit(video_id=exclude_video_id, cosine=1.0),)

    with pytest.raises(ValueError):
        same_class_rate(index, catalog, search=_self)


def test_note_records_a_fraction_and_a_class():
    text = NOTE.read_text(encoding="utf-8")
    assert "0.0211" in text
    import re

    assert re.search(r"\d+\s*/\s*\d+", text), "note không ghi phân số"
    assert re.search(r"\b[A-Z][a-z]+\b", text), "note không nêu tên lớp"
