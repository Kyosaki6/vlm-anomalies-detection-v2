# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import pytest

from vad.datasets.xd_violence import (
    UNIFIED_CLASSES,
    XDAnnotation,
    is_xd_normal,
    load_xd_annotations,
    load_xd_gt,
    parse_xd_annotation_line,
    parse_xd_filename_labels,
)
from vad.types import EventType


def test_event_type_riot_and_aliases():
    assert EventType.RIOT.value == "Riot"
    assert EventType.from_label("Riot") is EventType.RIOT
    assert EventType.from_label("B4") is EventType.RIOT
    assert EventType.from_label("riots") is EventType.RIOT


def test_unified_classes_count_and_order():
    assert len(UNIFIED_CLASSES) == 15
    assert UNIFIED_CLASSES[0] == "Normal"
    assert UNIFIED_CLASSES[-1] == "Riot"
    assert "RoadAccidents" in UNIFIED_CLASSES


def test_parse_xd_filename_labels_valid_and_dedup():
    assert parse_xd_filename_labels("v=abc__#00-01-00_00-02-00_label_A") == ("Normal",)
    assert is_xd_normal("v=abc__#00-01-00_00-02-00_label_A") is True
    assert parse_xd_filename_labels("Movie.Clip_label_B1-0-0.mp4") == ("Fighting",)
    assert parse_xd_filename_labels("Clip_label_B2-B6-G") == ("Shooting", "RoadAccidents", "Explosion")
    assert parse_xd_filename_labels("Clip_label_B1-B1-0") == ("Fighting",)
    assert parse_xd_filename_labels("Clip_label_B4-B5-0") == ("Riot", "Abuse")
    assert parse_xd_filename_labels("Thelma...Louise.1991__#00-23-40_00-24-40_label_A") == ("Normal",)
    assert is_xd_normal("Clip_label_B4-0-0") is False


@pytest.mark.parametrize(
    "bad",
    ["no_label_suffix", "x_label_", "x_label_B9-0-0", "../evil_label_A", "a/b_label_A", "x_label_0-0-0"],
)
def test_parse_xd_filename_labels_rejects_malformed_and_paths(bad):
    with pytest.raises(ValueError):
        parse_xd_filename_labels(bad)


def test_parse_xd_annotation_line_and_load_gt(tmp_path):
    assert parse_xd_annotation_line("   \n") is None
    ann = parse_xd_annotation_line("Clip_label_B1-B2-0 10 20 50 60")
    assert ann == XDAnnotation(
        video_id="Clip_label_B1-B2-0",
        labels=("Fighting", "Shooting"),
        segments=((10, 20), (50, 60)),
    )

    with pytest.raises(ValueError):
        parse_xd_annotation_line("Clip_label_B1-0-0 10 20 50")  # odd frame count
    with pytest.raises(ValueError):
        parse_xd_annotation_line("Clip_label_B1-0-0 30 20")  # end < start
    with pytest.raises(ValueError):
        parse_xd_annotation_line("Clip_label_B1-0-0 -1 20")  # negative frame

    p = tmp_path / "annotations.txt"
    p.write_text("\ufeffClip_label_B1-0-0 2 4\n", encoding="utf-8")
    loaded = load_xd_annotations(p)
    y = load_xd_gt(loaded, "Clip_label_B1-0-0", n_frames=6)
    assert np.array_equal(y, np.array([False, False, True, True, True, False]))
    assert np.array_equal(load_xd_gt(loaded, "Normal_label_A", n_frames=4), np.zeros(4, dtype=bool))
