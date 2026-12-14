# -*- coding: utf-8 -*-
"""Unit tests for scripts/make_v3b_figures.py."""
from __future__ import annotations

from pathlib import Path

from scripts.make_v3b_figures import generate_all_figures, load_benchmark_series


def test_load_benchmark_series_reads_committed_jsons():
    data = load_benchmark_series()
    assert len(data["progression"]) == 5
    # Headline C3_v3b_replay UCF micro AUC > 89%
    assert data["progression"][-1][1] > 89.0
    assert len(data["ucf_c3_per_class"]) == 13
    assert len(data["xd_c3_per_class"]) == 6
    assert data["d1_lbl"]["multiclass_head"]["cv_5fold"]["oof_per_class"]["Stealing"]["f1"] > 0.80


def test_generate_all_figures_writes_four_pngs(tmp_path: Path):
    paths = generate_all_figures(out_dir=tmp_path)
    assert len(paths) == 4
    for p in paths:
        assert p.is_file()
        assert p.stat().st_size > 5_000
