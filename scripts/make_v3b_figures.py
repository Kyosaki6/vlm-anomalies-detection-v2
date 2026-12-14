# -*- coding: utf-8 -*-
"""Generate publication figures for MIL v3b, XD-Violence, and Data_stec D1 overhaul from committed JSONs.

Usage:
    python scripts/make_v3b_figures.py
    python scripts/make_v3b_figures.py --out-dir results/figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_OUT_DIR = ROOT / "results" / "figures"


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def load_benchmark_series(results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Load all verified metrics directly from committed results/*.json (no hardcoded numbers)."""
    a4c = _load_json(results_dir / "ablation_A4c.json")
    a6 = _load_json(results_dir / "ablation_A6.json")
    c1_prev = _load_json(results_dir / "eval_C1_joint_replay_ucf.json")
    c1_v3b = _load_json(results_dir / "eval_C1_v3b_replay_ucf.json")
    c3_v3b = _load_json(results_dir / "eval_C3_v3b_replay_ucf.json")
    xd_c1 = _load_json(results_dir / "eval_C1_v3b_joint_xd.json")
    xd_c3 = _load_json(results_dir / "eval_C3_v3b_joint_xd.json")
    d1_base = _load_json(results_dir / "eval_D1_joint_replay_datastec.json")
    d1_all = _load_json(results_dir / "eval_D1_v2_overhaul_datastec.json")
    d1_lbl = _load_json(results_dir / "eval_D1_v2_overhaul_labelled_datastec.json")

    def _auc_ci_pct(d: dict[str, Any]) -> tuple[float, float, float]:
        if "auc_micro" in d and "ci_lo" in d:
            return float(d["auc_micro"]) * 100.0, float(d["ci_lo"]) * 100.0, float(d["ci_hi"]) * 100.0
        auc = float(d["frame_micro_auc"]) * 100.0
        ci = d.get("frame_micro_auc_ci95", [auc / 100.0, auc / 100.0])
        return auc, float(ci[0]) * 100.0, float(ci[1]) * 100.0

    progression = [
        ("Zero-Shot T1\n(A4c)", *_auc_ci_pct(a4c)),
        ("Zero-Shot T2\n(A6)", *_auc_ci_pct(a6)),
        ("Joint MIL\n(C1_replay)", *_auc_ci_pct(c1_prev)),
        ("MIL v3b\n(C1_v3b)", *_auc_ci_pct(c1_v3b)),
        ("MIL v3b + VLM\n(C3_v3b)", *_auc_ci_pct(c3_v3b)),
    ]

    return {
        "progression": progression,
        "ucf_c1_per_class": c1_v3b["per_class"],
        "ucf_c3_per_class": c3_v3b["per_class"],
        "xd_c1_per_class": xd_c1["per_class"],
        "xd_c3_per_class": xd_c3["per_class"],
        "d1_base": d1_base,
        "d1_all": d1_all,
        "d1_lbl": d1_lbl,
    }


def _plot_progression(data: dict[str, Any], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = data["progression"]
    labels = [r[0] for r in rows]
    means = [r[1] for r in rows]
    err_lo = [r[1] - r[2] for r in rows]
    err_hi = [r[3] - r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
    x = np.arange(len(labels))
    colors = ["#94a3b8", "#64748b", "#38bdf8", "#0284c7", "#0f766e"]
    bars = ax.bar(x, means, yerr=[err_lo, err_hi], capsize=5, color=colors, edgecolor="#1e293b", linewidth=0.8)

    ax.axhline(80.3, color="#dc2626", linestyle="--", linewidth=1.2, label="LAVAD zero-shot ref (80.3%)")
    ax.axhline(53.2, color="#d97706", linestyle=":", linewidth=1.2, label="ZS-CLIP ref (53.2%)")

    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, m + 1.4, f"{m:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(45, 98)
    ax.set_ylabel("Frame-Level Micro ROC-AUC (%) [95% Video Bootstrap CI]")
    ax.set_title("UCF-Crime (290 Videos): Progression from Zero-Shot to MIL v3b + Qwen3-VL Soft Fusion")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_ucf_per_class(data: dict[str, Any], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c1 = data["ucf_c1_per_class"]
    c3 = data["ucf_c3_per_class"]
    classes = sorted(c3.keys(), key=lambda k: float(c3[k]["mean_video_auc"] or 0.0))
    c1_vals = [float(c1[k]["mean_video_auc"] or 0.0) * 100.0 for k in classes]
    c3_vals = [float(c3[k]["mean_video_auc"] or 0.0) * 100.0 for k in classes]
    ylabels = [f"{k} (n={c3[k]['n_videos']})" for k in classes]

    y = np.arange(len(classes))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=180)
    ax.barh(y - h / 2, c1_vals, height=h, color="#60a5fa", label="C1_v3b_replay (MIL only)")
    ax.barh(y + h / 2, c3_vals, height=h, color="#0f766e", label="C3_v3b_replay (MIL + Qwen3-VL)")

    for i, (v1, v3) in enumerate(zip(c1_vals, c3_vals)):
        delta = v3 - v1
        color = "#15803d" if delta >= 0 else "#b91c1c"
        ax.text(max(v1, v3) + 0.8, i, f"{delta:+.1f}%", va="center", fontsize=8.5, fontweight="bold", color=color)

    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlim(0, 106)
    ax.set_xlabel("Mean Video-Level ROC-AUC (%)")
    ax.set_title("UCF-Crime Per-Class Video AUC: Tier-1 MIL v3b vs Tier-2 Qwen3-VL Soft Fusion")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_xd_per_class(data: dict[str, Any], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c1 = data["xd_c1_per_class"]
    c3 = data["xd_c3_per_class"]
    classes = sorted(c3.keys(), key=lambda k: float(c3[k]["pooled_ap_with_normals"] or 0.0))
    c1_ap = [float(c1[k]["pooled_ap_with_normals"] or 0.0) * 100.0 for k in classes]
    c3_ap = [float(c3[k]["pooled_ap_with_normals"] or 0.0) * 100.0 for k in classes]
    ylabels = [f"{k} (n={c3[k]['n_videos']})" for k in classes]

    y = np.arange(len(classes))
    h = 0.36
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=180)
    ax.barh(y - h / 2, c1_ap, height=h, color="#60a5fa", label="C1_v3b_joint (MIL only)")
    ax.barh(y + h / 2, c3_ap, height=h, color="#7c3aed", label="C3_v3b_joint (MIL + Qwen3-VL)")

    for i, (v1, v3) in enumerate(zip(c1_ap, c3_ap)):
        delta = v3 - v1
        color = "#15803d" if delta >= 0 else "#b91c1c"
        ax.text(max(v1, v3) + 0.8, i, f"{delta:+.1f}%", va="center", fontsize=8.5, fontweight="bold", color=color)

    ax.set_yticks(y)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Class-Pooled Frame-Level AP with Normals (%)")
    ax.set_title("XD-Violence (799 Videos) Per-Class Pooled AP: C1_v3b_joint vs C3_v3b_joint")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _plot_datastec_overhaul(data: dict[str, Any], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base_pc = data["d1_base"]["multiclass_head"]["per_class"]
    all_pc = data["d1_all"]["multiclass_head"]["cv_5fold"]["oof_per_class"]
    lbl_pc = data["d1_lbl"]["multiclass_head"]["cv_5fold"]["oof_per_class"]

    classes = ["Normal", "Stealing", "Fighting", "Sleeping_On_Duty", "Fallen_Person", "Unauthorized_Access"]
    v_base = [float(base_pc[c]["f1"]) * 100.0 for c in classes]
    v_all = [float(all_pc[c]["f1"]) * 100.0 for c in classes]
    v_lbl = [float(lbl_pc[c]["f1"]) * 100.0 for c in classes]
    xlabels = [f"{c}\n(n={lbl_pc[c]['support']})" for c in classes]

    x = np.arange(len(classes))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10.0, 4.8), dpi=180)
    ax.bar(x - w, v_base, width=w, color="#94a3b8", label="Baseline Single-Split Val F1")
    ax.bar(x, v_all, width=w, color="#38bdf8", label="Overhaul 5-Fold OOF (w/ 406 Unknown)")
    bars_lbl = ax.bar(x + w, v_lbl, width=w, color="#0f766e", label="Overhaul 5-Fold OOF (--exclude-unknown)")

    for bar, val in zip(bars_lbl, v_lbl):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Per-Class F1 (%)")
    ax.set_title(
        f"Data_stec (D1) Per-Label Overhaul — Zero-Shot AUC: "
        f"{data['d1_base']['zero_shot_video_auc']*100:.2f}% → {data['d1_lbl']['zero_shot_video_auc']*100:.2f}%"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> list[Path]:
    """Generate all 4 v3b/XD/Data_stec benchmark figures and return written paths."""
    data = load_benchmark_series(results_dir)
    return [
        _plot_progression(data, out_dir / "06_headline_progression.png"),
        _plot_ucf_per_class(data, out_dir / "07_ucf_per_class_c1_vs_c3.png"),
        _plot_xd_per_class(data, out_dir / "08_xd_per_class_c1_vs_c3.png"),
        _plot_datastec_overhaul(data, out_dir / "09_datastec_d1_overhaul.png"),
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = p.parse_args(argv)
    paths = generate_all_figures(Path(args.results_dir), Path(args.out_dir))
    for path in paths:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
