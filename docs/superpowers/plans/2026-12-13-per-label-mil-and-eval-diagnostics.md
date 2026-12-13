# Per-Label MIL Upgrades & C1/C3 Per-Label Diagnostics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Owner:** Thịnh (Parts 1 & 2). Part 3 (`Data_stec` overhaul) is split into its own independent handoff plan for Thành at `docs/superpowers/plans/2026-12-13-datastec-per-label-overhaul.md`.

**Goal:** Raise per-label frame-level AUC/AP on weak UCF-Crime (`Shoplifting` 0.606, `Arson` 0.609, `Explosion` 0.627, `RoadAccidents` 0.632, `Vandalism` 0.655, `Stealing` 0.749) and XD-Violence (`RoadAccidents` 0.677) classes without regressing CCTV headlines, and make every `C1`/`C3` evaluation run emit per-label AUC/AP tables automatically.

**Architecture:** First add a shared `vad/eval/per_class.py` module and wire it into `eval_temporal_mil.py` and `eval_c3_soft_vlm.py` so every run reports per-class video AUC, class-pooled micro AUC (class + all normal videos), and class-pooled micro AP. Then upgrade `TemporalMILModel` with backward-compatible optional first-order motion delta fusion (`use_motion_delta`), optional dataset-conditional FiLM modulation (`num_domains`), and burst-aware multi-scale MIL pooling (`top_k_fracs=(0.03, 0.0625, 0.125, 0.25)`), paired with inverse-sqrt class-balanced sampling in `train_temporal_mil.py`.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, pytest (`tests/vad_suite/`), frozen SigLIP 2-SO400M 2 fps `.npy` caches, NVIDIA GB10 for training/eval runs.

**Baseline Reference:** `notes/2026-12-11-xd-violence-joint-results.md` (`C1_joint_replay` UCF micro AUC 85.68%, XD micro AP 77.03%; `C3_joint` UCF micro AUC 88.68%, XD micro AP 76.11%).

## Global Constraints

- Python 3.10 compatible: use `from __future__ import annotations`, never `StrEnum`.
- Read CSV/JSON/text files with `encoding="utf-8-sig"`.
- Zero test-set tuning or leakage: all training/model selection uses `train_kb` and `val_tune`; verify with `python scripts/check_leakage.py --check-all`.
- Backward compatibility: existing checkpoints (`checkpoints/temporal_mil_*so400m*.pt`) without `use_motion_delta` or `num_domains` in `config` MUST still load and run identically via `load_mil_checkpoint()`.
- Tests live in `tests/vad_suite/`, never download models or require a GPU, and must reject hostile inputs (NaN/Inf, empty arrays, invalid domain IDs).
- JSON output must be written atomically with `allow_nan=False` (convert `NaN` to `None`).

## Review Focus

- **Single-frame / `T == 1` videos with `use_motion_delta=True`:** First-order difference `e_t - e_{t-1}` must yield zero delta for `t = 0` without indexing errors or NaN norms.
- **Multi-label XD-Violence videos in `compute_per_class_metrics`:** A video with `_label_B1-B2-0` (`Fighting|Shooting`) must be counted in *both* `Fighting` and `Shooting` class buckets, never dropped or mis-parsed as `"B1-B2"`.
- **Legacy checkpoint loading (`load_mil_checkpoint`):** Checkpoints saved before this plan lack `use_motion_delta`, `num_domains`, and `domain_to_idx` in `config`; `load_mil_checkpoint` must default them to `False` / `0` / `{}` and load cleanly with `strict=True`.
- **Unknown `domain_id` at inference (e.g. `Data_stec` evaluated on a 2-domain UCF+XD checkpoint):** `score_embeddings_mil` must map unknown/CCTV domains to the configured fallback domain (`ucf_crime` / `0`) rather than crashing with an out-of-range embedding index.
- **Class with zero anomalous frames or zero normal videos in `compute_per_class_metrics`:** Must return `None` (JSON `null`) for undefined AUC/AP rather than `NaN` (which would crash `json.dump(..., allow_nan=False)`).

---

### Task 1: Shared Per-Label Evaluation Module (`vad/eval/per_class.py`)

**Files:**
- Create: `vad/eval/per_class.py`
- Test: `tests/vad_suite/test_per_class_eval.py`

**Interfaces:**
- Consumes: `vad.eval.metrics.fast_frame_level_auc`, `vad.eval.metrics.fast_frame_level_ap`, `vad.datasets.xd_violence.parse_xd_filename_labels`, `vad.datasets.xd_violence.is_xd_normal`.
- Produces:
  - `extract_video_classes(video_id: str, dataset: str) -> list[str]`
  - `compute_per_class_metrics(video_ids: Sequence[str], frame_scores_pv: Sequence[np.ndarray], labels_pv: Sequence[np.ndarray], dataset: str) -> dict[str, dict[str, Any]]`
  - `format_per_class_table(per_class: dict[str, dict[str, Any]]) -> str`

- [ ] **Step 1: Write the failing test**

Create `tests/vad_suite/test_per_class_eval.py`:

```python
from __future__ import annotations

import json
import numpy as np
import pytest

from vad.eval.per_class import (
    compute_per_class_metrics,
    extract_video_classes,
    format_per_class_table,
)


def test_extract_video_classes_ucf_and_xd():
    assert extract_video_classes("Shoplifting031_x264", "ucf_crime") == ["Shoplifting"]
    assert extract_video_classes("Normal_Videos_015_x264", "ucf_crime") == ["Normal"]
    assert extract_video_classes("v=abc_label_B1-B2-0", "xd_violence") == ["Fighting", "Shooting"]
    assert extract_video_classes("v=xyz_label_A", "xd_violence") == ["Normal"]


def test_compute_per_class_metrics_multilabel_and_normal_pooling():
    vids = ["v=1_label_B1-B2-0", "v=2_label_B6-0-0", "v=3_label_A"]
    scores = [
        np.array([0.1, 0.9, 0.9, 0.2], dtype=np.float32),
        np.array([0.2, 0.3, 0.8, 0.7], dtype=np.float32),
        np.array([0.05, 0.1, 0.15, 0.2], dtype=np.float32),
    ]
    labels = [
        np.array([0, 1, 1, 0], dtype=np.int8),
        np.array([0, 0, 1, 1], dtype=np.int8),
        np.array([0, 0, 0, 0], dtype=np.int8),
    ]
    res = compute_per_class_metrics(vids, scores, labels, dataset="xd_violence")
    assert set(res.keys()) == {"Fighting", "Shooting", "RoadAccidents"}
    # Multi-label video v=1 contributes to both Fighting and Shooting
    assert res["Fighting"]["n_videos"] == 1
    assert res["Shooting"]["n_videos"] == 1
    assert res["Fighting"]["mean_video_auc"] == pytest.approx(1.0)
    assert res["Fighting"]["pooled_auc_with_normals"] == pytest.approx(1.0)
    assert res["RoadAccidents"]["pooled_ap_with_normals"] == pytest.approx(1.0)
    # Must be strict JSON-serializable (no NaN)
    json.dumps(res, allow_nan=False)


def test_compute_per_class_metrics_degenerate_class_returns_none_not_nan():
    vids = ["Arson001_x264", "Normal_Videos_001_x264"]
    scores = [np.array([0.5, 0.5], dtype=np.float32), np.array([0.1, 0.2], dtype=np.float32)]
    labels = [np.array([0, 0], dtype=np.int8), np.array([0, 0], dtype=np.int8)]
    res = compute_per_class_metrics(vids, scores, labels, dataset="ucf_crime")
    assert res["Arson"]["mean_video_auc"] is None
    assert res["Arson"]["pooled_auc_with_normals"] is None
    assert res["Arson"]["pooled_ap_with_normals"] is None
    json.dumps(res, allow_nan=False)


def test_format_per_class_table_contains_class_names():
    per_class = {
        "Shoplifting": {
            "n_videos": 21,
            "mean_video_auc": 0.6061,
            "pooled_auc_with_normals": 0.7812,
            "pooled_ap_with_normals": 0.2145,
        }
    }
    txt = format_per_class_table(per_class)
    assert "Shoplifting" in txt
    assert "60.61" in txt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_per_class_eval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vad.eval.per_class'`

- [ ] **Step 3: Implement `vad/eval/per_class.py`**

Implement `extract_video_classes(video_id: str, dataset: str) -> list[str]`, `compute_per_class_metrics(...) -> dict[str, dict[str, Any]]`, and `format_per_class_table(per_class: dict[str, dict[str, Any]]) -> str`:
- For `dataset == "ucf_crime"`: return `["Normal"]` if `"Normal"` in `video_id`, else `[re.match(r"^([A-Za-z]+)", video_id).group(1)]`.
- For `dataset == "xd_violence"`: return `["Normal"]` if `is_xd_normal(video_id)` else `list(parse_xd_filename_labels(video_id))`.
- For each non-`"Normal"` class `c`:
  - `n_videos`: count of videos tagged with `c`.
  - `mean_video_auc`: mean of non-NaN per-video `fast_frame_level_auc([s], [y])` across videos in `c` (`None` if none defined).
  - `pooled_auc_with_normals`: `fast_frame_level_auc` over all videos in `c` + all `"Normal"` videos (`None` if NaN).
  - `pooled_ap_with_normals`: `fast_frame_level_ap` over all videos in `c` + all `"Normal"` videos (`None` if NaN).
- Sort output keys ascending by `mean_video_auc` (treating `None` as `-1.0`) so worst-performing classes print first in `format_per_class_table`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_per_class_eval.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add vad/eval/per_class.py tests/vad_suite/test_per_class_eval.py
git commit -m "feat(eval): add shared per-class AUC/AP breakdown module"
```

---

### Task 2: Wire Per-Label Diagnostics into `C1` (`eval_temporal_mil.py`) and `C3` (`eval_c3_soft_vlm.py`)

**Files:**
- Modify: `scripts/eval_temporal_mil.py:345-410`
- Modify: `scripts/eval_c3_soft_vlm.py:240-265`
- Test: `tests/vad_suite/test_per_class_eval.py` (extend)

**Interfaces:**
- Consumes: `vad.eval.per_class.compute_per_class_metrics`, `vad.eval.per_class.format_per_class_table`.
- Produces:
  - `eval_temporal_mil.py` result JSON gains `"per_class": dict[str, dict[str, Any]]` and prints `format_per_class_table(res["per_class"])`.
  - `eval_c3_soft_vlm.py` result JSON gains `"per_video": list[dict[str, Any]]` and `"per_class": dict[str, dict[str, Any]]` and prints `format_per_class_table(res["per_class"])`.

- [ ] **Step 1: Write the failing test**

Append to `tests/vad_suite/test_per_class_eval.py`:

```python
def test_c1_and_c3_eval_emit_per_class_key(tmp_path, monkeypatch):
    import torch
    from scripts.eval_temporal_mil import evaluate_temporal_mil
    from vad.datasets.ucf_crime import Annotation
    from vad.embed.cache import save_embeddings
    from vad.models.temporal_mil import TemporalMILModel

    cache_dir = tmp_path / "cache"
    for vid in ("Shoplifting001_x264", "Normal_Videos_001_x264"):
        save_embeddings("fake/siglip2", vid, 2.0, np.ones((10, 16), dtype=np.float16), cache_dir)
    rows = [
        {"video_id": "Shoplifting001_x264", "fps": 30.0, "n_frames": 150},
        {"video_id": "Normal_Videos_001_x264", "fps": 30.0, "n_frames": 150},
    ]
    anns = {
        "Shoplifting001_x264": Annotation("Shoplifting001_x264", "Shoplifting", [(30, 90)]),
        "Normal_Videos_001_x264": Annotation("Normal_Videos_001_x264", "Normal", []),
    }
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0).eval()
    res = evaluate_temporal_mil(
        model, rows, anns, model_id="fake/siglip2", sample_fps=2.0,
        cache_dir=cache_dir, n_bootstraps=10, dataset="ucf_crime",
    )
    assert "per_class" in res
    assert "Shoplifting" in res["per_class"]
    assert res["per_class"]["Shoplifting"]["n_videos"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_per_class_eval.py::test_c1_and_c3_eval_emit_per_class_key -v`
Expected: FAIL with `AssertionError: assert 'per_class' in res`

- [ ] **Step 3: Wire `compute_per_class_metrics` into `scripts/eval_temporal_mil.py` and `scripts/eval_c3_soft_vlm.py`**

- In `scripts/eval_temporal_mil.py`: inside `evaluate_temporal_mil()`, compute `per_class = compute_per_class_metrics([r["video_id"] for r in rows], frame_scores_pv, labels_pv, dataset=dataset)` and include `"per_class": per_class` in the returned dict; print `format_per_class_table(res["per_class"])` in `main()`.
- In `scripts/eval_c3_soft_vlm.py`: inside `evaluate_c3_soft_vlm()`, build `per_video` (matching `eval_temporal_mil.py` schema: `video_id`, `n_frames`, `n_anomalous_frames`, `auc`) and `per_class = compute_per_class_metrics([r["video_id"] for r in test_rows], frame_scores_pv, labels_pv, dataset=dataset)`, include both in the returned dict, and print `format_per_class_table(res["per_class"])` in `main()`.

- [ ] **Step 4: Run test suite to verify pass and no regressions**

Run: `python -m pytest tests/vad_suite/test_per_class_eval.py tests/vad_suite/test_eval_temporal_mil.py tests/vad_suite/test_c2_c3_scripts.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_temporal_mil.py scripts/eval_c3_soft_vlm.py tests/vad_suite/test_per_class_eval.py
git commit -m "feat(eval): emit per-class AUC/AP breakdown in C1 and C3 evaluation"
```

---

### Task 3: Motion-Delta Fusion, Domain-Conditional FiLM & Burst-Aware Multi-K MIL in `TemporalMILModel`

**Files:**
- Modify: `vad/models/temporal_mil.py:51-182`
- Modify: `scripts/eval_temporal_mil.py:73-165` (`load_mil_checkpoint`, `score_embeddings_mil`)
- Test: `tests/vad_suite/test_temporal_mil.py` (extend)

**Interfaces:**
- Produces:
  - `TemporalMILModel.__init__(..., use_motion_delta: bool = False, num_domains: int = 0)`
  - `TemporalMILModel.forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, domain_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]`
  - `multiscale_mil_bce_loss(..., top_k_fracs: tuple[float, ...] = (0.03, 0.0625, 0.125, 0.25))` (backward-compatible default override via parameter)
  - `score_embeddings_mil(..., domain_id: int | None = None)`
  - `load_mil_checkpoint` reads `use_motion_delta`, `num_domains`, `domain_to_idx` from checkpoint `config` with legacy defaults (`False`, `0`, `{}`).

- [ ] **Step 1: Write the failing tests**

Append to `tests/vad_suite/test_temporal_mil.py`:

```python
def test_temporal_mil_motion_delta_and_single_frame():
    model = TemporalMILModel(in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0, use_motion_delta=True)
    # T=1 edge case: delta must be zero without indexing crash or NaN
    x1 = torch.randn(2, 1, 32)
    logits1, aligned1 = model(x1)
    assert logits1.shape == (2, 1)
    assert aligned1.shape == (2, 1, 32)
    assert torch.isfinite(logits1).all() and torch.isfinite(aligned1).all()

    # T=8 sequence: changing motion delta must change logits
    x_static = x1.repeat(1, 8, 1)
    x_moving = torch.randn(2, 8, 32)
    l_static, _ = model(x_static)
    l_moving, _ = model(x_moving)
    assert not torch.allclose(l_static, l_moving)


def test_temporal_mil_domain_film_conditioning():
    model = TemporalMILModel(in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0, num_domains=2)
    # Perturb domain FiLM weights so domains diverge
    with torch.no_grad():
        model.domain_gamma.weight[1].fill_(0.5)
        model.domain_beta.weight[1].fill_(0.25)
    x = torch.randn(2, 6, 32)
    l0, _ = model(x, domain_ids=torch.tensor([0, 0]))
    l1, _ = model(x, domain_ids=torch.tensor([1, 1]))
    assert not torch.allclose(l0, l1)
    # Out-of-range domain_id raises ValueError
    with pytest.raises(ValueError):
        model(x, domain_ids=torch.tensor([2, 0]))


def test_load_mil_checkpoint_legacy_compatibility(tmp_path):
    from scripts.eval_temporal_mil import load_mil_checkpoint, score_embeddings_mil

    legacy_model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    ckpt_path = tmp_path / "legacy.pt"
    torch.save({"state_dict": legacy_model.state_dict(), "config": {"in_dim": 16, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0}}, ckpt_path)
    loaded, cfg = load_mil_checkpoint(ckpt_path, device="cpu")
    assert loaded.use_motion_delta is False
    assert loaded.num_domains == 0
    probs = score_embeddings_mil(loaded, np.ones((5, 16), dtype=np.float32), debias_beta=0.0)
    assert probs.shape == (5,)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_temporal_mil.py -v`
Expected: FAIL with `TypeError: TemporalMILModel.__init__() got an unexpected keyword argument 'use_motion_delta'`

- [ ] **Step 3: Implement motion-delta fusion, domain FiLM, and checkpoint compatibility**

In `vad/models/temporal_mil.py`:
- Add `use_motion_delta: bool = False` and `num_domains: int = 0` to `TemporalMILModel.__init__`:
  - When `use_motion_delta=True`: add `self.delta_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))` and learnable `self.delta_gate = nn.Parameter(torch.tensor(0.2))`. In `forward`: compute `delta = torch.zeros_like(x); if x.shape[1] > 1: delta[:, 1:] = x[:, 1:] - x[:, :-1]`, then `h = self.in_proj(x) + self.delta_gate * self.delta_proj(delta)`.
  - When `num_domains > 0`: add `self.domain_gamma = nn.Embedding(num_domains, hidden_dim)` (zero-init) and `self.domain_beta = nn.Embedding(num_domains, hidden_dim)` (zero-init). In `forward`: if `domain_ids is not None`, validate `0 <= domain_ids < num_domains` (else raise `ValueError`) and apply `h = h * (1.0 + self.domain_gamma(domain_ids).unsqueeze(1)) + self.domain_beta(domain_ids).unsqueeze(1)` right before `self.c_head` (identity at init so warm-starting works cleanly).
- Update `multiscale_mil_bce_loss` default `top_k_fracs` to `(0.03, 0.0625, 0.125, 0.25)` so short-burst events (`Explosion`, `RoadAccidents`, `Shoplifting`) get a 3% top-k term.
- In `scripts/eval_temporal_mil.py`:
  - `load_mil_checkpoint`: pass `use_motion_delta=bool(cfg.get("use_motion_delta", False))` and `num_domains=int(cfg.get("num_domains", 0))`.
  - `score_embeddings_mil`: accept `domain_id: int | None = None`; if `model.num_domains > 0`, clamp/fallback unknown `domain_id` to `0` (`ucf_crime`/CCTV default) and pass `domain_ids=torch.tensor([resolved_id], device=dev)` to `model(...)`.
  - `evaluate_temporal_mil`: pass `domain_id=cfg_domain_to_idx.get(dataset, 0)` when `model.num_domains > 0`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/vad_suite/test_temporal_mil.py tests/vad_suite/test_eval_temporal_mil.py tests/vad_suite/test_joint_temporal_mil.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add vad/models/temporal_mil.py scripts/eval_temporal_mil.py tests/vad_suite/test_temporal_mil.py
git commit -m "feat(mil): add motion-delta fusion, domain FiLM conditioning, and 3% burst top-k"
```

---

### Task 4: Class-Balanced Sampling & Per-Class Validation Tracking in `train_temporal_mil.py`

**Files:**
- Modify: `scripts/train_temporal_mil.py:107-440`
- Test: `tests/vad_suite/test_joint_temporal_mil.py` (extend)

**Interfaces:**
- Produces:
  - `build_class_balanced_sampler(datasets: Sequence[str], multihots: Sequence[np.ndarray], dataset_weights: dict[str, float] | None = None, class_power: float = 0.5, seed: int = 42) -> WeightedRandomSampler`
  - New CLI flags on `scripts/train_temporal_mil.py`: `--balance-classes`, `--class-balance-power` (default `0.5`), `--use-motion-delta`, `--domain-film`, `--top-k-fracs` (default `"0.03,0.0625,0.125,0.25"`).
  - Checkpoint `config` persists `use_motion_delta`, `num_domains`, `domain_to_idx` (`{"ucf_crime": 0, "xd_violence": 1}`).

- [ ] **Step 1: Write the failing test**

Append to `tests/vad_suite/test_joint_temporal_mil.py`:

```python
def test_build_class_balanced_sampler_boosts_rare_classes():
    from scripts.train_temporal_mil import build_class_balanced_sampler

    # 90 Fighting videos + 10 Shoplifting videos in ucf_crime
    datasets = ["ucf_crime"] * 100
    mh = []
    for i in range(90):
        v = np.zeros(15, dtype=np.float32)
        v[7] = 1.0  # Fighting
        mh.append(v)
    for i in range(10):
        v = np.zeros(15, dtype=np.float32)
        v[11] = 1.0  # Shoplifting
        mh.append(v)
    sampler = build_class_balanced_sampler(datasets, mh, class_power=0.5, seed=42)
    w = sampler.weights.numpy()
    # Inverse-sqrt ratio: sqrt(90/10) == 3.0
    assert w[90] / w[0] == pytest.approx(3.0, rel=1e-4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_joint_temporal_mil.py::test_build_class_balanced_sampler_boosts_rare_classes -v`
Expected: FAIL with `ImportError: cannot import name 'build_class_balanced_sampler'`

- [ ] **Step 3: Implement `build_class_balanced_sampler` and wire new flags into `train_temporal_mil.py`**

- Compute per-(dataset, class) video counts; for each item `i`, compute raw class weight `max_{c: multihot[i, c] > 0} (count[ds, c] ** -class_power)` (fallback `1.0` if all-zero multihot), then normalize weights within each dataset so total probability mass per dataset matches `target_share[ds]` (preserving 50/50 or 80/20 dataset balance while lifting rare classes like `Shoplifting`, `Arson`, `Vandalism`, `Stealing`, `Abuse`).
- Wire `--use-motion-delta`, `--domain-film`, `--balance-classes`, `--class-balance-power`, `--top-k-fracs` into `main()`.
- When `--domain-film` is set, map `domain_to_idx = {"ucf_crime": 0, "xd_violence": 1}`, pass `domain_ids` during train and val forward passes, and save `num_domains=2`, `domain_to_idx` in checkpoint `config`.
- Update `eval_c3_soft_vlm.py` call site to pass `domain_id=ckpt_cfg.get("domain_to_idx", {}).get(dataset, 0)` when scoring embeddings.

- [ ] **Step 4: Run full test suite**

Run: `python -m pytest -q`
Expected: All tests pass (0 failures).

- [ ] **Step 5: Commit**

```bash
git add scripts/train_temporal_mil.py scripts/eval_c3_soft_vlm.py tests/vad_suite/test_joint_temporal_mil.py
git commit -m "feat(mil): add class-balanced sampler and motion-delta/FiLM training flags"
```

---

### Task 5: GB10 Training, Evaluation & Per-Label Verification Runbook

**Files:**
- Output artifacts (on GB10, then sync JSONs):
  - `checkpoints/temporal_mil_v3_joint_so400m.pt`
  - `results/eval_C1_v3_joint_ucf.json`
  - `results/eval_C1_v3_joint_xd.json`
  - `results/eval_C3_v3_joint_ucf.json`
  - `results/eval_C3_v3_joint_xd.json`
  - `notes/2026-12-13-per-label-mil-v3-results.md`

- [ ] **Step 1: Anti-leakage preflight**

Run on GB10:
```bash
python scripts/check_leakage.py --check-all
```
Expected: `OK: 0 leakage`

- [ ] **Step 2: Train `C1_v3_joint` (Stage-1 50/50 class-balanced + motion-delta + domain FiLM + 3% burst multi-k)**

```bash
python scripts/train_temporal_mil.py \
  --model google/siglip2-so400m-patch14-384 --fps 2 \
  --train-manifest manifests/ucf_train_kb.csv,manifests/xd_train_kb.csv \
  --val-manifest manifests/ucf_val_tune.csv \
  --extra-val-manifest manifests/xd_val_tune.csv \
  --debias-beta 0.5 --xd-debias-beta 0.0 \
  --balance-datasets --balance-classes --class-balance-power 0.5 \
  --use-motion-delta --domain-film \
  --multiscale --top-k-fracs 0.03,0.0625,0.125,0.25 \
  --text-align-weight 0.2 --epochs 35 --lr 1e-4 \
  --out checkpoints/temporal_mil_v3_joint_so400m.pt
```

- [ ] **Step 3: Evaluate `C1_v3_joint` on UCF-Crime & XD-Violence (check per-class tables)**

```bash
python scripts/eval_temporal_mil.py \
  --checkpoint checkpoints/temporal_mil_v3_joint_so400m.pt \
  --manifest manifests/ucf_test.csv \
  --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
  --dataset ucf_crime --debias-beta 0.5 \
  --out results/eval_C1_v3_joint_ucf.json

python scripts/eval_temporal_mil.py \
  --checkpoint checkpoints/temporal_mil_v3_joint_so400m.pt \
  --manifest manifests/xd_test.csv \
  --annotations datasets/xd_violence/annotations.txt \
  --dataset xd_violence --debias-beta 0.0 \
  --out results/eval_C1_v3_joint_xd.json
```

- [ ] **Step 4: Evaluate `C3_v3_joint` (reuses `verdict-cache`, prints per-class VLM delta)**

Run `scripts/eval_c3_soft_vlm.py` on UCF (`--prompt-domain cctv`) and XD (`--prompt-domain general`) with locked weights `0.85,0.0,0.15`, and compare `per_class` against `C1_v3_joint` to see exactly which labels `Qwen3-VL-8B` improves vs degrades.

- [ ] **Step 5: Record results in `notes/2026-12-13-per-label-mil-v3-results.md` and commit**

Target exit gates:
- UCF-Crime `C1` micro AUC `>= 87.53%` (recover CCTV dip via domain FiLM) and `C3` micro AUC `>= 88.68%`.
- UCF-Crime macro mean per-video AUC `>= 73.0%` (up from `68.81%`), with `Shoplifting`, `Arson`, `Explosion`, `RoadAccidents` each improving over `C1_joint_replay`.
- XD-Violence `C1` micro AP `>= 79.0%` (up from `77.03%`) and `RoadAccidents` mean video AUC `>= 72.0%` (up from `67.73%`).
