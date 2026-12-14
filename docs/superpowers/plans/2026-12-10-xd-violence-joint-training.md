# XD-Violence Joint Training & Multi-Benchmark Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add XD-Violence support and domain-balanced joint training (UCF-Crime + XD-Violence) across Tier-1 (`TemporalMIL` with multi-label `MIL-Align`), Tier-2 (source-tagged FAISS Multimodal RAG + `Riot` GraphRAG SOP + dataset-conditional `Qwen3-VL-8B` prompts), and locked multi-benchmark evaluation (UCF-Crime AUC, XD-Violence AP + AUC, `Data_stec` AUC).

**Architecture:** Introduce a dedicated `vad/datasets/xd_violence.py` parser and unified 15-class taxonomy (`Normal` + 13 UCF classes + `Riot`), extend `vad/eval/metrics.py` with vectorized tie-aware micro Average Precision and video-level bootstrap CI, upgrade `TemporalMIL` training with multi-positive `MIL-Align` and 50/50 dataset-balanced sampling (plus 80/20 mixed-replay guardrail), and add `source`-filtered FAISS retrieval + `prompt_domain` switching so UCF-Crime, XD-Violence, and `Data_stec` share one clean, leak-free pipeline.

**Tech Stack:** Python 3.10+, NumPy, PyTorch, FAISS (`IndexFlatIP`), NetworkX, PyYAML, OpenCV (`cv2`), pytest (CPU-only CI).

**Spec:** `docs/superpowers/specs/2026-12-10-xd-violence-joint-training-design.md`

## Global Constraints

- Python 3.10 compatible: `from __future__ import annotations`, no `StrEnum`, read all CSV/JSON/text with `utf-8-sig`.
- All unit tests in `tests/vad_suite/` run on CPU with zero GPU usage and zero model downloads (use synthetic embeddings, fake/injectable runners, and `tmp_path`).
- Never report frame-resampled bootstrap CIs; both ROC-AUC and AP CIs must resample over **videos**.
- Zero test-split leakage across `ucf_test` (290) and `xd_test` (800) in all training, `val_tune`, and RAG KB artifacts.
- Preserve 100% backward compatibility with existing CLI flags, legacy RAG indexes (without `normal_sources.json`), existing UCF-Crime checkpoints, and `RunResult` schema v1.
- Never silently skip missing embeddings, NaN/Inf arrays, or path-traversal `video_id`s (`/` or `..`).

## Review Focus

1. **Multi-label XD-Violence filenames with duplicate/unordered codes or `_label_A` variants:** `parse_xd_filename_labels` must deduplicate codes while preserving order, treat `_label_A` as `("Normal",)`, and raise `ValueError` on unknown codes (e.g. `B9`), empty `_label_`, or path-traversal `video_id`s.
2. **Tied scores and all-negative / single-class inputs in `average_precision` and `fast_frame_level_ap`:** Must match `sklearn`-style step-function AP identically on ties, return `NaN` when `n_pos == 0`, and raise `ValueError` on NaN/Inf or length mismatch.
3. **Legacy `MultimodalRAGStore` directories missing `normal_sources.json`:** `MultimodalRAGStore.load` must default `normal_sources` to `["ucf_train_kb"] * normal_vis.ntotal` and raise `ValueError` if `allowed_sources` filters out 100% of abnormal or normal vectors.
4. **Single-label UCF vs. multi-label XD videos in the same `train_temporal_mil.py` batch:** `multilabel_mil_align_text_loss` must produce the exact same scalar loss as `mil_align_text_loss` on single-label batches, skip all-zero multi-hot rows cleanly, and never emit `NaN` when a batch has zero labeled videos.
5. **Variable native FPS in XD-Violence evaluation (`24` vs `25` vs `30` fps):** `eval_temporal_mil.py --dataset xd_violence` must use each video's manifest `fps` and `n_frames` (not hardcoded `30.0`) when expanding 2 fps snippet scores and converting `[start, end]` inclusive frame intervals to seconds.

---

## File Structure

- **Create:** `vad/datasets/xd_violence.py` — XD-Violence label mapping, unified 15-class tuple, filename multi-label parser, `annotations.txt` parser, `load_xd_gt`.
- **Modify:** `vad/types.py` — Add `EventType.RIOT = "Riot"` and alias matching in `EventType.from_label`.
- **Modify:** `vad/eval/metrics.py` — Add `average_precision`, `_ap_from_groups`, `fast_frame_level_ap`, `fast_video_bootstrap_ap_ci`.
- **Create:** `scripts/prepare_xd_manifest.py` — Build `manifests/xd_train.csv` and `manifests/xd_test.csv` with probed `fps`/`n_frames` and `labels`, plus optional `annotations.txt` cross-check.
- **Modify:** `scripts/check_leakage.py` — Dataset-aware stratification (`ucf_crime` + `xd_violence`) and `--check-all` multi-dataset leakage gate.
- **Modify:** `vad/models/temporal_mil.py` — Add `multilabel_mil_align_text_loss`.
- **Modify:** `scripts/train_temporal_mil.py` — Multi-manifest loading, 50/50 dataset-balanced sampling (`--balance-datasets`, `--dataset-weights`), dataset-aware `--xd-debias-beta`, domain-neutral 15-class prompts, dual-val checkpoint selection (`--extra-val-manifest`), and `--init-checkpoint` for Stage-2 80/20 replay.
- **Modify:** `configs/graphrag_sop.yaml` — Add `Riot` event cues, `confused_with`, escalations, and bilingual EN/VI SOPs.
- **Modify:** `vad/rag/store.py` — Persist/load `normal_sources.json`, add `allowed_sources` filtering to `score_contrastive` and `retrieve_precedents`.
- **Modify:** `scripts/mine_rag_kb.py` — Multi-manifest `--train-kb` / `--test-manifest`, XD-Violence class inference, per-dataset normal clustering with `normal_sources`.
- **Modify:** `vad/verify/qwen3_soft.py` — Add `prompt_domain: str = "cctv"` (`"cctv"` | `"general"`).
- **Modify:** `scripts/caption_rag_kb.py` — Add `--prompt-domain {cctv,general,auto}` (in `auto`, uses `"general"` for `source="xd_train_kb"` and `"cctv"` otherwise).
- **Modify:** `scripts/eval_temporal_mil.py`, `scripts/eval_c2_rag.py`, `scripts/eval_c3_soft_vlm.py` — Add `--dataset {ucf_crime,xd_violence}`, AP + bootstrap CI reporting, dataset-aware `debias_beta`, `--allowed-sources`, and `--prompt-domain`.
- **Tests (Create):** `tests/vad_suite/test_xd_violence.py`, `tests/vad_suite/test_metrics_ap.py`, `tests/vad_suite/test_xd_manifest_and_leakage.py`, `tests/vad_suite/test_joint_temporal_mil.py`, `tests/vad_suite/test_rag_sources_and_riot.py`, `tests/vad_suite/test_prompt_domain.py`, `tests/vad_suite/test_eval_xd_pipeline.py`.

---

### Task 1: XD-Violence Dataset Parser & `EventType.RIOT`

**Files:**
- Modify: `vad/types.py:13-42`
- Create: `vad/datasets/xd_violence.py`
- Test: `tests/vad_suite/test_xd_violence.py`

**Interfaces:**
- Consumes: `vad.types.EventType`, `vad.datasets.ucf_crime.frame_labels`
- Produces:
  - `EventType.RIOT = "Riot"` in `vad/types.py`
  - `UNIFIED_CLASSES: tuple[str, ...]` (15 classes: `Normal` + 13 UCF classes + `Riot`) in `vad/datasets/xd_violence.py`
  - `XD_CODE_TO_CLASS: dict[str, str]` (`A->Normal, B1->Fighting, B2->Shooting, B4->Riot, B5->Abuse, B6->RoadAccidents, G->Explosion`)
  - `XDAnnotation(video_id: str, labels: tuple[str, ...], segments: tuple[tuple[int, int], ...])`
  - `parse_xd_filename_labels(video_id: str) -> tuple[str, ...]`
  - `is_xd_normal(video_id: str) -> bool`
  - `parse_xd_annotation_line(line: str) -> XDAnnotation | None`
  - `load_xd_annotations(path: str | Path) -> dict[str, XDAnnotation]`
  - `load_xd_gt(annotations: dict[str, XDAnnotation], video_id: str, n_frames: int) -> np.ndarray`

- [ ] **Step 1: Write the failing tests in `tests/vad_suite/test_xd_violence.py`**

```python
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
    assert is_xd_normal("Clip_label_B4-0-0") is False


@pytest.mark.parametrize("bad", ["no_label_suffix", "x_label_", "x_label_B9-0-0", "../evil_label_A", "a/b_label_A"])
def test_parse_xd_filename_labels_rejects_malformed_and_paths(bad):
    with pytest.raises(ValueError):
        parse_xd_filename_labels(bad)


def test_parse_xd_annotation_line_and_load_gt(tmp_path):
    assert parse_xd_annotation_line("   \n") is None
    ann = parse_xd_annotation_line("Clip_label_B1-B2-0 10 20 50 60")
    assert ann == XDAnnotation(video_id="Clip_label_B1-B2-0", labels=("Fighting", "Shooting"), segments=((10, 20), (50, 60)))

    with pytest.raises(ValueError):
        parse_xd_annotation_line("Clip_label_B1-0-0 10 20 50")  # odd frame count
    with pytest.raises(ValueError):
        parse_xd_annotation_line("Clip_label_B1-0-0 30 20")  # end < start

    p = tmp_path / "annotations.txt"
    p.write_text("\ufeffClip_label_B1-0-0 2 4\n", encoding="utf-8")
    loaded = load_xd_annotations(p)
    y = load_xd_gt(loaded, "Clip_label_B1-0-0", n_frames=6)
    assert np.array_equal(y, np.array([False, False, True, True, True, False]))
    assert np.array_equal(load_xd_gt(loaded, "Normal_label_A", n_frames=4), np.zeros(4, dtype=bool))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_xd_violence.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vad.datasets.xd_violence'`

- [ ] **Step 3: Add `EventType.RIOT` in `vad/types.py` and implement `vad/datasets/xd_violence.py`**

In `vad/types.py`, add `RIOT = "Riot"` to `EventType` and map `("b4", "riot", "riots")` to `cls.RIOT` in `EventType.from_label`.
In `vad/datasets/xd_violence.py`, implement `UNIFIED_CLASSES`, `XD_CODE_TO_CLASS`, `XDAnnotation`, `parse_xd_filename_labels`, `is_xd_normal`, `parse_xd_annotation_line`, `load_xd_annotations`, and `load_xd_gt` (reusing `frame_labels` from `vad.datasets.ucf_crime`, reading with `utf-8-sig`, rejecting path separators `/` `\` `..`, stripping optional `.mp4` suffix).

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_xd_violence.py tests/vad_suite/test_types.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add vad/types.py vad/datasets/xd_violence.py tests/vad_suite/test_xd_violence.py
git commit -m "feat(datasets): add XD-Violence parser, unified 15-class taxonomy, and EventType.RIOT"
```

---

### Task 2: Micro Frame-Level Average Precision & Video-Level Bootstrap CI

**Files:**
- Modify: `vad/eval/metrics.py:124-165`
- Test: `tests/vad_suite/test_metrics_ap.py`

**Interfaces:**
- Consumes: `vad.eval.metrics._concat_checked`, `vad.eval.metrics._percentile`
- Produces:
  - `average_precision(scores: Sequence[float], labels: Sequence[bool]) -> float`
  - `fast_frame_level_ap(scores_per_video: Sequence[np.ndarray], labels_per_video: Sequence[np.ndarray]) -> float`
  - `fast_video_bootstrap_ap_ci(scores_per_video: Sequence[np.ndarray], labels_per_video: Sequence[np.ndarray], n_bootstraps: int = 1000, ci: float = 0.95, seed: int = 42) -> tuple[float, float]`

- [ ] **Step 1: Write the failing tests in `tests/vad_suite/test_metrics_ap.py`**

```python
import math
import numpy as np
import pytest
from vad.eval.metrics import (
    average_precision,
    fast_frame_level_ap,
    fast_video_bootstrap_ap_ci,
)


def test_average_precision_perfect_and_ties():
    assert average_precision([0.1, 0.4, 0.8, 0.9], [False, False, True, True]) == pytest.approx(1.0)
    # Tied scores: group of [pos, neg] at 0.5 -> precision = 0.5, recall = 1.0 -> AP = 0.5
    assert average_precision([0.5, 0.5], [True, False]) == pytest.approx(0.5)
    # Mixed: scores [0.9(T), 0.5(T), 0.5(F), 0.1(F)] -> thresholds 0.9 (P=1, dR=0.5), 0.5 (P=2/3, dR=0.5) -> 5/6
    assert average_precision([0.1, 0.5, 0.5, 0.9], [False, True, False, True]) == pytest.approx(5.0 / 6.0)
    assert math.isnan(average_precision([0.1, 0.2], [False, False]))


def test_fast_frame_level_ap_matches_scalar_and_rejects_nan():
    s = [np.array([0.1, 0.5, 0.9]), np.array([0.5, 0.2])]
    y = [np.array([False, True, True]), np.array([False, False])]
    expected = average_precision(np.concatenate(s).tolist(), np.concatenate(y).tolist())
    assert fast_frame_level_ap(s, y) == pytest.approx(expected)

    with pytest.raises(ValueError):
        fast_frame_level_ap([np.array([np.nan, 0.2])], [np.array([True, False])])


def test_fast_video_bootstrap_ap_ci_deterministic_and_bounded():
    s = [np.array([0.1, 0.2, 0.9]), np.array([0.2, 0.8]), np.array([0.1, 0.3]), np.array([0.4, 0.7])]
    y = [np.array([False, False, True]), np.array([False, True]), np.array([False, False]), np.array([False, True])]
    lo1, hi1 = fast_video_bootstrap_ap_ci(s, y, n_bootstraps=200, seed=7)
    lo2, hi2 = fast_video_bootstrap_ap_ci(s, y, n_bootstraps=200, seed=7)
    assert (lo1, hi1) == (lo2, hi2)
    assert 0.0 <= lo1 <= hi1 <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_metrics_ap.py -v`
Expected: FAIL with `ImportError: cannot import name 'average_precision'`

- [ ] **Step 3: Implement `average_precision`, `_ap_from_groups`, `fast_frame_level_ap`, and `fast_video_bootstrap_ap_ci` in `vad/eval/metrics.py`**

Algorithm for `_ap_from_groups(group_pos, group_neg)` (groups ordered ascending by score, matching `np.unique` inverse indices):
- Reverse both arrays (descending score order): `pos_desc = group_pos[::-1]`, `neg_desc = group_neg[::-1]`.
- `n_pos = float(pos_desc.sum())`; if `n_pos == 0.0` return `float("nan")`.
- `tp = np.cumsum(pos_desc)`, `fp = np.cumsum(neg_desc)`.
- `denom = tp + fp`, `precision = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)`.
- `return float((pos_desc * precision).sum() / n_pos)`.
Reuse this helper in both `fast_frame_level_ap` and `fast_video_bootstrap_ap_ci` (mirroring `fast_video_bootstrap_auc_ci` exactly, resampling **videos**).

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_metrics_ap.py tests/vad_suite/test_metrics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add vad/eval/metrics.py tests/vad_suite/test_metrics_ap.py
git commit -m "feat(eval): add tie-aware micro frame-level Average Precision and video-level bootstrap CI"
```

---

### Task 3: XD-Violence Manifest Builder & Multi-Dataset Anti-Leakage Gate

**Files:**
- Create: `scripts/prepare_xd_manifest.py`
- Modify: `scripts/check_leakage.py:29-131`
- Test: `tests/vad_suite/test_xd_manifest_and_leakage.py`

**Interfaces:**
- Consumes: `vad.datasets.xd_violence.parse_xd_filename_labels`, `vad.datasets.xd_violence.load_xd_annotations`, `vad.io.video.probe_video`
- Produces:
  - `build_xd_manifest(video_dir: Path, split: str, out_csv: Path, repo_root: Path, probe: bool = True, annotations_path: Path | None = None) -> int` in `scripts/prepare_xd_manifest.py` — writes CSV columns `video_id,path,dataset,split,n_frames,fps,labels` (with `dataset="xd_violence"`, `labels="|".join(parsed_labels)`).
  - Updated `check_leakage.py`: `_class_from_row(row)` handles `dataset == "xd_violence"` by using `row["labels"].split("|")[0]` (or `parse_xd_filename_labels(row["video_id"])[0]`), and `check_all_leakage(manifest_dir: Path) -> None` checks zero overlap across all existing `ucf_*` and `xd_*` manifests (`--check-all`).

- [ ] **Step 1: Write the failing tests in `tests/vad_suite/test_xd_manifest_and_leakage.py`**

```python
import csv
import pytest
from scripts.check_leakage import check_all_leakage, check_leakage, make_splits
from scripts.prepare_xd_manifest import build_xd_manifest


def test_build_xd_manifest_and_split_zero_leakage(tmp_path):
    train_dir = tmp_path / "datasets" / "xd_violence" / "train"
    test_dir = tmp_path / "datasets" / "xd_violence" / "test"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    for i in range(6):
        (train_dir / f"vid_norm_{i}_label_A.mp4").write_bytes(b"")
        (train_dir / f"vid_fight_{i}_label_B1-0-0.mp4").write_bytes(b"")
        (train_dir / f"vid_multi_{i}_label_B2-B4-0.mp4").write_bytes(b"")
    (test_dir / "test_norm_label_A.mp4").write_bytes(b"")
    (test_dir / "test_shoot_label_B2-0-0.mp4").write_bytes(b"")

    ann = tmp_path / "annotations.txt"
    ann.write_text("test_shoot_label_B2-0-0 5 20\n", encoding="utf-8")

    tr_csv = tmp_path / "manifests" / "xd_train.csv"
    te_csv = tmp_path / "manifests" / "xd_test.csv"
    assert build_xd_manifest(train_dir, "train", tr_csv, repo_root=tmp_path, probe=False) == 18
    assert build_xd_manifest(test_dir, "test", te_csv, repo_root=tmp_path, probe=False, annotations_path=ann) == 2

    with open(tr_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["dataset"] == "xd_violence"
    assert any(r["labels"] == "Shooting|Riot" for r in rows)

    kb_csv = tmp_path / "manifests" / "xd_train_kb.csv"
    val_csv = tmp_path / "manifests" / "xd_val_tune.csv"
    n_kb, n_val = make_splits(tr_csv, te_csv, kb_csv, val_csv, val_frac=0.16)
    assert n_kb + n_val == 18 and n_val >= 3
    check_leakage(te_csv, kb_csv, val_csv)


def test_build_xd_manifest_raises_on_missing_annotated_video(tmp_path):
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    (test_dir / "present_label_A.mp4").write_bytes(b"")
    ann = tmp_path / "annotations.txt"
    ann.write_text("missing_label_B1-0-0 1 10\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing_label_B1-0-0"):
        build_xd_manifest(test_dir, "test", tmp_path / "out.csv", repo_root=tmp_path, probe=False, annotations_path=ann)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_xd_manifest_and_leakage.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.prepare_xd_manifest'`

- [ ] **Step 3: Implement `scripts/prepare_xd_manifest.py` and update `scripts/check_leakage.py`**

In `scripts/prepare_xd_manifest.py`: scan `*.mp4` sorted deterministically, validate `video_id`, parse `labels` via `parse_xd_filename_labels`, optionally probe `(n_frames, fps)` via `probe_video` (defaulting to `("", 24.0)` when `probe=False`), cross-check `annotations_path` if given (raise `ValueError` on any annotated video missing from directory), write relative POSIX paths with `--allow-absolute` opt-in and `--dry-run` support.
In `scripts/check_leakage.py`: update `_class_from_row` for `dataset == "xd_violence"` and add `check_all_leakage(manifest_dir)` + `--check-all` flag verifying zero overlap across all `ucf_*` and `xd_*` manifests.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_xd_manifest_and_leakage.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/prepare_xd_manifest.py scripts/check_leakage.py tests/vad_suite/test_xd_manifest_and_leakage.py
git commit -m "feat(scripts): add XD-Violence manifest builder and multi-dataset anti-leakage gate"
```

---

### Task 4: Multi-Label `MIL-Align` Loss & Domain-Balanced Joint Training

**Files:**
- Modify: `vad/models/temporal_mil.py:184-223`
- Modify: `scripts/train_temporal_mil.py:35-294`
- Test: `tests/vad_suite/test_joint_temporal_mil.py`

**Interfaces:**
- Consumes: `vad.datasets.xd_violence.UNIFIED_CLASSES`, `vad.datasets.xd_violence.parse_xd_filename_labels`, `vad.eval.metrics.average_precision`, `vad.eval.metrics.roc_auc`
- Produces:
  - `multilabel_mil_align_text_loss(logits: torch.Tensor, aligned: torch.Tensor, class_multihot: torch.Tensor, text_embs: torch.Tensor, mask: torch.Tensor | None = None, top_k_frac: float = 0.125, temperature: float = 0.07) -> torch.Tensor` in `vad/models/temporal_mil.py`
  - `build_dataset_sampler(datasets: Sequence[str], dataset_weights: dict[str, float] | None = None, seed: int = 42) -> WeightedRandomSampler` in `scripts/train_temporal_mil.py`
  - Updated `CachedVideoDataset` accepting `Sequence[Path]` manifests, returning `(embs, label, multihot_15, video_id, dataset)` and applying dataset-aware `debias_beta` (`debias_beta` for CCTV, `xd_debias_beta` for `xd_violence`)
  - New CLI flags in `scripts/train_temporal_mil.py`: `--train-manifest` (comma-separated supported), `--extra-val-manifest`, `--balance-datasets`, `--dataset-weights` (e.g. `ucf_crime=0.8,xd_violence=0.2`), `--xd-debias-beta` (default `0.0`), `--init-checkpoint`; checkpoint `config` persists `debias_beta_by_dataset` and `classes=UNIFIED_CLASSES`.

- [ ] **Step 1: Write the failing tests in `tests/vad_suite/test_joint_temporal_mil.py`**

```python
import csv
import numpy as np
import pytest
import torch
from scripts.train_temporal_mil import build_dataset_sampler, main as train_main
from vad.embed.cache import save_embeddings
from vad.models.temporal_mil import mil_align_text_loss, multilabel_mil_align_text_loss


def test_multilabel_mil_align_matches_single_label_and_handles_multihot():
    torch.manual_seed(0)
    logits = torch.randn(3, 10)
    aligned = torch.nn.functional.normalize(torch.randn(3, 10, 16), dim=-1)
    text_embs = torch.nn.functional.normalize(torch.randn(15, 16), dim=-1)
    cls_idx = torch.tensor([0, 7, 10], dtype=torch.long)
    multihot = torch.zeros(3, 15)
    multihot[0, 0] = 1.0
    multihot[1, 7] = 1.0
    multihot[2, 10] = 1.0

    l_single = mil_align_text_loss(logits, aligned, cls_idx, text_embs)
    l_multi = multilabel_mil_align_text_loss(logits, aligned, multihot, text_embs)
    assert torch.allclose(l_single, l_multi, atol=1e-5)

    # Multi-positive row (Fighting + Riot) and all-zero skipped row
    multihot[1, 14] = 1.0
    multihot[2] = 0.0
    l_mix = multilabel_mil_align_text_loss(logits, aligned, multihot, text_embs)
    assert torch.isfinite(l_mix) and l_mix.item() > 0.0

    # All-zero batch -> zero loss, finite
    l_empty = multilabel_mil_align_text_loss(logits, aligned, torch.zeros(3, 15), text_embs)
    assert l_empty.item() == 0.0


def test_build_dataset_sampler_balances_imbalanced_datasets():
    ds_list = ["ucf_crime"] * 10 + ["xd_violence"] * 90
    sampler = build_dataset_sampler(ds_list, seed=42)
    draws = [ds_list[i] for i in list(sampler)]
    ucf_frac = draws.count("ucf_crime") / len(draws)
    assert 0.35 <= ucf_frac <= 0.65


def test_joint_train_end_to_end_cpu_with_dual_val_and_init_ckpt(tmp_path):
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(1)
    ucf_rows, xd_rows = [], []
    for i in range(4):
        for vid, cls in ((f"Normal_Videos_{i}", "Normal"), (f"Fighting00{i}_x264", "Fighting")):
            save_embeddings("fake/model", vid, 2.0, rng.standard_normal((12, 16)).astype(np.float16), cache_dir)
            ucf_rows.append({"video_id": vid, "path": f"datasets/ucf/{cls}/{vid}.mp4", "dataset": "ucf_crime", "split": "train_kb"})
        for vid, lbl in ((f"xd_{i}_label_A", "Normal"), (f"xd_{i}_label_B1-B4-0", "Fighting|Riot")):
            save_embeddings("fake/model", vid, 2.0, rng.standard_normal((12, 16)).astype(np.float16), cache_dir)
            xd_rows.append({"video_id": vid, "path": f"datasets/xd/{vid}.mp4", "dataset": "xd_violence", "split": "train_kb", "labels": lbl})

    def _write(path, rows, cols):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    ucf_m, xd_m = tmp_path / "ucf.csv", tmp_path / "xd.csv"
    _write(ucf_m, ucf_rows, ["video_id", "path", "dataset", "split"])
    _write(xd_m, xd_rows, ["video_id", "path", "dataset", "split", "labels"])

    out_pt = tmp_path / "joint.pt"
    rc = train_main([
        "--model", "fake/model", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", f"{ucf_m},{xd_m}",
        "--val-manifest", str(ucf_m), "--extra-val-manifest", str(xd_m),
        "--balance-datasets", "--debias-beta", "0.5", "--xd-debias-beta", "0.0",
        "--multiscale", "--epochs", "2", "--batch-size", "4", "--hidden-dim", "32",
        "--out", str(out_pt),
    ])
    assert rc == 0 and out_pt.is_file()
    ckpt = torch.load(out_pt, map_location="cpu", weights_only=False)
    assert ckpt["config"]["debias_beta_by_dataset"] == {"ucf_crime": 0.5, "xd_violence": 0.0}

    # Stage-2 80/20 mixed-replay fine-tune from --init-checkpoint
    out_ft = tmp_path / "ft.pt"
    rc2 = train_main([
        "--model", "fake/model", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", f"{ucf_m},{xd_m}",
        "--val-manifest", str(ucf_m), "--extra-val-manifest", str(xd_m),
        "--init-checkpoint", str(out_pt), "--dataset-weights", "ucf_crime=0.8,xd_violence=0.2",
        "--epochs", "1", "--batch-size", "4", "--hidden-dim", "32", "--lr", "2e-5",
        "--out", str(out_ft),
    ])
    assert rc2 == 0 and out_ft.is_file()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_joint_temporal_mil.py -v`
Expected: FAIL with `ImportError: cannot import name 'multilabel_mil_align_text_loss'`

- [ ] **Step 3: Implement `multilabel_mil_align_text_loss` in `vad/models/temporal_mil.py` and extend `scripts/train_temporal_mil.py`**

In `vad/models/temporal_mil.py`: implement `multilabel_mil_align_text_loss` using top-K pooled L2-normalized `aligned` embeddings and multi-positive normalized softmax cross-entropy `-(target * F.log_softmax(sim, dim=-1)).sum(dim=-1).mean()`.
In `scripts/train_temporal_mil.py`:
- Replace `UCF_CLASSES` with `UNIFIED_CLASSES` (15 classes) and domain-neutral prompts (`"a normal everyday scene with no violent or anomalous incident"` / `f"a video showing {c.lower()} incident"`).
- Parse comma-separated `--train-manifest`, build per-item `(vid, label, multihot_15, dataset)` supporting both UCF-Crime and XD-Violence rows.
- Implement `build_dataset_sampler` using `torch.utils.data.WeightedRandomSampler` with `torch.Generator().manual_seed(seed)`.
- Add `--extra-val-manifest` (evaluates `average_precision` for `xd_violence` or `roc_auc` otherwise; selects best checkpoint by `0.5 * val_primary + 0.5 * val_extra` when both present).
- Add `--init-checkpoint` loading `state_dict` before training and persist `debias_beta_by_dataset` in checkpoint `config`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_joint_temporal_mil.py tests/vad_suite/test_temporal_mil.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add vad/models/temporal_mil.py scripts/train_temporal_mil.py tests/vad_suite/test_joint_temporal_mil.py
git commit -m "feat(mil): add multi-label MIL-Align, 50/50 dataset balancing, and Stage-2 mixed-replay training"
```

---

### Task 5: GraphRAG `Riot` SOP & Domain-Aware `MultimodalRAGStore`

**Files:**
- Modify: `configs/graphrag_sop.yaml`
- Modify: `vad/rag/store.py:130-325`
- Modify: `scripts/mine_rag_kb.py:38-230`
- Test: `tests/vad_suite/test_rag_sources_and_riot.py`

**Interfaces:**
- Consumes: `vad.datasets.xd_violence.parse_xd_filename_labels`, `vad.types.EventType.RIOT`
- Produces:
  - `Riot` entry in `configs/graphrag_sop.yaml` (cues, `confused_with`, escalations, bilingual EN/VI SOPs)
  - `MultimodalRAGStore.normal_sources: list[str]` persisted to `normal_sources.json` on `save()` and backward-compatibly defaulted to `["ucf_train_kb"] * normal_vis.ntotal` on `load()` when absent
  - `MultimodalRAGStore.score_contrastive(..., allowed_sources: Sequence[str] | None = None)` filtering **both** `abnormal_vis`/`abnormal_txt` and `normal_vis`
  - `MultimodalRAGStore.retrieve_precedents(..., allowed_sources: Sequence[str] | None = None)`
  - `scripts/mine_rag_kb.py` accepting comma-separated `--train-kb` and `--test-manifest`, tagging `source="ucf_train_kb"` vs `"xd_train_kb"`, and clustering normal prototypes per dataset.

- [ ] **Step 1: Write the failing tests in `tests/vad_suite/test_rag_sources_and_riot.py`**

```python
import numpy as np
import pytest
from vad.graph.graphrag import SurveillanceGraphRAG
from vad.rag.store import MultimodalRAGStore, PastEventRecord


def test_graphrag_has_riot_sop_and_cues():
    g = SurveillanceGraphRAG.from_yaml()
    assert g.has_event_type("Riot")
    pkt = g.build_context_packet(
        precedents=[],
        fallback_event_type="Riot",
        zone="default",
        time_band="day",
    )
    assert "Riot" in pkt.top_event_types
    assert len(pkt.visual_cues) >= 3
    assert len(pkt.handling_sop_en) >= 1 and len(pkt.handling_sop_vi) >= 1


def test_rag_store_allowed_sources_filters_both_abn_and_norm_and_legacy_load(tmp_path):
    abn = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    norm = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    recs = [
        PastEventRecord("u1", "Fight001", "Fighting", 0.0, 6.0, 0.9, 0, source="ucf_train_kb"),
        PastEventRecord("x1", "xd_label_B4-0-0", "Riot", 0.0, 6.0, 0.9, 1, source="xd_train_kb"),
    ]
    store = MultimodalRAGStore.build(
        abn, norm, recs, normal_sources=["ucf_train_kb", "xd_train_kb"]
    )
    store.save(tmp_path / "rag")
    loaded = MultimodalRAGStore.load(tmp_path / "rag")
    assert loaded.normal_sources == ["ucf_train_kb", "xd_train_kb"]

    q = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)  # exact match to XD abnormal
    hits_xd = loaded.retrieve_precedents(q, top_k=5, allowed_sources=["xd_train_kb"])
    assert [h.record.past_event_id for h in hits_xd] == ["x1"]

    s_ucf = loaded.score_contrastive(q, k=1, alpha=1.0, allowed_sources=["ucf_train_kb"])
    s_xd = loaded.score_contrastive(q, k=1, alpha=1.0, allowed_sources=["xd_train_kb"])
    assert s_xd[0] > s_ucf[0]

    with pytest.raises(ValueError):
        loaded.score_contrastive(q, k=1, allowed_sources=["nonexistent_source"])

    # Legacy index without normal_sources.json loads cleanly
    (tmp_path / "rag" / "normal_sources.json").unlink()
    legacy = MultimodalRAGStore.load(tmp_path / "rag")
    assert legacy.normal_sources == ["ucf_train_kb", "ucf_train_kb"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_rag_sources_and_riot.py -v`
Expected: FAIL (`has_event_type("Riot")` False and `normal_sources` unexpected keyword)

- [ ] **Step 3: Add `Riot` to `configs/graphrag_sop.yaml`, update `vad/rag/store.py`, and extend `scripts/mine_rag_kb.py`**

In `configs/graphrag_sop.yaml`: add `Riot` under `events:` (with visual cues, `confused_with: [Peaceful_Crowd_Gathering, Sports_Celebration]`, `severity: high`, `responders: [security, police]`, bilingual EN/VI SOPs) and escalation rules (`[Riot, Arson]`, `[Riot, Assault]`).
In `vad/rag/store.py`: store `normal_sources: list[str]`, write/read `normal_sources.json` atomically, and when `allowed_sources` is provided in `score_contrastive` / `retrieve_precedents`, use FAISS `IDSelectorArray` (or slice-reconstructed numpy dot products on `IndexFlatIP`, since `IndexFlatIP` stores exact vectors via `reconstruct_n(0, ntotal)` — exact and avoids FAISS version quirks with `SearchParameters`) and raise `ValueError` if either filtered set is empty.
In `scripts/mine_rag_kb.py`: support comma-separated `--train-kb` and `--test-manifest`, infer XD-Violence primary label + `source="xd_train_kb"` when `dataset == "xd_violence"`, cluster normals per source, and pass `normal_sources` to `MultimodalRAGStore.build`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_rag_sources_and_riot.py tests/vad_suite/test_graphrag.py tests/vad_suite/test_rag_store.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add configs/graphrag_sop.yaml vad/rag/store.py scripts/mine_rag_kb.py tests/vad_suite/test_rag_sources_and_riot.py
git commit -m "feat(rag): add Riot GraphRAG SOP and source-filtered abnormal+normal FAISS retrieval"
```

---

### Task 6: Dataset-Conditional VLM Prompts (`cctv` vs `general`)

**Files:**
- Modify: `vad/verify/qwen3_soft.py` (`SYSTEM_SOFT` / `Qwen3SoftVerifier`)
- Modify: `scripts/caption_rag_kb.py:37-213`
- Test: `tests/vad_suite/test_prompt_domain.py`

**Interfaces:**
- Consumes: `vad.verify.qwen3_soft.Qwen3SoftVerifier`, `scripts.caption_rag_kb.caption_rag_store`
- Produces:
  - `PROMPT_DOMAINS = ("cctv", "general")` in `vad/verify/qwen3_soft.py`
  - `Qwen3SoftVerifier(..., prompt_domain: str = "cctv")` — `"cctv"` preserves exact existing CCTV prompt strings; `"general"` uses `"video frames"` / `"video surveillance or violent incident"` wording; invalid domain raises `ValueError`.
  - `caption_rag_kb.py`: `--prompt-domain {cctv,general,auto}` (default `"auto"`: `"general"` for `record.source == "xd_train_kb"`, `"cctv"` otherwise).

- [ ] **Step 1: Write the failing tests in `tests/vad_suite/test_prompt_domain.py`**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_prompt_domain.py -v`
Expected: FAIL with `TypeError: Qwen3SoftVerifier.__init__() got an unexpected keyword argument 'prompt_domain'`

- [ ] **Step 3: Implement `prompt_domain` in `vad/verify/qwen3_soft.py` and `--prompt-domain` in `scripts/caption_rag_kb.py`**

Keep default `prompt_domain="cctv"` byte-identical to existing prompt strings so UCF-Crime caches stay valid. Add `CAPTION_SYSTEM_GENERAL` in `scripts/caption_rag_kb.py` and wire `--prompt-domain {cctv,general,auto}`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_prompt_domain.py tests/vad_suite/test_qwen3_soft.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add vad/verify/qwen3_soft.py scripts/caption_rag_kb.py tests/vad_suite/test_prompt_domain.py
git commit -m "feat(vlm): add dataset-conditional prompt_domain (cctv vs general) for Qwen3SoftVerifier and captioner"
```

---

### Task 7: Multi-Dataset Evaluation CLIs (`C1`, `C2`, `C3`) with AP + AUC

**Files:**
- Modify: `scripts/eval_temporal_mil.py`
- Modify: `scripts/eval_c2_rag.py`
- Modify: `scripts/eval_c3_soft_vlm.py`
- Test: `tests/vad_suite/test_eval_xd_pipeline.py`

**Interfaces:**
- Consumes: `vad.datasets.xd_violence.load_xd_annotations`, `vad.datasets.xd_violence.load_xd_gt`, `vad.eval.metrics.fast_frame_level_ap`, `vad.eval.metrics.fast_video_bootstrap_ap_ci`, `MultimodalRAGStore.score_contrastive(allowed_sources=...)`, `Qwen3SoftVerifier(prompt_domain=...)`
- Produces:
  - `--dataset {ucf_crime,xd_violence}` (default `ucf_crime`) in `eval_temporal_mil.py`, `eval_c2_rag.py`, `eval_c3_soft_vlm.py`.
  - Output JSONs include `frame_level_ap` and `ap_ci_95` alongside `frame_level_auc` and `auc_ci_95`.
  - Automatic lookup of `debias_beta` from checkpoint `config["debias_beta_by_dataset"][dataset]` when `--debias-beta` is not explicitly overridden.
  - `--allowed-sources` (comma-separated) in `eval_c2_rag.py` and `eval_c3_soft_vlm.py`, plus `--prompt-domain {cctv,general}` in `eval_c3_soft_vlm.py`.

- [ ] **Step 1: Write the failing tests in `tests/vad_suite/test_eval_xd_pipeline.py`**

```python
import csv
import json
import numpy as np
import torch
from scripts.eval_temporal_mil import main as eval_c1_main
from vad.embed.cache import save_embeddings
from vad.models.temporal_mil import TemporalMILModel


def test_eval_temporal_mil_xd_violence_reports_ap_and_auc_with_native_fps(tmp_path):
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(42)
    # 24 fps videos: 240 frames = 10s -> 20 embeddings at 2 fps
    save_embeddings("fake/model", "v_norm_label_A", 2.0, rng.standard_normal((20, 16)).astype(np.float16), cache_dir)
    save_embeddings("fake/model", "v_fight_label_B1-0-0", 2.0, rng.standard_normal((20, 16)).astype(np.float16), cache_dir)

    manifest = tmp_path / "xd_test.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps", "labels"])
        w.writeheader()
        w.writerow({"video_id": "v_norm_label_A", "path": "xd/v_norm_label_A.mp4", "dataset": "xd_violence", "split": "test", "n_frames": 240, "fps": 24.0, "labels": "Normal"})
        w.writerow({"video_id": "v_fight_label_B1-0-0", "path": "xd/v_fight_label_B1-0-0.mp4", "dataset": "xd_violence", "split": "test", "n_frames": 240, "fps": 24.0, "labels": "Fighting"})

    ann = tmp_path / "annotations.txt"
    ann.write_text("v_fight_label_B1-0-0 48 120\n", encoding="utf-8")

    ckpt = tmp_path / "joint.pt"
    model = TemporalMILModel(in_dim=16, hidden_dim=32, num_layers=1, num_heads=2, dropout=0.1)
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "in_dim": 16, "hidden_dim": 32, "num_layers": 1, "num_heads": 2, "dropout": 0.1,
            "model_id": "fake/model", "fps": 2.0,
            "debias_beta": 0.5, "debias_beta_by_dataset": {"ucf_crime": 0.5, "xd_violence": 0.0},
        },
    }, ckpt)

    out_json = tmp_path / "eval_xd.json"
    rc = eval_c1_main([
        "--checkpoint", str(ckpt), "--manifest", str(manifest),
        "--annotations", str(ann), "--dataset", "xd_violence",
        "--cache-dir", str(cache_dir), "--n-bootstraps", "50", "--out", str(out_json),
    ])
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8-sig"))
    assert 0.0 <= res["frame_level_ap"] <= 1.0
    assert len(res["ap_ci_95"]) == 2
    assert 0.0 <= res["frame_level_auc"] <= 1.0
    assert res["n_videos"] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_eval_xd_pipeline.py -v`
Expected: FAIL with unrecognized argument `--dataset`

- [ ] **Step 3: Update `scripts/eval_temporal_mil.py`, `scripts/eval_c2_rag.py`, and `scripts/eval_c3_soft_vlm.py`**

- In `scripts/eval_temporal_mil.py`: add `--dataset {ucf_crime,xd_violence}`, dispatch annotation loading to `load_xd_annotations` / `load_xd_gt` for `xd_violence`, use each manifest row's `fps` (never hardcoding 30 fps) for `expand_to_frames` and incident-overlap conversion `[start/fps, (end+1)/fps)`, resolve `debias_beta` from `ckpt_cfg.get("debias_beta_by_dataset", {}).get(dataset, ckpt_cfg.get("debias_beta", 0.5))` when not passed on CLI, and compute + emit `frame_level_ap` and `ap_ci_95`.
- In `scripts/eval_c2_rag.py`: add `--dataset {ucf_crime,xd_violence}` and `--allowed-sources`, update `_is_normal_video` to use `is_xd_normal` for `xd_violence`, tune on `val_tune` using `average_precision` for `xd_violence` (and `roc_auc` for `ucf_crime`), and report `frame_level_ap` + `ap_ci_95`.
- In `scripts/eval_c3_soft_vlm.py`: add `--dataset {ucf_crime,xd_violence}`, `--allowed-sources`, and `--prompt-domain {cctv,general}`, and report `frame_level_ap` + `ap_ci_95`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/vad_suite/test_eval_xd_pipeline.py tests/vad_suite/test_eval_temporal_mil.py tests/vad_suite/test_eval_c2_rag.py tests/vad_suite/test_eval_c3_soft_vlm.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_temporal_mil.py scripts/eval_c2_rag.py scripts/eval_c3_soft_vlm.py tests/vad_suite/test_eval_xd_pipeline.py
git commit -m "feat(eval): support xd_violence dataset, AP + video bootstrap CI, and domain-aware C2/C3 eval"
```

---

### Task 8: Full CPU Test Suite Verification

**Files:**
- None (verification only)

- [ ] **Step 1: Run the entire test suite on CPU**

Run: `python -m pytest -q`
Expected: All existing 725+ tests plus all new XD-Violence tests PASS with 0 failures and 0 skipped GPU regressions.

---

### Task 9: GB10 Execution Runbook (Data Prep, Embeddings, Joint Training, RAG, Locked Evals)

**Files:**
- Outputs on GB10: `manifests/xd_*.csv`, `cache/siglip2-so400m/...`, `checkpoints/temporal_mil_joint_so400m.pt`, `index/rag_joint_so400m/`, `results/eval_*_joint*.json`, `notes/2026-12-10-xd-violence-results.md`

- [ ] **Step 1: Check GB10 idle gate (`notes/gb10-gate.md`) and prepare XD-Violence manifests**

```bash
python scripts/prepare_xd_manifest.py --video-dir datasets/xd_violence/train --split train --out manifests/xd_train.csv
python scripts/prepare_xd_manifest.py --video-dir datasets/xd_violence/test  --split test  --annotations datasets/xd_violence/annotations.txt --out manifests/xd_test.csv
python scripts/check_leakage.py --make-splits --train manifests/xd_train.csv --test manifests/xd_test.csv --train-kb manifests/xd_train_kb.csv --val-tune manifests/xd_val_tune.csv
python scripts/check_leakage.py --check-all
```
Expected: `OK: 0 leakage` across all 6 manifests (`ucf_*` and `xd_*`).

- [ ] **Step 2: Extract `SigLIP 2-SO400M` 2 fps embeddings for XD-Violence (resumable)**

```bash
python scripts/precompute_embeddings.py --manifest manifests/xd_train.csv --model google/siglip2-so400m-patch14-384 --fps 2 --dtype bfloat16 --batch-size 64
python scripts/precompute_embeddings.py --manifest manifests/xd_test.csv  --model google/siglip2-so400m-patch14-384 --fps 2 --dtype bfloat16 --batch-size 64
```
Expected: 100% readable train + test videos cached as fp16 `.npy`.

- [ ] **Step 3: Train Tier-1 Joint `TemporalMILModel` (`C1_joint`) + Ablate `xd_debias_beta ∈ {0.0, 0.5}`**

```bash
python scripts/train_temporal_mil.py \
  --model google/siglip2-so400m-patch14-384 --fps 2 \
  --train-manifest manifests/ucf_train_kb.csv,manifests/xd_train_kb.csv \
  --val-manifest manifests/ucf_val_tune.csv --extra-val-manifest manifests/xd_val_tune.csv \
  --balance-datasets --debias-beta 0.5 --xd-debias-beta 0.0 \
  --multiscale --text-align-weight 0.2 --epochs 30 --batch-size 32 \
  --out checkpoints/temporal_mil_joint_so400m.pt
```
*(Run a second run with `--xd-debias-beta 0.5 --out checkpoints/temporal_mil_joint_so400m_db05.pt` and keep whichever wins on `xd_val_tune` + `ucf_val_tune`. If `ucf_val_tune` dips below `C1` v2, run the Stage-2 80/20 mixed-replay guardrail with `--init-checkpoint` + `--dataset-weights ucf_crime=0.8,xd_violence=0.2 --lr 2e-5 --epochs 5`.)*

- [ ] **Step 4: Evaluate Locked `C1_joint` on all 3 benchmarks**

```bash
python scripts/eval_temporal_mil.py --checkpoint checkpoints/temporal_mil_joint_so400m.pt --manifest manifests/ucf_test.csv --dataset ucf_crime --out results/eval_C1_joint_ucf.json
python scripts/eval_temporal_mil.py --checkpoint checkpoints/temporal_mil_joint_so400m.pt --manifest manifests/xd_test.csv --annotations datasets/xd_violence/annotations.txt --dataset xd_violence --out results/eval_C1_joint_xd.json
python scripts/eval_datastec.py --manifest manifests/datastec_videos.csv --checkpoint checkpoints/temporal_mil_joint_so400m.pt --out results/eval_D1_joint_datastec.json --train-head
```
Exit Gate: UCF AUC ≥ `87.53%`, XD AP ≥ `80.0%`, `Data_stec` zero-shot AUC ≥ `94.14%`.

- [ ] **Step 5: Mine Unified RAG KB, Caption XD Clips (`Qwen3-VL-8B`), and Run Locked `C2` & `C3` Evals**

```bash
python scripts/mine_rag_kb.py \
  --checkpoint checkpoints/temporal_mil_joint_so400m.pt \
  --train-kb manifests/ucf_train_kb.csv,manifests/xd_train_kb.csv \
  --test-manifest manifests/ucf_test.csv,manifests/xd_test.csv \
  --max-peaks 2 --out-dir index/rag_joint_so400m

python scripts/caption_rag_kb.py \
  --rag-dir index/rag_joint_so400m \
  --train-kb manifests/ucf_train_kb.csv,manifests/xd_train_kb.csv \
  --prompt-domain auto

python scripts/eval_c2_rag.py --checkpoint checkpoints/temporal_mil_joint_so400m.pt --rag-dir index/rag_joint_so400m --val-manifest manifests/ucf_val_tune.csv --test-manifest manifests/ucf_test.csv --dataset ucf_crime --out results/eval_C2_joint_ucf.json
python scripts/eval_c2_rag.py --checkpoint checkpoints/temporal_mil_joint_so400m.pt --rag-dir index/rag_joint_so400m --val-manifest manifests/xd_val_tune.csv --test-manifest manifests/xd_test.csv --annotations datasets/xd_violence/annotations.txt --dataset xd_violence --out results/eval_C2_joint_xd.json

python scripts/eval_c3_soft_vlm.py --checkpoint checkpoints/temporal_mil_joint_so400m.pt --rag-dir index/rag_joint_so400m --test-manifest manifests/ucf_test.csv --dataset ucf_crime --prompt-domain cctv --verdict-cache results/c3_joint_ucf_verdicts.jsonl --out results/eval_C3_joint_ucf.json
python scripts/eval_c3_soft_vlm.py --checkpoint checkpoints/temporal_mil_joint_so400m.pt --rag-dir index/rag_joint_so400m --test-manifest manifests/xd_test.csv --annotations datasets/xd_violence/annotations.txt --dataset xd_violence --prompt-domain general --verdict-cache results/c3_joint_xd_verdicts.jsonl --out results/eval_C3_joint_xd.json
```
Exit Gate: Locked `C3_joint` beats `88.64%` UCF-Crime AUC and improves over `C1_joint` on XD-Violence AP.
