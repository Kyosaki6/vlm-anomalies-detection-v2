# Data_stec Label Hygiene, Deduplication & Single-Domain Evaluation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate all duplicate-clip leakage, contradictory labels, camera-domain shortcuts, and mislabeled guard-violation folders in `Data_stec`, then produce leak-free single-domain (`SmartHome-Bench` Ring) and deduplicated multi-domain evaluations plus an honest report update.

**Architecture:** Extract pure-Python hygiene primitives (`canonical_clip_stem`, `classify_source_domain`, `extract_cv_group`, `deduplicate_datastec_records`) into a zero-torch module `vad/datasets/datastec_hygiene.py`. Wire deduplication, strict guard-policy mapping, per-domain AUC breakdown, group-aware CV, and training-free normal-reference calibration into `scripts/eval_datastec.py`, add an automated audit CLI `scripts/audit_datastec_hygiene.py`, re-run CPU-only benchmarks on GB10, and update the Vietnamese report and `README.md` to frame `Data_stec` honestly as a real-world domain-transfer & data-hygiene case study alongside the primary UCF-Crime / XD-Violence benchmarks.

**Tech Stack:** Python 3.10+, NumPy, PyTorch (CPU), pytest, existing cached SigLIP 2 embeddings (`cache/embeddings/`), `cache/pose_physics/`, `index/rag_v5c_pseudo/`, and official `data/smarthome_bench_annotations.csv`.

**Spec:** Forensic audit of commit `da631fd` (`results/eval_D1_v6_clean141_datastec.json`, `results/eval_D1_v6_smarthome_gt_378_datastec.json`, `results/datastec_smarthome_gt_audit.csv`, `results/datastec_vlm_preds_labelled.jsonl`, `scripts/eval_datastec.py`). Confirmed defects to fix:
1. **42 duplicate clip stems** across 547 `Data_stec` videos (`38` exact `smartbench_*` duplicates between `Ăn trộm/` and `SmartHome Bench LLM/` with `10` contradictory labels `Stealing` vs `Unauthorized_Access`; `2` duplicates between `Fallen_person/` and `NGÃ/`; `1` duplicate `1_090_1` between `NGÃ/` and `NGỦ/`; `1` duplicate `2_071_1` between `NGÃ/` and `TRỘM CẮP/`).
2. **Camera-domain shortcut collapse:** UCF/XD MIL scores `~0.85–0.92` on all `SmartHome Bench LLM` Ring doorbell clips (both `Normal` and `Abnormal`) vs `~0.00–0.14` on Vietnamese parking-lot/guard clips, causing zero-shot AUC to crash `92.95% → 72.26% → 50.45%`.
3. **Staged single-camera guard shoot leakage & mislabeling:** 28 consecutive ~30 s clips (`clip_20260806_150314`–`151730`) from one camera/guard are split across random CV folds, and `scripts/eval_datastec.py` maps guard policy violations (`smoking`, `sitting_in_motorbike`, `unprofessional_posture`) to `Normal`.
4. **Noisy `1_xxx` parking-lot folders:** `TRỘM CẮP` contains `*_0` filenames (`1_051_0`, `1_057_0`, etc.) and `NHẢY` (`n=3`) is mapped to `Unauthorized_Access` despite VLM seeing normal parking-lot walking in `3/3`.

## Global Constraints
- Python 3.10+ compatible (`from __future__ import annotations`, no `StrEnum`).
- Read all CSV/JSON/text files with `encoding="utf-8-sig"` (Windows BOM tolerance).
- Write all output files atomically (`*.tmp` + `os.replace`) and `json.dump(..., allow_nan=False)`.
- All unit tests in `tests/vad_suite/` MUST run CPU-only with zero GPU, zero model downloads, and zero network calls.
- Never calibrate thresholds or fit normal-reference banks on evaluated test videos (strict zero-leakage split).
- Never modify UCF-Crime (`290` test) or XD-Violence (`799` test) benchmark results or manifests; `scripts/check_leakage.py --check-all` and `scripts/audit_report_numbers.py` must stay 100% PASS.
- Reject hostile inputs (NaN/Inf scores or embeddings, empty arrays, invalid `domain_filter` or `normal_calib_frac` outside `(0, 1)`).

## Review Focus
1. **Duplicate priority tie-breaking when two folders disagree and neither has external GT** (e.g., `1_090_1` in both `NGÃ/` and `NGỦ/`, or `2_071_1` in both `NGÃ/` and `TRỘM CẮP/`): must deduplicate deterministically by sorted `video_id`, record `label_conflict=True` in the dropped audit row, and never depend on manifest row order.
2. **Group-CV when a class exists in only 1 group** (e.g., all `Guard_Policy_Violation` clips come from `stec_guard_shoot_20260806`): group-CV must not crash or silently leak the same group across train and val; it must keep the entire group in one fold (resulting in `0` train samples for that class in that fold, honestly reflected in OOF recall = `0.0`) and report `single_group_classes` in the CV summary.
3. **Single-domain evaluation with `--domain-filter smarthome_ring` and `--deduplicate`:** when `Ăn trộm/smartbench_0292` (folder=`Stealing`) and `SmartHome Bench LLM/smartbench_0292` (external GT=`Unauthorized_Access`) both match `smarthome_ring`, deduplication MUST keep the `external_gt` record (`Unauthorized_Access`) and drop the folder duplicate (`Stealing`), NOT the reverse.
4. **Normal-reference calibration (`--calibrate-normal-proto`) edge cases:** if a domain has `< 2` `Normal` videos (or `0` `Normal` videos left for test after reserving `normal_calib_frac`), it must return `calibrated_auc: None` with a clear `reason` instead of crashing or leaking calibration videos into the AUC denominator.
5. **Offline audit CLI without `manifests/datastec_videos.csv`:** on laptops where `manifests/datastec_videos.csv` is not present on disk (only committed `results/datastec_vlm_preds_labelled.jsonl` + `results/datastec_smarthome_gt_audit.csv`), `scripts/audit_datastec_hygiene.py` must cleanly support `--from-results` mode so hygiene audits remain reproducible without GB10 access.

---

## File Structure

- **Create:** `vad/datasets/datastec_hygiene.py` — Pure-Python canonical stem extraction, source-domain classification, CV group extraction, and priority-ordered deduplication with conflict auditing.
- **Create:** `tests/vad_suite/test_datastec_hygiene.py` — Unit tests for every hygiene primitive + hostile/edge inputs.
- **Modify:** `scripts/eval_datastec.py` — Add `strict_guard_policy` flag to `map_datastec_folder_to_event`, `Guard_Policy_Violation` prompt, `--deduplicate`, `--domain-filter`, `--group-cv`, automatic `domain_breakdown`, and `--calibrate-normal-proto` normal-reference evaluation.
- **Modify:** `tests/vad_suite/test_eval_datastec.py` — Unit tests for strict guard mapping, deduplication priority, domain filtering, group-CV non-leakage, `domain_breakdown`, and normal-reference calibration.
- **Create:** `scripts/audit_datastec_hygiene.py` — Standalone hygiene audit CLI (`--manifest` or `--from-results`, `--assert-clean`) producing `results/datastec_hygiene_audit.json` and `results/datastec_hygiene_duplicates.csv`.
- **Create:** `tests/vad_suite/test_audit_datastec_hygiene.py` — Unit tests for manifest mode, `--from-results` mode, and `--assert-clean` exit codes.
- **Create:** `notes/2026-12-29-datastec-hygiene-results.md` — Clean v7 `Data_stec` audit & benchmark summary.
- **Modify:** `README.md`, `report/04c-v3b-and-datastec.md`, `report/05-ket-luan.md` — Reframe `Data_stec` honestly with leak-free `v7` numbers.

---

### Task 1: Canonical Clip Identity, Domain Tagging & Deduplication (`vad/datasets/datastec_hygiene.py`)

**Files:**
- Create: `vad/datasets/datastec_hygiene.py`
- Test: `tests/vad_suite/test_datastec_hygiene.py`

**Interfaces:**
- Consumes: standard library (`re`, `collections`, `typing`). Zero `torch` or `cv2` imports.
- Produces:
  - `SOURCE_DOMAINS: tuple[str, ...] = ("smarthome_ring", "stec_guard_shoot", "parking_lot_bench", "other")`
  - `DEFAULT_LABEL_PRIORITY: dict[str, int] = {"external_gt": 3, "folder": 2, "unknown": 1}`
  - `canonical_clip_stem(video_id: str, path: str = "") -> str`
  - `classify_source_domain(video_id: str, path: str = "", split: str = "") -> str`
  - `extract_cv_group(video_id: str, path: str = "", split: str = "") -> str`
  - `is_suspicious_normal_filename(video_id: str, path: str = "") -> bool`
  - `deduplicate_datastec_records(records: Sequence[Mapping[str, Any]], label_source_priority: Mapping[str, int] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]`

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_datastec_hygiene.py`**

```python
# -*- coding: utf-8 -*-
"""Unit tests for vad/datasets/datastec_hygiene.py (CPU-only, offline)."""
from __future__ import annotations

import pytest

from vad.datasets.datastec_hygiene import (
    canonical_clip_stem,
    classify_source_domain,
    deduplicate_datastec_records,
    extract_cv_group,
    is_suspicious_normal_filename,
)


def test_canonical_clip_stem_matches_cross_folder_duplicates():
    # SmartHome-Bench duplicate across Ăn trộm/ and SmartHome Bench LLM/
    assert (
        canonical_clip_stem("stec__n_tr_m__smartbench_0234_7eff5e62")
        == canonical_clip_stem("stec_SmartHome_Bench_LLM__smartbench_0234_2daa087d")
        == "smartbench_0234"
    )
    # Fallen_person/NGÃ vs NGÃ duplicate
    assert (
        canonical_clip_stem("stec_Fallen_person__NG___1_078_1_4f2b5892")
        == canonical_clip_stem("stec_NG___1_078_1_cda1d7a6")
        == "1_078_1"
    )
    # NGÃ vs TRỘM CẮP duplicate
    assert (
        canonical_clip_stem("stec_NG___2_071_1_e8aab42a")
        == canonical_clip_stem("stec_TR_M_C_P__2_071_1_65b4436c")
        == "2_071_1"
    )
    # Staged security guard clip
    assert (
        canonical_clip_stem("stec_Security_guard_smoking__clip_20260806_151046_217d6e03")
        == "clip_20260806_151046"
    )
    with pytest.raises(ValueError):
        canonical_clip_stem("   ")


def test_classify_source_domain_and_cv_groups():
    assert classify_source_domain("stec__n_tr_m__smartbench_0234_7eff5e62") == "smarthome_ring"
    assert classify_source_domain("stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261") == "smarthome_ring"
    assert classify_source_domain("stec_Security_guard_smoking__clip_20260806_151046_217d6e03") == "stec_guard_shoot"
    assert classify_source_domain("stec__nh_nhau__1_069_1_1ffaa30b") == "parking_lot_bench"
    assert classify_source_domain("stec_custom_cam__weird_clip_12345678") == "other"

    # Consecutive 30s slices from the same 20260806 guard shoot share ONE CV group
    g1 = extract_cv_group("stec_Security_guard_smoking__clip_20260806_151046_217d6e03")
    g2 = extract_cv_group("stec_Security_guard_using_phone__clip_20260806_150656_1faf21d0")
    assert g1 == g2 == "stec_guard_shoot_20260806"

    # Distinct Ring clips have distinct CV groups keyed by canonical stem
    assert extract_cv_group("stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261") == "smartbench_0011"
    assert extract_cv_group("stec__n_tr_m__smartbench_0234_7eff5e62") == "smartbench_0234"


def test_is_suspicious_normal_filename_flags_zero_suffix_clips():
    assert is_suspicious_normal_filename("stec_TR_M_C_P__1_051_0_f592738e") is True
    assert is_suspicious_normal_filename("stec_TR_M_C_P__1_073_1_79d71009") is False
    assert is_suspicious_normal_filename("stec_SmartHome_Bench_LLM__smartbench_0011_0d59e261") is False


def test_deduplicate_prefers_external_gt_and_flags_conflicts_deterministically():
    # Order 1: folder row appears BEFORE external_gt row
    rec_folder = {
        "video_id": "stec__n_tr_m__smartbench_0292_75d58ec2",
        "event_type": "Stealing",
        "label_source": "folder",
    }
    rec_ext = {
        "video_id": "stec_SmartHome_Bench_LLM__smartbench_0292_3d836d1c",
        "event_type": "Unauthorized_Access",
        "label_source": "external_gt",
    }
    # Same-priority folder conflict (Review Focus #1): deterministic tie-break regardless of order
    rec_f1 = {"video_id": "stec_NG___2_071_1_e8aab42a", "event_type": "Fallen_Person", "label_source": "folder"}
    rec_f2 = {"video_id": "stec_TR_M_C_P__2_071_1_65b4436c", "event_type": "Stealing", "label_source": "folder"}

    kept_a, dropped_a = deduplicate_datastec_records([rec_folder, rec_ext, rec_f2, rec_f1])
    kept_b, dropped_b = deduplicate_datastec_records([rec_ext, rec_folder, rec_f1, rec_f2])

    assert [r["video_id"] for r in kept_a] == [r["video_id"] for r in kept_b]
    kept_by_stem = {r["canonical_stem"]: r for r in kept_a}
    assert kept_by_stem["smartbench_0292"]["event_type"] == "Unauthorized_Access"
    assert kept_by_stem["smartbench_0292"]["label_source"] == "external_gt"
    assert kept_by_stem["2_071_1"]["video_id"] == "stec_NG___2_071_1_e8aab42a"

    assert len(dropped_a) == 2
    assert all(d["label_conflict"] is True for d in dropped_a)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_datastec_hygiene.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vad.datasets.datastec_hygiene'`

- [ ] **Step 3: Implement `vad/datasets/datastec_hygiene.py`**

Implement the 5 functions matching the Interfaces block:
- `canonical_clip_stem(video_id: str, path: str = "") -> str`: raise `ValueError` on empty/whitespace-only input. First check for `smartbench_\d+` (case-insensitive) in `video_id` or `path`; otherwise strip trailing `_[0-9a-f]{8}` hash from `video_id`, take the segment after the last `__`, strip leading underscores, and lowercase.
- `classify_source_domain(video_id: str, path: str = "", split: str = "") -> str`:
  - `"smarthome_ring"` if `smartbench_\d+` or `"smarthome"` in combined lowercase string.
  - `"stec_guard_shoot"` if `"security_guard"` / `"security guard"` or `clip_\d{8}_\d{6}` in combined lowercase string.
  - `"parking_lot_bench"` if canonical stem matches `^\d+_\d{3}_[01]$`.
  - `"other"` otherwise.
- `extract_cv_group(video_id: str, path: str = "", split: str = "") -> str`:
  - For `"stec_guard_shoot"`, if `clip_(\d{8})_` matches, return `f"stec_guard_shoot_{date}"` so all consecutive 30 s clips from the same date shoot stay in one fold; otherwise return `"stec_guard_shoot"`.
  - For all other domains, return `canonical_clip_stem(video_id, path)`.
- `is_suspicious_normal_filename(video_id: str, path: str = "") -> bool`: return `bool(re.match(r"^\d+_\d{3}_0$", canonical_clip_stem(video_id, path)))`.
- `deduplicate_datastec_records(records, label_source_priority=None)`:
  - Group records by `canonical_clip_stem(r["video_id"], r.get("path", ""))`.
  - Within each stem group, sort by `(-priority.get(label_source, 0), video_id)` so higher-priority authoritative sources (`external_gt` > `folder` > `unknown`) always win and ties break deterministically by sorted `video_id`.
  - Return `(kept, dropped)` sorted by `video_id`, attaching `"canonical_stem"` to each kept copy, and emitting `{"video_id", "canonical_stem", "dropped_event_type", "dropped_label_source", "kept_video_id", "kept_event_type", "kept_label_source", "label_conflict"}` for every dropped duplicate.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/vad_suite/test_datastec_hygiene.py -v`
Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add vad/datasets/datastec_hygiene.py tests/vad_suite/test_datastec_hygiene.py
git commit -m "feat(datastec): add canonical clip deduplication, source-domain tagging, and CV grouping helpers"
```

---

### Task 2: Strict Guard-Policy Folder Mapping (`scripts/eval_datastec.py`)

**Files:**
- Modify: `scripts/eval_datastec.py:52-142` (`map_datastec_folder_to_event`, `STEC_CLASS_PROMPTS`)
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Consumes: existing `map_datastec_folder_to_event`, `STEC_CLASS_PROMPTS` in `scripts/eval_datastec.py`.
- Produces:
  - `map_datastec_folder_to_event(split_or_path: str, *, strict_guard_policy: bool = False) -> tuple[str, bool]`
  - `STEC_CLASS_PROMPTS["Guard_Policy_Violation"]`: 2 descriptive SigLIP 2 CCTV prompts for smoking / unprofessional posture / sitting on motorbike on duty.

- [ ] **Step 1: Write failing test in `tests/vad_suite/test_eval_datastec.py`**

```python
def test_map_datastec_folder_strict_guard_policy():
    # Legacy default remains backward-compatible
    assert map_datastec_folder_to_event("Security_guard_smoking") == ("Normal", False)
    assert map_datastec_folder_to_event("Security_guard_unprofessional_posture") == ("Normal", False)
    assert map_datastec_folder_to_event("Security_guard_sitting_in_motorbike") == ("Normal", False)

    # strict_guard_policy=True stops mislabeling guard policy violations as Normal
    assert map_datastec_folder_to_event("Security_guard_smoking", strict_guard_policy=True) == ("Guard_Policy_Violation", True)
    assert map_datastec_folder_to_event("Security_guard_unprofessional_posture", strict_guard_policy=True) == ("Guard_Policy_Violation", True)
    assert map_datastec_folder_to_event("Security_guard_sitting_in_motorbike", strict_guard_policy=True) == ("Guard_Policy_Violation", True)
    assert map_datastec_folder_to_event("Security_guard_using_phone", strict_guard_policy=True) == ("Sleeping_On_Duty", True)
    # Genuine benign guard folders remain Normal under strict mode
    assert map_datastec_folder_to_event("Security_guard_standing", strict_guard_policy=True) == ("Normal", False)
    assert map_datastec_folder_to_event("Patrol_Normal", strict_guard_policy=True) == ("Normal", False)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_eval_datastec.py::test_map_datastec_folder_strict_guard_policy -v`
Expected: FAIL with `TypeError: map_datastec_folder_to_event() got an unexpected keyword argument 'strict_guard_policy'`

- [ ] **Step 3: Update `map_datastec_folder_to_event` and `STEC_CLASS_PROMPTS` in `scripts/eval_datastec.py`**

- Add keyword-only parameter `strict_guard_policy: bool = False` to `map_datastec_folder_to_event`.
- In the `if "security guard" in k:` branch:
  - Keep `phone`/`absent`/`leaving` -> `("Sleeping_On_Duty", True)`.
  - When `strict_guard_policy` is `True` and `any(tok in k for tok in ("smoking", "smoke", "unprofessional", "posture", "motorbike", "sitting"))`, return `("Guard_Policy_Violation", True)`.
  - Otherwise return `("Normal", False)`.
- Add `"Guard_Policy_Violation"` to `STEC_CLASS_PROMPTS` with 2 CCTV prompt strings.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/vad_suite/test_eval_datastec.py -v`
Expected: All existing + new tests PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_datastec.py tests/vad_suite/test_eval_datastec.py
git commit -m "fix(datastec): add strict_guard_policy mapping so guard violations are not labeled Normal"
```

---

### Task 3: Wire Deduplication, Domain Filter, Group-CV & Per-Domain Breakdown into `scripts/eval_datastec.py`

**Files:**
- Modify: `scripts/eval_datastec.py:687-1235` (`cross_validate_datastec_head`, `evaluate_datastec`, `main`)
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Consumes: `SOURCE_DOMAINS`, `classify_source_domain`, `deduplicate_datastec_records`, `extract_cv_group` from `vad.datasets.datastec_hygiene` (Task 1); `strict_guard_policy` in `map_datastec_folder_to_event` (Task 2).
- Produces:
  - `cross_validate_datastec_head(..., groups: Sequence[str] | None = None) -> dict[str, Any]` (adds `group_cv_used: bool`, `n_groups: int`, `single_group_classes: list[str]` to returned dict when `groups` is provided).
  - `evaluate_datastec(..., deduplicate: bool = False, domain_filter: str | None = None, strict_guard_policy: bool = False, group_cv: bool = False) -> dict[str, Any]`
  - Output JSON keys always present: `domain_breakdown` (`{domain: {n_total, n_labelled, n_normal, n_anomalous, mean_mil_normal, mean_mil_anomalous, zero_shot_video_auc}}`), `deduplicate`, `n_duplicates_removed`, `n_label_conflicts`, `domain_filter`, `strict_guard_policy`, `group_cv`.
  - CLI flags: `--deduplicate`, `--domain-filter {all,smarthome_ring,stec_guard_shoot,parking_lot_bench,other}`, `--strict-guard-policy`, `--group-cv`.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_eval_datastec.py`**

Add two tests covering Review Focus #2 and #3 plus `domain_breakdown`:

```python
def test_cross_validate_group_cv_never_splits_groups_and_reports_single_group_class():
    rng = np.random.default_rng(11)
    # 12 samples in 6 distinct groups for Normal/Stealing + 4 samples all in ONE group for Guard_Policy_Violation
    feats = rng.normal(size=(16, 8)).astype(np.float32)
    labels = ["Normal"] * 6 + ["Stealing"] * 6 + ["Guard_Policy_Violation"] * 4
    groups = [f"n_{i}" for i in range(6)] + [f"s_{i}" for i in range(6)] + ["shoot_20260806"] * 4

    cv = cross_validate_datastec_head(feats, labels, n_splits=3, epochs=5, seed=42, groups=groups)
    assert cv["group_cv_used"] is True
    assert cv["n_groups"] == 13
    assert cv["single_group_classes"] == ["Guard_Policy_Violation"]
    # Because all 4 Guard_Policy_Violation clips stay in one fold, train has 0 samples in that fold -> recall 0.0 (no leakage)
    assert cv["oof_per_class"]["Guard_Policy_Violation"]["recall"] == 0.0


def test_evaluate_datastec_deduplicate_domain_filter_and_domain_breakdown(tmp_path: Path):
    # Build tiny synthetic MIL ckpt + cache with:
    # - 1 duplicate smartbench_0292 (Ăn trộm/ folder=Stealing vs SmartHome Bench LLM external_gt=Unauthorized_Access)
    # - 2 Normal smartbench clips (external_gt=Normal)
    # - 2 Stealing smartbench clips (external_gt=Stealing)
    # - 2 parking_lot_bench clips (Đánh nhau)
    ...
    res = evaluate_datastec(
        manifest, ckpt, cache_dir=cache_dir, device="cpu",
        exclude_unknown=True, external_labels_path=ext_csv,
        deduplicate=True, domain_filter="smarthome_ring", train_head=False,
    )
    assert res["deduplicate"] is True
    assert res["n_duplicates_removed"] == 1
    assert res["n_label_conflicts"] == 1
    assert res["domain_filter"] == "smarthome_ring"
    assert res["n_evaluated"] == 5  # 2 Normal + 2 Stealing + 1 deduplicated Unauthorized_Access (parking_lot excluded)
    assert res["category_counts"]["Unauthorized_Access"] == 1
    assert "smarthome_ring" in res["domain_breakdown"]
    assert "parking_lot_bench" not in res["domain_breakdown"]
    # Hostile domain_filter rejected
    with pytest.raises(ValueError):
        evaluate_datastec(manifest, ckpt, cache_dir=cache_dir, device="cpu", domain_filter="nonexistent_domain")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/vad_suite/test_eval_datastec.py -k "group_cv or deduplicate_domain_filter" -v`
Expected: FAIL with `TypeError` (unexpected keyword arguments `groups`, `deduplicate`, `domain_filter`).

- [ ] **Step 3: Implement group-CV, deduplication, domain filtering, and `domain_breakdown` in `scripts/eval_datastec.py`**

- In `cross_validate_datastec_head`:
  - Add `groups: Sequence[str] | None = None`. Validate `len(groups) == n_samples` when provided.
  - When `groups` is provided, build folds at the **group level** (for each unique group, determine its majority class, shuffle groups per class, and assign whole groups round-robin across `n_splits` folds so no group ever spans train and val). Identify `single_group_classes` (classes whose samples all belong to `<= 1` unique group).
  - Always include `"group_cv_used": bool(groups is not None)` and (when used) `"n_groups"`, `"single_group_classes"`.
- In `evaluate_datastec`:
  - Validate `domain_filter`: allow `None`, `"all"`, or any member of `SOURCE_DOMAINS`; raise `ValueError` otherwise.
  - Resolve `(ev_label, is_anom, label_source, source_domain, cv_group)` for each manifest row first (using `strict_guard_policy` when falling back to `map_datastec_folder_to_event`).
  - Run `deduplicate_datastec_records` **before** applying `domain_filter` so cross-folder duplicates (`Ăn trộm/smartbench_*` + `SmartHome Bench LLM/smartbench_*`, both `smarthome_ring`) are always reconciled with `external_gt > folder > unknown` first, then filter to `domain_filter` if set.
  - Compute `domain_breakdown` over the evaluated rows (excluding `"Unknown"` when `exclude_unknown=True` for `zero_shot_video_auc` and `mean_mil_*` inside each domain).
  - Pass `groups=head_groups if group_cv else None` into `cross_validate_datastec_head`.
  - Wire `--deduplicate`, `--domain-filter`, `--strict-guard-policy`, `--group-cv` in `main()`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/vad_suite/test_eval_datastec.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_datastec.py tests/vad_suite/test_eval_datastec.py
git commit -m "feat(datastec): add deduplication, domain filtering, group-CV, and per-domain AUC breakdown"
```

---

### Task 4: Training-Free Per-Domain Normal-Reference Calibration (`scripts/eval_datastec.py`)

**Files:**
- Modify: `scripts/eval_datastec.py` (add `compute_normal_reference_scores` helper and wire `--calibrate-normal-proto` + `--normal-calib-frac` into `evaluate_datastec` & `main`)
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Consumes: L2-normalized per-video frame embeddings (`embs` cached in `evaluate_datastec`) and MIL video scores (`video_scores`).
- Produces:
  - `compute_normal_reference_scores(video_embs: Sequence[np.ndarray], is_anomalous: Sequence[bool], *, calib_frac: float = 0.25, top_k_frac: float = 0.125, seed: int = 42, mil_scores: Sequence[float] | None = None, mil_blend: float = 0.5) -> dict[str, Any]`
  - Returns `{"calibrated": bool, "n_calib_normal": int, "n_eval_normal": int, "n_eval_anomalous": int, "normref_video_auc": float | None, "blended_video_auc": float | None, "raw_mil_eval_auc": float | None, "reason": str | None}`
  - Note: strictly labels the metric as `"training_free_normal_reference"` (never "zero-shot", per project anti-pattern rules!).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_eval_datastec.py`**

```python
def test_compute_normal_reference_scores_recovers_domain_shifted_auc_and_handles_edge_cases():
    rng = np.random.default_rng(99)
    # Simulate Ring doorbell domain: Normal frames cluster around +e0, Anomalous frames have a burst around +e1
    # while raw MIL gives ~0.90 to BOTH (coin-flip raw AUC ~ 0.5)
    embs = []
    is_anom = []
    mil_scores = []
    for i in range(8):
        base = np.zeros((10, 8), dtype=np.float32)
        base[:, 0] = 1.0
        base += rng.normal(0.0, 0.05, size=(10, 8)).astype(np.float32)
        embs.append(base)
        is_anom.append(False)
        mil_scores.append(0.90)
    for i in range(8):
        base = np.zeros((10, 8), dtype=np.float32)
        base[:, 0] = 1.0
        base[4:7, 0] = 0.0
        base[4:7, 1] = 1.0
        base += rng.normal(0.0, 0.05, size=(10, 8)).astype(np.float32)
        embs.append(base)
        is_anom.append(True)
        mil_scores.append(0.90)

    res = compute_normal_reference_scores(embs, is_anom, calib_frac=0.25, seed=42, mil_scores=mil_scores)
    assert res["calibrated"] is True
    assert res["n_calib_normal"] == 2
    assert res["n_eval_normal"] == 6
    assert res["n_eval_anomalous"] == 8
    assert res["raw_mil_eval_auc"] == pytest.approx(0.5, abs=1e-4)
    assert res["normref_video_auc"] > 0.95

    # Review Focus #4: < 2 normal videos -> graceful uncalibrated result, no crash, no leak
    tiny = compute_normal_reference_scores(embs[:1] + embs[8:10], [False, True, True], calib_frac=0.25, seed=42)
    assert tiny["calibrated"] is False
    assert tiny["normref_video_auc"] is None
    assert tiny["reason"] is not None

    # Hostile calib_frac rejected
    with pytest.raises(ValueError):
        compute_normal_reference_scores(embs, is_anom, calib_frac=1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_eval_datastec.py::test_compute_normal_reference_scores_recovers_domain_shifted_auc_and_handles_edge_cases -v`
Expected: FAIL with `ImportError` (`compute_normal_reference_scores` not defined).

- [ ] **Step 3: Implement `compute_normal_reference_scores` and wire `--calibrate-normal-proto` in `scripts/eval_datastec.py`**

- Validate `0.0 < calib_frac < 1.0` and `0.0 <= mil_blend <= 1.0`.
- Find all `Normal` indices (`not is_anom`). If `len(normal_idxs) < 2`, return `calibrated=False, normref_video_auc=None, reason="Need >= 2 Normal videos for leak-free calibration split"`.
- Deterministically shuffle `normal_idxs` with `np.random.default_rng(seed)`, reserve `n_calib = max(1, min(len(normal_idxs) - 1, int(round(len(normal_idxs) * calib_frac))))` videos as the **normal reference bank**, and **exclude them completely** from `eval_idxs`.
- Build bank `B` by L2-normalizing all frames of the `n_calib` normal videos (cap at `4096` uniform-subsampled frames if huge).
- For each video `i` in `eval_idxs`, L2-normalize its `(T, D)` embeddings, compute per-frame max cosine similarity to `B`, convert to anomaly score `s_t = 1.0 - max_sim_t`, and aggregate top-`k` (`top_k_frac`) mean -> `normref_score`.
- Compute `normref_video_auc = roc_auc(normref_scores, eval_is_anom)` and (if `mil_scores` provided) min-max normalize both on `eval_idxs` (or rank-average) to report `blended_video_auc` and `raw_mil_eval_auc` on the exact same `eval_idxs` for an apples-to-apples comparison.
- Wire `calibrate_normal_proto: bool = False`, `normal_calib_frac: float = 0.25` into `evaluate_datastec` (stored under `"normal_reference_calibration"` in output JSON) and CLI flags `--calibrate-normal-proto`, `--normal-calib-frac`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/vad_suite/test_eval_datastec.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_datastec.py tests/vad_suite/test_eval_datastec.py
git commit -m "feat(datastec): add leak-free training-free normal-reference calibration for domain-shifted cameras"
```

---

### Task 5: Standalone Data_stec Hygiene Audit CLI (`scripts/audit_datastec_hygiene.py`)

**Files:**
- Create: `scripts/audit_datastec_hygiene.py`
- Test: `tests/vad_suite/test_audit_datastec_hygiene.py`

**Interfaces:**
- Consumes: `canonical_clip_stem`, `classify_source_domain`, `deduplicate_datastec_records`, `extract_cv_group`, `is_suspicious_normal_filename` from `vad.datasets.datastec_hygiene`; `load_external_labels`, `map_datastec_folder_to_event` from `scripts.eval_datastec`.
- Produces:
  - `audit_datastec_hygiene(records: Sequence[Mapping[str, Any]], *, strict_guard_policy: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]`
  - `load_records_from_results(labelled_jsonl: Path, smarthome_audit_csv: Path, external_labels_csv: Path | None = None) -> list[dict[str, Any]]` (enables offline audit on laptops without `manifests/datastec_videos.csv` — Review Focus #5).
  - CLI `scripts/audit_datastec_hygiene.py [--manifest ... | --from-results] [--external-labels results/datastec_smarthome_gt_labels.csv] [--out-json results/datastec_hygiene_audit.json] [--out-dupes results/datastec_hygiene_duplicates.csv] [--assert-clean]`.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_audit_datastec_hygiene.py`**

```python
def test_audit_datastec_hygiene_detects_duplicates_conflicts_and_suspicious_filenames(tmp_path: Path):
    records = [
        {"video_id": "stec__n_tr_m__smartbench_0292_75d58ec2", "split": "Ăn trộm", "event_type": "Stealing", "label_source": "folder"},
        {"video_id": "stec_SmartHome_Bench_LLM__smartbench_0292_3d836d1c", "split": "SmartHome Bench LLM", "event_type": "Unauthorized_Access", "label_source": "external_gt"},
        {"video_id": "stec_TR_M_C_P__1_051_0_f592738e", "split": "TRỘM CẮP", "event_type": "Stealing", "label_source": "folder"},
        {"video_id": "stec_Security_guard_smoking__clip_20260806_151046_217d6e03", "split": "Security_guard_smoking", "event_type": "Guard_Policy_Violation", "label_source": "folder"},
    ]
    summary, dupes = audit_datastec_hygiene(records)
    assert summary["n_total_records"] == 4
    assert summary["n_unique_stems"] == 3
    assert summary["n_duplicates"] == 1
    assert summary["n_label_conflicts"] == 1
    assert summary["suspicious_normal_filenames"] == ["stec_TR_M_C_P__1_051_0_f592738e"]
    assert summary["domain_counts"]["smarthome_ring"] == 1  # counted on deduplicated unique set
    assert len(dupes) == 1


def test_audit_cli_from_results_on_real_committed_files_and_assert_clean_fails(tmp_path: Path):
    out_json = tmp_path / "hygiene.json"
    out_dupes = tmp_path / "dupes.csv"
    # Runs against real committed results/datastec_vlm_preds_labelled.jsonl + results/datastec_smarthome_gt_audit.csv
    rc = main(["--from-results", "--out-json", str(out_json), "--out-dupes", str(out_dupes)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["n_total_records"] == 547
    assert data["n_duplicates"] == 42
    assert data["n_label_conflicts"] >= 10
    # --assert-clean returns non-zero when duplicates exist
    rc_strict = main(["--from-results", "--out-json", str(out_json), "--out-dupes", str(out_dupes), "--assert-clean"])
    assert rc_strict == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_audit_datastec_hygiene.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'scripts.audit_datastec_hygiene'`

- [ ] **Step 3: Implement `scripts/audit_datastec_hygiene.py`**

Implement `audit_datastec_hygiene`, `load_records_from_results`, `load_records_from_manifest`, atomic JSON/CSV writers, and `main()`. Verify on the real committed files (`--from-results`) that it reproduces the exact forensic counts (`547` total, `505` unique stems, `42` duplicates, `3` `*_0` suspicious filenames in `TRỘM CẮP`).

- [ ] **Step 4: Run test & generate committed audit artifacts**

Run:
```bash
python3 -m pytest tests/vad_suite/test_audit_datastec_hygiene.py -v
python3 scripts/audit_datastec_hygiene.py --from-results \
    --out-json results/datastec_hygiene_audit.json \
    --out-dupes results/datastec_hygiene_duplicates.csv
```
Expected: Tests PASS; `results/datastec_hygiene_audit.json` and `results/datastec_hygiene_duplicates.csv` generated with `547 -> 505` unique stems (`42` duplicates).

- [ ] **Step 5: Commit**

```bash
git add scripts/audit_datastec_hygiene.py tests/vad_suite/test_audit_datastec_hygiene.py \
        results/datastec_hygiene_audit.json results/datastec_hygiene_duplicates.csv
git commit -m "feat(datastec): add hygiene audit CLI and commit 547-video duplicate/conflict audit"
```

---

### Task 6: Run Clean Leak-Free Benchmarks on GB10 (CPU-only, ~3 min) & Sync Results

**Files:**
- Create (on GB10, synced back to repo):
  - `results/eval_D1_v7_smarthome_ring_237.json`
  - `results/eval_D1_v7_smarthome_ring_normref.json`
  - `results/eval_D1_v7_dedup_strict_all.json`

**Interfaces:**
- Consumes: `scripts/eval_datastec.py` (Tasks 2–4), `vad/datasets/datastec_hygiene.py` (Task 1), existing GB10 `manifests/datastec_videos.csv`, `cache/embeddings/`, `cache/pose_physics/`, `index/rag_v5c_pseudo/`, `checkpoints/temporal_mil_so400m_v2.pt`, and `results/datastec_smarthome_gt_labels.csv`.
- Produces: 3 leak-free, deduplicated evaluation JSONs (`fake=false`, CPU-executed, zero GPU needed).

- [ ] **Step 1: Sync updated code to GB10 (CPU-only; no GPU required)**

```bash
rsync -avz vad/ scripts/ results/datastec_smarthome_gt_labels.csv \
    gx10@100.104.163.47:~/vlm-anomalies-detection-v2/
```
*(If Tailscale is on the wrong profile, switch back to `aitopatom-d4ac` first; these 3 runs use `--device cpu` and take ~60 s each, so they do not touch the GPU.)*

- [ ] **Step 2: Run the 3 clean CPU evaluations on GB10**

```bash
ssh gx10@100.104.163.47 'cd ~/vlm-anomalies-detection-v2 && \
  # 1. Clean single-domain SmartHome-Bench Security GT (237 unique Ring clips, 0 duplicates, 0 domain shortcut)
  ~/vlm-lora-venv/bin/python scripts/eval_datastec.py \
    --manifest manifests/datastec_videos.csv \
    --checkpoint checkpoints/temporal_mil_so400m_v2.pt \
    --external-labels results/datastec_smarthome_gt_labels.csv \
    --exclude-unknown --deduplicate --domain-filter smarthome_ring --group-cv \
    --train-head --use-text-prototypes --use-motion-features \
    --pose-physics-dir cache/pose_physics --rag-bridge-dir index/rag_v5c_pseudo \
    --head-out checkpoints/datastec_head_v7_smarthome_ring.pt \
    --out results/eval_D1_v7_smarthome_ring_237.json --device cpu && \
  # 2. Training-free + normal-reference calibration on single-domain SmartHome-Bench Ring (25% normal bank)
  ~/vlm-lora-venv/bin/python scripts/eval_datastec.py \
    --manifest manifests/datastec_videos.csv \
    --checkpoint checkpoints/temporal_mil_so400m_v2.pt \
    --external-labels results/datastec_smarthome_gt_labels.csv \
    --exclude-unknown --deduplicate --domain-filter smarthome_ring \
    --calibrate-normal-proto --normal-calib-frac 0.25 \
    --out results/eval_D1_v7_smarthome_ring_normref.json --device cpu && \
  # 3. Full deduplicated + strict-guard-policy + group-CV across all unique labelled clips
  ~/vlm-lora-venv/bin/python scripts/eval_datastec.py \
    --manifest manifests/datastec_videos.csv \
    --checkpoint checkpoints/temporal_mil_so400m_v2.pt \
    --external-labels results/datastec_smarthome_gt_labels.csv \
    --exclude-unknown --deduplicate --strict-guard-policy --group-cv \
    --train-head --use-text-prototypes --use-motion-features \
    --pose-physics-dir cache/pose_physics --rag-bridge-dir index/rag_v5c_pseudo \
    --head-out checkpoints/datastec_head_v7_dedup_strict.pt \
    --out results/eval_D1_v7_dedup_strict_all.json --device cpu'
```

- [ ] **Step 3: Sync the 3 JSONs back and verify invariants**

```bash
rsync -avz gx10@100.104.163.47:~/vlm-anomalies-detection-v2/results/eval_D1_v7_*.json results/
python3 -c "
import json
for p in ['results/eval_D1_v7_smarthome_ring_237.json', 'results/eval_D1_v7_smarthome_ring_normref.json', 'results/eval_D1_v7_dedup_strict_all.json']:
    d = json.load(open(p))
    print(p, 'n_eval=', d['n_evaluated'], 'dupes_rm=', d['n_duplicates_removed'], 'conflicts=', d['n_label_conflicts'], 'auc=', d['zero_shot_video_auc'], 'domains=', list(d['domain_breakdown'].keys()))
"
```
Expected: `eval_D1_v7_smarthome_ring_237.json` has `n_evaluated=237` (or `237` labelled + `169` unknown excluded), `n_duplicates_removed=38` (or `42` before domain filter), `n_label_conflicts>=10`, `domains=['smarthome_ring']`.

- [ ] **Step 4: Commit verified v7 results**

```bash
git add results/eval_D1_v7_smarthome_ring_237.json \
        results/eval_D1_v7_smarthome_ring_normref.json \
        results/eval_D1_v7_dedup_strict_all.json
git commit -m "results(datastec): commit leak-free deduplicated v7 single-domain and strict-policy benchmarks"
```

---

### Task 7: Honest Report & README Update + Full Verification Gate

**Files:**
- Create: `notes/2026-12-29-datastec-hygiene-results.md`
- Modify: `README.md` (Data_stec row in summary table)
- Modify: `report/04c-v3b-and-datastec.md` (Section `4c.3` / `4c.7` Data_stec audit & clean v7 table)
- Modify: `report/05-ket-luan.md` (Section `5.1` / `5.2` Data_stec numbers & honest limitation)

**Interfaces:**
- Consumes: exact numbers from `results/datastec_hygiene_audit.json`, `results/eval_D1_v7_smarthome_ring_237.json`, `results/eval_D1_v7_smarthome_ring_normref.json`, `results/eval_D1_v7_dedup_strict_all.json`.
- Produces: updated Vietnamese report chapters + `README.md` + experiment note with zero unverified claims.

- [ ] **Step 1: Write `notes/2026-12-29-datastec-hygiene-results.md`**

Document:
1. Full 4-item forensic audit table (`42` duplicates, `12` conflicting labels, `169` out-of-scope wildlife/pet/kid clips, `28` single-shoot guard clips, `3` `*_0` filenames in `TRỘM CẮP`).
2. Clean single-domain `SmartHome-Bench` Ring results (`eval_D1_v7_smarthome_ring_237.json` + training-free normal-reference calibration `eval_D1_v7_smarthome_ring_normref.json`).
3. Clean deduplicated + strict-guard-policy + group-CV multi-domain results (`eval_D1_v7_dedup_strict_all.json`), including the honest `domain_breakdown` and `single_group_classes`.

- [ ] **Step 2: Update `README.md`, `report/04c-v3b-and-datastec.md`, and `report/05-ket-luan.md`**

- Reframe `Data_stec` as a **real-world enterprise domain-transfer & data-hygiene case study** (while keeping UCF-Crime `89.72%` / `88.90%` and XD-Violence `94.89%` as the primary benchmarks).
- Replace the leaky `378`-video numbers with the deduplicated `v7` numbers verbatim from the committed JSONs, explicitly noting why raw zero-shot AUC collapsed on Ring (`50.45%`) and how normal-reference calibration / supervised head behaves without domain shortcuts or duplicate leakage.

- [ ] **Step 3: Run full verification gate**

```bash
python3 -m pytest -q
python3 scripts/check_leakage.py --check-all
python3 scripts/audit_report_numbers.py
```
Expected:
- `pytest`: all tests PASS (`> 1000` passed, `0` failed).
- `check_leakage.py`: `0 leakage` on UCF + XD.
- `audit_report_numbers.py`: `46/46 PASS` (0 FAIL).

- [ ] **Step 4: Commit**

```bash
git add notes/2026-12-29-datastec-hygiene-results.md README.md \
        report/04c-v3b-and-datastec.md report/05-ket-luan.md
git commit -m "docs(datastec): reframe Data_stec as data-hygiene case study with leak-free v7 numbers"
```
