# Data_stec (`D1`) Per-Label Overhaul Implementation Plan (Handoff: Thành)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Owner:** Thành (Part 3 — independent of Thịnh's Parts 1 & 2 work on UCF/XD MIL + C1/C3 eval; zero overlapping files).

**Goal:** Fix `Data_stec` (`D1`) per-label classification and zero-shot detection where `406 / 547` videos currently fall into `"Unknown"`, `Stealing` has `0.3158` F1 (25% recall), `Unauthorized_Access` has `0.00` F1, and `Sleeping_On_Duty` / `Unauthorized_Access` / `Fighting` get `0%–18%` zero-shot MIL recall.

**Architecture:** First audit `manifests/datastec_videos.csv` folder names and expand `map_datastec_folder_to_event()` in `scripts/eval_datastec.py` so real incident folders map to canonical S-TEC classes instead of `"Unknown"`. Next replace global `mean + max` pooling in `DataStecMultiClassHead` with MIL-attention-weighted pooling (weighting frame embeddings by the Tier-1 MIL anomaly curve so localized events like `Stealing` aren't washed out by normal frames), fused with zero-shot SigLIP 2 text-prototype cosine features for S-TEC classes (enabling generalization on 1–10 sample classes like `Unauthorized_Access` and `Sleeping_On_Duty`). Finally add stratified 5-fold cross-validation reporting so tiny validation supports (`n=1, 2, 3`) aren't noisy single-split dice rolls.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, SigLIP 2 text embeddings (`vad/embed/siglip.py`), pytest (`tests/vad_suite/test_eval_datastec.py`).

**Baseline Reference:** `results/eval_D1_joint_replay_datastec.json` (`zero_shot_video_auc=0.7679`, `val_accuracy=0.8545`, `val_macro_f1=0.6026`, `Unknown=406/547`).

## Global Constraints

- Python 3.10 compatible: `from __future__ import annotations`, no `StrEnum`.
- Read CSV/JSON with `encoding="utf-8-sig"`.
- Unit tests in `tests/vad_suite/test_eval_datastec.py` MUST NOT download SigLIP 2 or require a GPU (pass synthetic text-prototype vectors in tests).
- Never modify `vad/models/temporal_mil.py`, `scripts/train_temporal_mil.py`, `scripts/eval_temporal_mil.py`, or `scripts/eval_c3_soft_vlm.py` (those belong to Thịnh's Parts 1 & 2 branch).
- Atomic JSON write with `allow_nan=False`.

## Review Focus

- **Unicode / Vietnamese folder names (NFC vs NFD, `đ`/`Đ`, mixed underscores/spaces):** `map_datastec_folder_to_event` must normalize accents and separators consistently so folders like `"Trộm cắp"`, `"Đánh nhau"`, `"Ngã"`, `"Ngủ gật"`, `"Trèo tường"` never silently fall into `"Unknown"`.
- **Flat / all-zero MIL probabilities in `attention_pool_video_embedding`:** When Tier-1 MIL outputs near-zero probabilities on `Sleeping_On_Duty` or `Unauthorized_Access`, softmax/normalized weights must still produce a finite, non-zero pooled vector (no `0/0` NaN).
- **Single-sample or 2-sample classes in stratified k-fold CV:** Classes with fewer samples than `n_splits` (e.g., `Unauthorized_Access` with `n=3` under 5-fold CV) must not crash split generation; place each sample in distinct folds and aggregate out-of-fold predictions globally for per-class F1.
- **Missing or disabled text-prototype mode:** `evaluate_datastec(..., use_text_prototypes=False)` must remain runnable offline/CPU-only without instantiating `SigLIPEmbedder`.
- **Unmapped folders visibility:** `evaluate_datastec()` must report `"unknown_folder_breakdown": dict[str, int]` in the output JSON so any remaining `"Unknown"` folders are immediately visible instead of silently hidden.

---

### Task 1: Audit `Data_stec` Folder Names & Eliminate `"Unknown"` Bucket

**Files:**
- Modify: `scripts/eval_datastec.py:48-78`, `scripts/eval_datastec.py:250-318`
- Modify: `configs/graphrag_sop.yaml` (only if new S-TEC canonical classes are discovered)
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Produces:
  - Updated `map_datastec_folder_to_event(split_or_path: str) -> tuple[str, bool]` covering all actual `Data_stec` Vietnamese/English folder names.
  - `evaluate_datastec()` output JSON adds `"unknown_folder_breakdown": dict[str, int]` (top unmapped raw folder names and their counts).

- [ ] **Step 1: Audit raw folder names on GB10**

Run on GB10 where `manifests/datastec_videos.csv` lives:
```bash
python3 -c '
import csv
from collections import Counter
from scripts.eval_datastec import map_datastec_folder_to_event
with open("manifests/datastec_videos.csv", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
unk = Counter()
for r in rows:
    raw = r.get("split") or r.get("path", "")
    ev, _ = map_datastec_folder_to_event(raw)
    if ev == "Unknown":
        unk[raw] += 1
for k, v in unk.most_common(40):
    print(f"{v:4d}  {k}")
'
```
Record every folder name accounting for the 406 `"Unknown"` videos and assign each to a canonical S-TEC class in `configs/graphrag_sop.yaml` (or `"Normal"` if benign).

- [ ] **Step 2: Write the failing test**

Add to `tests/vad_suite/test_eval_datastec.py`:

```python
def test_map_datastec_vietnamese_variants_and_unknown_breakdown():
    from scripts.eval_datastec import map_datastec_folder_to_event

    assert map_datastec_folder_to_event("Trộm cắp tài sản") == ("Stealing", True)
    assert map_datastec_folder_to_event("Đánh nhau gây rối") == ("Fighting", True)
    assert map_datastec_folder_to_event("Người ngã bất tỉnh") == ("Fallen_Person", True)
    assert map_datastec_folder_to_event("Bảo vệ ngủ gật") == ("Sleeping_On_Duty", True)
    assert map_datastec_folder_to_event("Trèo tường đột nhập") == ("Unauthorized_Access", True)
    # Add assertions for every folder discovered in Step 1
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_eval_datastec.py::test_map_datastec_vietnamese_variants_and_unknown_breakdown -v`
Expected: FAIL on unmapped folder variants.

- [ ] **Step 4: Update `map_datastec_folder_to_event()` and add `unknown_folder_breakdown`**

- Expand token rules in `map_datastec_folder_to_event()` for all audited folder names (including `"dot nhap"`, `"treo tuong"`, `"bat tinh"`, `"te nga"`, plus the exact folder names from Step 1).
- In `evaluate_datastec()`, track `unknown_folders = Counter()` whenever `ev_label == "Unknown"` and add `"unknown_folder_breakdown": dict(unknown_folders.most_common(50))` to the result JSON.

- [ ] **Step 5: Run tests and commit**

Run: `python -m pytest tests/vad_suite/test_eval_datastec.py -v`
Expected: PASS

```bash
git add scripts/eval_datastec.py tests/vad_suite/test_eval_datastec.py
git commit -m "feat(datastec): expand folder-to-event taxonomy mapping and log unknown breakdown"
```

---

### Task 2: MIL-Attention-Weighted Pooling + Zero-Shot SigLIP 2 Prototype Features

**Files:**
- Modify: `scripts/eval_datastec.py:80-115`, `scripts/eval_datastec.py:224-345`
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Produces:
  - `STEC_CLASS_PROMPTS: dict[str, list[str]]` (2–3 descriptive CCTV prompts per S-TEC class: `Normal`, `Stealing`, `Fighting`, `Fallen_Person`, `Sleeping_On_Duty`, `Unauthorized_Access`, `Crowd_Surge`, `Unattended_Luggage`, `Fire_Leak_Damage`).
  - `attention_pool_video_embedding(embs: np.ndarray, mil_probs: np.ndarray, temperature: float = 0.25) -> np.ndarray` returning `(3 * D,)` float32 vector `[mean, max, mil_attn_weighted_mean]`.
  - `compute_prototype_features(embs: np.ndarray, mil_probs: np.ndarray, proto_embs: np.ndarray) -> np.ndarray` returning `(2 * C,)` float32 vector `[max_frame_cos_sim, mil_weighted_cos_sim]` per class prototype.
  - `DataStecMultiClassHead(in_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.3)` accepts exact `feat_dim` (no hardcoded `in_dim * 2` assumption).

- [ ] **Step 1: Write the failing test**

Add to `tests/vad_suite/test_eval_datastec.py`:

```python
def test_attention_pool_and_prototype_features_focus_on_anomaly_peak():
    from scripts.eval_datastec import (
        attention_pool_video_embedding,
        compute_prototype_features,
    )

    # 9 normal frames (unit vector on axis 0) + 1 stealing frame (unit vector on axis 1)
    embs = np.zeros((10, 8), dtype=np.float32)
    embs[:9, 0] = 1.0
    embs[9, 1] = 1.0
    probs = np.array([0.05] * 9 + [0.95], dtype=np.float32)

    pooled = attention_pool_video_embedding(embs, probs, temperature=0.2)
    assert pooled.shape == (24,)
    assert np.isfinite(pooled).all()
    attn_slice = pooled[16:]
    # Attention-pooled slice must weight axis 1 much higher than global mean (0.1)
    assert attn_slice[1] > 0.5

    # Flat all-zero MIL probs must still be finite (no 0/0 NaN)
    pooled_zero = attention_pool_video_embedding(embs, np.zeros(10, dtype=np.float32))
    assert np.isfinite(pooled_zero).all()

    # Prototype similarity feature shape = (2 * C,)
    protos = np.eye(8, dtype=np.float32)[:3]  # 3 classes
    pfeat = compute_prototype_features(embs, probs, protos)
    assert pfeat.shape == (6,)
    assert pfeat[1] == pytest.approx(1.0, abs=1e-5)  # max sim to class 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_eval_datastec.py::test_attention_pool_and_prototype_features_focus_on_anomaly_peak -v`
Expected: FAIL with `ImportError: cannot import name 'attention_pool_video_embedding'`

- [ ] **Step 3: Implement `attention_pool_video_embedding`, `compute_prototype_features`, and `STEC_CLASS_PROMPTS`**

- `attention_pool_video_embedding`: compute numerically stable softmax weights `w = softmax((mil_probs - max(mil_probs)) / temperature)` over `T`, compute `attn_v = (w[:, None] * embs).sum(axis=0)`, concatenate `[mean_v, max_v, attn_v]`.
- `compute_prototype_features`: L2-normalize `embs` and `proto_embs`, compute `sim = embs @ proto_embs.T` `(T, C)`, return `np.concatenate([sim.max(axis=0), (w[:, None] * sim).sum(axis=0)])`.
- Update `DataStecMultiClassHead.__init__(self, feat_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.3)` so it works cleanly with `3*D` or `3*D + 2*C` input features.
- Add `--use-text-prototypes` CLI flag to `scripts/eval_datastec.py` (default `False` so offline tests stay fast; enabled on GB10 runs). When enabled, embed `STEC_CLASS_PROMPTS` once via `SigLIPEmbedder`, average per-class prompts, L2-normalize, and concatenate `compute_prototype_features(...)` onto each video's pooled feature vector.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/vad_suite/test_eval_datastec.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_datastec.py tests/vad_suite/test_eval_datastec.py
git commit -m "feat(datastec): add MIL-attention pooling and zero-shot SigLIP 2 prototype features"
```

---

### Task 3: Stratified K-Fold Cross-Validation & Per-Class Reporting

**Files:**
- Modify: `scripts/eval_datastec.py:107-222`, `scripts/eval_datastec.py:320-360`
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Produces:
  - `cross_validate_datastec_head(features: np.ndarray, labels: list[str], n_splits: int = 5, epochs: int = 80, lr: float = 1e-3, seed: int = 42, device: torch.device | str = "cpu") -> dict[str, Any]` returning out-of-fold `oof_accuracy`, `oof_macro_f1`, and `oof_per_class` across all videos (no tiny 1-sample val split luck).
  - CLI flag `--cv-folds` (default `5`; `0` disables CV).

- [ ] **Step 1: Write the failing test**

Add to `tests/vad_suite/test_eval_datastec.py`:

```python
def test_cross_validate_datastec_head_handles_tiny_classes():
    from scripts.eval_datastec import cross_validate_datastec_head

    rng = np.random.default_rng(42)
    # Class C has only 2 samples (< 5 folds)
    x_a = rng.normal(loc=2.0, size=(20, 16)).astype(np.float32)
    x_b = rng.normal(loc=-2.0, size=(15, 16)).astype(np.float32)
    x_c = rng.normal(loc=0.0, size=(2, 16)).astype(np.float32)
    feats = np.vstack([x_a, x_b, x_c])
    labels = ["Stealing"] * 20 + ["Normal"] * 15 + ["Unauthorized_Access"] * 2

    res = cross_validate_datastec_head(feats, labels, n_splits=5, epochs=15, seed=42, device="cpu")
    assert res["n_splits"] == 5
    assert res["n_evaluated"] == 37
    assert set(res["oof_per_class"].keys()) == {"Stealing", "Normal", "Unauthorized_Access"}
    assert res["oof_per_class"]["Unauthorized_Access"]["support"] == 2
    assert res["oof_accuracy"] > 0.7
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/vad_suite/test_eval_datastec.py::test_cross_validate_datastec_head_handles_tiny_classes -v`
Expected: FAIL with `ImportError: cannot import name 'cross_validate_datastec_head'`

- [ ] **Step 3: Implement `cross_validate_datastec_head` and wire `--cv-folds`**

- Assign each class's shuffled indices round-robin across folds `0..n_splits-1` (`fold_id = pos % n_splits`), so even a 2-sample class gets evaluated out-of-fold without crashing.
- For each fold, train `DataStecMultiClassHead` with inverse-frequency weights (clamped `[0.5, 10.0]`) + cosine LR on the `n_splits - 1` training folds, predict on the held-out fold, and collect all out-of-fold predictions.
- Compute global out-of-fold `oof_accuracy`, `oof_macro_f1`, and `oof_per_class` (`support`, `precision`, `recall`, `f1`).
- Attach `"cv_5fold": cv_res` inside `multiclass_head` in `evaluate_datastec()` when `cv_folds >= 2`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m pytest tests/vad_suite/test_eval_datastec.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add scripts/eval_datastec.py tests/vad_suite/test_eval_datastec.py
git commit -m "feat(datastec): add stratified k-fold OOF cross-validation for multi-class head"
```

---

### Task 4: GB10 Verification Runbook (Thành)

- [ ] **Step 1: Run upgraded `eval_datastec.py` on GB10**

```bash
python scripts/eval_datastec.py \
  --manifest manifests/datastec_videos.csv \
  --checkpoint checkpoints/temporal_mil_so400m_v2.pt \
  --use-text-prototypes --train-head --cv-folds 5 \
  --head-out checkpoints/datastec_multiclass_head_v2.pt \
  --out results/eval_D1_v2_overhaul_datastec.json
```

- [ ] **Step 2: Check exit criteria**
  - `"Unknown"` count drops from `406 / 547` to `< 20` (ideally `0` after Task 1 audit).
  - `Stealing` OOF F1 improves substantially above `0.3158` (target `>= 0.65`).
  - `oof_macro_f1` improves above `0.6026` (target `>= 0.75` across real S-TEC classes).
  - Commit `results/eval_D1_v2_overhaul_datastec.json` and summary note `notes/2026-12-13-datastec-overhaul-results.md`.
