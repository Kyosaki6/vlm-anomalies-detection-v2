# Target Remaining Weak Per-Label Classes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the remaining per-label performance gaps identified in the Dec 13–14 `v3b` and `Data_stec` evaluations without regressing headline UCF-Crime (`89.19%` AUC), XD-Violence (`93.62%` AUC / `80.24%` macro), or `Data_stec` (`0.9295` AUC / `0.8302` Stealing F1) metrics:
- **UCF-Crime VLM Regressions:** Recover `Burglary` (`79.31% → 62.71%`, `-16.60%`), `Robbery` (`90.46% → 75.45%`, `-15.01%`), and `Abuse` (`69.32% → 62.00%`, `-7.32%`) where symmetric VLM residual fusion suppresses high-confidence Tier-1 detections on dark/subtle clips.
- **UCF-Crime `Shoplifting` (`61.73%` VidAUC, `5.98%` PoolAP) & XD-Violence `RoadAccidents` (`65.78%` VidAUC, `47.25%` PoolAP):** Improve subtle-interaction recall via domain-grounded VLM prompt cues and short-window dense sampling.
- **`Data_stec` (`D1`) Ultra-Low-Shot `Unauthorized_Access` (`n = 3`, `0.00` F1) & `SmartHome Bench LLM` (`406` `"Unknown"`):** Add a prototype-logit shrinkage fallback for ultra-low-shot classes (`support < 5`) and optional external label-CSV join for `SmartHome Bench LLM`.

**Architecture:** Three independent, composable tracks:
1. **Asymmetric Confidence-Gated VLM Residual Fusion (`vad/verify/qwen3_soft.py` + `scripts/eval_c3_soft_vlm.py`):** Split `vlm_weight` into `vlm_weight_up` (when `p_cal > s_base`) and `vlm_weight_down` (when `p_cal < s_base`, additionally attenuated when `s_base >= high_conf_floor`), calibrated strictly on `val_tune` using existing JSONL verdict caches (zero VLM re-inference cost for weight tuning).
2. **Subtle-Anomaly VLM Prompt & Peak-Window Tuning (`vad/verify/qwen3_soft.py`):** Add a `"cctv_subtle"` prompt variant explicitly instructing Qwen3-VL to inspect subtle retail concealment, low-light forced entry, and sudden vehicle collisions/swerves (still strictly zero-leakage — never used in Tier-1 detection), plus optional multi-peak clip planning (`max_clips_per_video`) for long retail/traffic videos.
3. **Low-Shot Prototype-Logit Shrinkage + External Label Join for `Data_stec` (`scripts/eval_datastec.py`):** For classes with tiny training support (`count < low_shot_threshold`, e.g., `Unauthorized_Access` with `n=3`), blend the supervised MLP's log-probabilities with temperature-scaled SigLIP 2 text-prototype cosine scores (`alpha_proto`), and add `--external-labels` CSV join (`video_id,event_type`) so `SmartHome Bench LLM` labels can be ingested cleanly as soon as an annotation file is provided.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, SigLIP 2, Qwen3-VL-8B (`vad/verify/qwen3_soft.py`), pytest (`tests/vad_suite/`), GB10 for verdict-cache re-eval / optional VLM re-scoring.

**Baseline References:**
- UCF-Crime `C3_v3b_replay`: `results/eval_C3_v3b_replay_ucf.json` (`89.19%` micro AUC, `73.60%` macro VidAUC; `Burglary` 62.71%, `Robbery` 75.45%, `Shoplifting` 61.73%).
- XD-Violence `C3_v3b_joint`: `results/eval_C3_v3b_joint_xd.json` (`92.97%` micro AUC, `75.12%` micro AP; `RoadAccidents` 65.78% VidAUC / 47.25% PoolAP).
- `Data_stec` `D1` 6-class labelled: `results/eval_D1_v2_overhaul_labelled_datastec.json` (`0.6332` 6-class OOF macro F1; `Unauthorized_Access` 0.00 on `n=3`).

## Global Constraints

- Python 3.10 compatible: `from __future__ import annotations`, no `StrEnum`.
- Read CSV/JSON with `encoding="utf-8-sig"`.
- Zero test-set tuning: tune `vlm_weight_up`, `vlm_weight_down`, and `high_conf_floor` strictly on `val_tune` (`manifests/ucf_val_tune.csv` / `manifests/xd_val_tune.csv`), never on `ucf_test.csv` or `xd_test.csv`.
- Backward compatibility: existing `fuse_vlm_residual(..., vlm_weight=0.15)` call sites must produce byte-identical outputs when `vlm_weight_down` is omitted (`None` defaults to `vlm_weight`).
- Unit tests in `tests/vad_suite/` MUST run offline on CPU without downloading models or requiring a GPU.
- Atomic JSON writes with `allow_nan=False`.

## Review Focus

- **Backward-compatible `fuse_vlm_residual` defaults:** Calling `fuse_vlm_residual(s_base, fps, verdicts, vlm_weight=0.15)` without new kwargs must match the exact pre-change symmetric formula.
- **High-confidence Tier-1 protection:** When `s_base >= high_conf_floor` and `p_cal < s_base`, suppression must be bounded by `vlm_weight_down` (including `0.0` for boost-only mode) without creating NaN/Inf or out-of-`[0, 1]` scores.
- **Low-shot prototype shrinkage in `cross_validate_datastec_head`:** The support count used to trigger prototype shrinkage MUST come strictly from each fold's **training split** (`tr_idx`), never from the full dataset (zero fold leakage).
- **External label CSV validation in `eval_datastec.py`:** Reject unknown/malformed event labels or duplicate conflicting `video_id` rows cleanly rather than silently corrupting `mapped_labels`.

---

### Task 1: Asymmetric Confidence-Gated VLM Residual Fusion

**Files:**
- Modify: `vad/verify/qwen3_soft.py:271-315`
- Modify: `scripts/eval_c3_soft_vlm.py` (CLI flags `--vlm-weight-down`, `--high-conf-floor`)
- Test: `tests/vad_suite/test_qwen3_soft.py`

**Interfaces:**
- Produces:
  - Extended `fuse_vlm_residual(s_base, sample_fps, verdicts, vlm_weight=0.15, vlm_temp=3.0, decay_tau_s=6.0, vlm_weight_down=None, high_conf_floor=0.75) -> np.ndarray`.
    - When `vlm_weight_down is None`: symmetric behavior (`w_down = vlm_weight`), 100% backward compatible.
    - When `p_cal >= base`: apply `vlm_weight * best_m` (boost).
    - When `p_cal < base`: apply `w_down * best_m`, and if `base >= high_conf_floor`, attenuate further by `(1.0 - base) / max(1.0 - high_conf_floor, 1e-6)` so near-certain Tier-1 peaks (`0.90+`) are protected from dark-scene VLM false negatives.
  - CLI flags `--vlm-weight-down` (float, default `None`) and `--high-conf-floor` (float, default `0.75`) in `scripts/eval_c3_soft_vlm.py`.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_qwen3_soft.py`**
  - Verify symmetric parity when `vlm_weight_down=None`.
  - Verify boost-only (`vlm_weight=0.2, vlm_weight_down=0.0`) lifts `s_base=0.3` when `p_vlm=0.95` and never lowers `s_base=0.85` when `p_vlm=0.05`.
  - Verify invalid `vlm_weight_down < 0` or `> 1` raises `ValueError`.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_qwen3_soft.py -k asymmetric -v`
- [ ] **Step 3: Implement asymmetric gating in `vad/verify/qwen3_soft.py` and wire CLI flags in `scripts/eval_c3_soft_vlm.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_qwen3_soft.py tests/vad_suite/test_eval_xd_pipeline.py -v`
  - Commit: `feat(vlm): add asymmetric confidence-gated VLM residual fusion`

---

### Task 2: Subtle-Anomaly VLM Prompt Variant (`cctv_subtle`) & Multi-Peak Clip Planning

**Files:**
- Modify: `vad/verify/qwen3_soft.py` (`PROMPT_DOMAINS`, `_build_yesno_prompt`, `plan_peak_centered_clips`)
- Modify: `scripts/eval_c3_soft_vlm.py` (`--prompt-domain` choices)
- Test: `tests/vad_suite/test_prompt_domain.py`, `tests/vad_suite/test_qwen3_soft.py`

**Interfaces:**
- Produces:
  - `PROMPT_DOMAINS = ("cctv", "cctv_subtle", "general")`.
  - `"cctv_subtle"` system/user prompt explicitly draws VLM attention to subtle retail concealment/shoplifting, low-light forced entry/tampering, and sudden vehicle impacts/swerves — without leaking class labels into Tier-1.
  - Optional `max_peaks: int = 1` in `plan_peak_centered_clips` (for windows > 20 s or multi-peak retail clips, ensuring short 2–5 s concealment peaks aren't missed by a single center crop).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_prompt_domain.py`**
  - Verify `"cctv_subtle"` is in `PROMPT_DOMAINS`, produces distinct prompt text mentioning subtle concealment/low-light intrusion/vehicle impact cues, and rejects unknown domains.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_prompt_domain.py -v`
- [ ] **Step 3: Implement `"cctv_subtle"` prompt and wire into `scripts/eval_c3_soft_vlm.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_prompt_domain.py tests/vad_suite/test_qwen3_soft.py -v`
  - Commit: `feat(vlm): add cctv_subtle prompt domain for shoplifting, night burglary, and traffic impacts`

---

### Task 3: `Data_stec` Low-Shot Prototype-Logit Shrinkage & External Label CSV Join

**Files:**
- Modify: `scripts/eval_datastec.py`
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Produces:
  - `load_external_labels(csv_path: Path) -> dict[str, str]` reading `video_id,event_type` (UTF-8-SIG), validating canonical event names and rejecting duplicate conflicting `video_id` rows.
  - `predict_with_prototype_shrinkage(mlp_logits: np.ndarray, proto_sim: np.ndarray, train_counts: np.ndarray, low_shot_threshold: int = 5, proto_alpha: float = 0.7, proto_temp: float = 0.07) -> np.ndarray`: for classes where `train_counts[c] < low_shot_threshold`, blends softmax MLP probability with temperature-scaled SigLIP 2 prototype cosine score so `Unauthorized_Access` (`n = 3`) can be predicted out-of-fold without overfitting a 256-unit MLP.
  - CLI flags `--external-labels` (optional path) and `--low-shot-proto-alpha` (float, default `0.0` to preserve exact existing behavior unless enabled).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_eval_datastec.py`**
  - Test `predict_with_prototype_shrinkage` rescues a 2-sample class when prototype similarity aligns with the held-out sample while leaving high-support classes (`count >= 5`) untouched.
  - Test `load_external_labels` overrides `"SmartHome Bench LLM"` `"Unknown"` labels and raises `ValueError` on conflicting duplicate `video_id`s.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_eval_datastec.py -k "prototype_shrinkage or external_labels" -v`
- [ ] **Step 3: Implement `load_external_labels`, `predict_with_prototype_shrinkage`, and wire into `cross_validate_datastec_head` + `evaluate_datastec`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_eval_datastec.py -v`
  - Commit: `feat(datastec): add low-shot prototype shrinkage and external label CSV join`

---

### Task 4: GB10 Verification Runbook (Zero Re-Inference First, Then Targeted VLM Re-Eval)

- [ ] **Step 1: Fast CPU/cache-only sweep on `val_tune` (no GPU needed)**
  - Sweep `vlm_weight_down` ∈ `{0.0, 0.03, 0.05, 0.10}` and `high_conf_floor` ∈ `{0.65, 0.75, 0.85}` on `manifests/ucf_val_tune.csv` and `manifests/xd_val_tune.csv` using existing cached JSONL verdicts.
  - Lock the best `val_tune` hyperparameters, then evaluate once on locked `ucf_test.csv` (`results/eval_C3_v3b_asym_ucf.json`) and `xd_test.csv` (`results/eval_C3_v3b_asym_xd.json`).
- [ ] **Step 2: Run `Data_stec` low-shot prototype shrinkage eval on GB10 CPU**
  ```bash
  CUDA_VISIBLE_DEVICES="" ~/vlm-lora-venv/bin/python scripts/eval_datastec.py \
    --manifest manifests/datastec_videos.csv \
    --checkpoint checkpoints/temporal_mil_so400m_v2.pt \
    --use-text-prototypes --train-head --exclude-unknown \
    --low-shot-proto-alpha 0.7 --cv-folds 5 \
    --out results/eval_D1_v2_lowshot_datastec.json --device cpu
  ```
- [ ] **Step 3: Optional GPU re-scoring with `--prompt-domain cctv_subtle` (only when GB10 gate says `go` and `nvidia-smi` shows 0 foreign compute PIDs)**
  - Run `scripts/eval_c3_soft_vlm.py --prompt-domain cctv_subtle` into a separate verdict cache (`results/c3_soft_verdicts_v3b_subtle.jsonl`) and compare `Shoplifting` / `Burglary` / `Robbery` VidAUC against `results/eval_C3_v3b_replay_ucf.json`.
- [ ] **Step 4: Exit Criteria**
  - UCF `C3` headline micro AUC **>= 89.19%** (no regression) AND `Burglary` / `Robbery` VLM delta recovers from `-16.6%` / `-15.0%` to **`>= -3.0%`** (macro VidAUC target **`>= 76.0%`**).
  - XD `C3` `RoadAccidents` VLM delta recovers from `-5.8%` to **`>= -1.0%`** without dropping overall micro AP (`>= 75.5%`).
  - `Data_stec` `Unauthorized_Access` (`n = 3`) 5-fold OOF F1 improves from **`0.00` to `>= 0.50`** while preserving `Stealing >= 0.80` and 6-class OOF macro F1 **`>= 0.72`**.
  - Record results in `notes/2026-12-14-weak-per-label-results.md` and regenerate figures via `python scripts/make_v3b_figures.py`.
