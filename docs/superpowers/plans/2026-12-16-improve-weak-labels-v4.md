# Improve Remaining Weak Per-Label Classes (v4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve the remaining weak per-label classes across UCF-Crime, XD-Violence, and `Data_stec` identified after the Dec 14 `C3_v3b_ens_max` / `C3_v3b_asym` / `D1_v2_lowshot` runs (commit `f738491`), without regressing headline metrics (`89.72%` UCF micro AUC, `93.62%` XD micro AUC / `75.68%` AP, `0.9295` `Data_stec` zero-shot AUC / `0.8333` Stealing F1):

- **UCF-Crime `Burglary` (`67.79%` VidAUC vs `79.31%` C1, `-11.52%` VLM regression) & `Arson` (`63.86%` VidAUC):** Eliminate within-video peak inversion from VLM suppression on dark/long windows and add missing fire/smoke/arson cues to the subtle VLM prompt & GraphRAG SOPs.
- **UCF-Crime `Shoplifting` (`65.34%` VidAUC, `6.00%` PoolAP) & `RoadAccidents` (`73.81%` VidAUC, `14.10%` PoolAP) + XD-Violence `RoadAccidents` (`71.58%` VidAUC, `51.69%` PoolAP):** Fix short-burst (1–2 s) temporal dilution in both Tier-1 MIL and Tier-2 VLM clip planning/decay, add a video-background deviation channel (`e_t - mean(e)`) for low-motion anomalies, and route mid-confidence `[0.25, 0.50)` windows to VLM in boost-only mode.
- **`Data_stec` `Unauthorized_Access` (`n = 3`, `0.000` F1), `Fallen_Person` (`0.611` F1), `Sleeping_On_Duty` (`0.667` F1), `Fighting` (`0.704` F1):** Add temporal-motion / stillness summary features to the multiclass head, introduce Qwen3-VL temporal clip classification for motion-dependent low-shot classes (`Unauthorized_Access`), and triage the 406 `"Unknown"` (`SmartHome Bench LLM`) videos into `--external-labels`.

---

## Current Baseline & Per-Label Failure Diagnosis (Commit `f738491`)

| Dataset & Run | Weak Class | N | Baseline Metric | Root Cause Verified from Per-Video Breakdown |
|---|---|---:|---|---|
| **UCF `C3_v3b_ens_max`** (`results/eval_C3_v3b_ens_max_ucf.json`) | `Arson` | 9 | `63.86%` VidAUC, `25.90%` PoolAP | Mixed: Tier-1 misses slow/distant fires (`Arson007` 11.1%, `Arson009` 48.1%) **and** VLM regresses strong C1 videos (`Arson011` 80.3→41.6%, `Arson041` 62.3→39.5%). `SYSTEM_SOFT_SUBTLE` omits fire/smoke cues (`-6.42%` vs `cctv`). |
| | `Shoplifting` | 21 | `65.34%` VidAUC, **`6.00%`** PoolAP | Tier-1 blind spot (`C1` = `57.31%`; `Shoplifting031` 3.7%, `039` 18.7%, `049` 21.4%). Minimal global motion → `delta_proj(e_t - e_{t-1})` is near zero and scores stay below `trigger_threshold=0.5`, so VLM never inspects them. |
| | `Burglary` | 13 | `67.79%` VidAUC, `42.15%` PoolAP | **Peak-inversion by VLM** (`C1` was `79.31%`): `Burglary017` 86.8→21.1%, `037` 85.6→48.4%, `035` 95.3→62.8%, `032` 90.4→65.6%. On 45–80 s dark windows, VLM `"No"` punches a local trough over the Tier-1 peak while leaving surrounding frames untouched. |
| | `RoadAccidents` | 23 | `73.81%` VidAUC, **`14.10%`** PoolAP | Ultra-short 1–2 s impacts (`31–61` frames) are diluted by fixed `clip_s=10.0` (1.5 fps → only 1–2 impact frames) and smeared across ±12 s of normal traffic by fixed `decay_tau_s=6.0` (`RoadAccidents010` 99.1→55.4%). |
| | `Arrest` | 5 | `73.26%` VidAUC, `46.32%` PoolAP | Dominated by 1 outlier (`Arrest030` 37.8→20.5%); other 4 videos are 64.6–93.9%. |
| **XD `C3_v3b_asym`** (`results/eval_C3_v3b_asym_xd.json`) | `RoadAccidents` | 106 | `71.58%` VidAUC, `51.69%` PoolAP | Weakest of 6 XD classes (all others 78.3–89.4%). Same 1–2 s burst dilution at Tier-1 (`top_k_fracs` floor `0.03` too coarse for short crashes in long clips) + driving/crash ambiguity. |
| **`Data_stec` `D1_v2_lowshot`** (`results/eval_D1_v2_lowshot_datastec.json`) | `Unauthorized_Access` | 3 | **`0.000`** OOF F1 | All 3 clips (`NHẢY`) show fence-jumping; static SigLIP 2 text prototypes rank it #1 on `0/3` clips (confused with crouched/fallen poses). Mean MIL score `0.121`. |
| | `Fallen_Person` | 16 | `0.611` OOF F1 | Low precision (`0.55`): static lying posture confused with `Sleeping_On_Duty`. |
| | `Sleeping_On_Duty` | 10 | `0.667` OOF F1 | Near-zero MIL score (`0.0005` mean) because sleeping is completely static; multiclass head lacks temporal-stillness features. |
| | `Fighting` | 33 | `0.704` OOF F1 | Domain gap vs UCF/XD (`mean_mil_score=0.1425`, only 15.2% above threshold). |

---

## Architecture Overview (4 Composable Tracks)

1. **Track 1 — CPU-Only Fusion & Decay Fixes (Tasks 1):** Window-adaptive `decay_tau_s` and within-video peak-contrast suppression gating in `vad/verify/qwen3_soft.py::fuse_vlm_residual`. Zero new GPU inference; directly tests recovery of `Burglary` and `RoadAccidents` PoolAP on existing cached verdicts.
2. **Track 2 — Targeted VLM Prompting, Short-Window Zoom & Uncertainty Routing (Tasks 2–3):**
   - Add `cctv_subtle_v2` prompt domain with explicit fire/smoke/arson + low-light intrusion cues and update `configs/graphrag_sop.yaml` differentiators.
   - Add adaptive short-window temporal zoom (`--adaptive-clip-zoom`) to `plan_peak_centered_clips` so 1–4 s collisions get 4–6 s clips at 2.5–3.0 fps instead of 10 s clips.
   - Add uncertainty-band boost-only VLM routing (`--boost-trigger-threshold`) so mid-confidence `[0.25, 0.50)` windows (e.g. `Shoplifting`, slow `Arson`) are inspected by VLM with `w_down = 0.0`.
3. **Track 3 — Tier-1 `TemporalMILModel` v4 Upgrades (Task 4):**
   - Add gated video-background deviation channel (`--use-bg-delta`: `e_t - mean(e)`) alongside `--use-motion-delta` so slow/static-background anomalies (`Shoplifting`, `Arson`, night `Burglary`) stand out.
   - Add ultra-short burst scale `0.01` to `--top-k-fracs` (`0.01,0.03,0.0625,0.125,0.25`) for 1–2 s `RoadAccidents` on UCF & XD.
   - Test `class_balance_power = 0.75` (keeping `normal_share = 0.5` locked) to give weak abnormal classes more gradient share without inflating `FA/hr`.
4. **Track 4 — `Data_stec` Temporal Motion Features + Qwen3-VL Clip Typing & `Unknown` Triage (Tasks 5–6):**
   - Append 6 scale-invariant snippet-embedding motion/stillness summary features to `DataStecMultiClassHead` (standardized strictly inside each CV training fold).
   - Add `scripts/classify_datastec_vlm.py` for zero-shot Qwen3-VL 6-class+Normal clip classification (rescuing `Unauthorized_Access` `n=3` via temporal action understanding) and triaging the 406 `Unknown` (`SmartHome Bench LLM`) videos into a human-reviewable `--external-labels` CSV.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, SigLIP 2-SO400M, Qwen3-VL-8B-Instruct, pytest (`tests/vad_suite/`), NVIDIA GB10 (`gx10@aitopatom-d4ac`) for GPU runs.

---

## Global Constraints

- **Python 3.10 compatibility:** `from __future__ import annotations`; no `StrEnum`.
- **Encoding & I/O:** Read CSV/JSON/text with `encoding="utf-8-sig"`; atomic JSON writes with `allow_nan=False`.
- **Zero label leakage:** Class names MUST NEVER enter Tier-1 detection prompts or features; `python scripts/check_leakage.py --check-all` must report `OK: 0 leakage` before any training/eval run.
- **Zero test-set hyperparameter tuning:**
  - All Tier-1 hyperparameters (`use_bg_delta`, `top_k_fracs`, `class_balance_power`, checkpoints) are selected strictly on `manifests/ucf_val_tune.csv` + `manifests/xd_val_tune.csv`.
  - Because UCF/XD `val_tune` lacks frame-level temporal annotations and VLM verdicts are cached only on test splits, any fusion/routing parameter evaluated on test MUST be **pre-registered, structural, and zero-sweep** (no grid search on `ucf_test.csv` or `xd_test.csv`), documented explicitly in the results note.
  - Inside `Data_stec` 5-fold CV (`cross_validate_datastec_head`), all feature scalers, class weights, and low-shot thresholds MUST be fit strictly on `tr_idx` (zero fold leakage).
- **Backward compatibility:**
  - Legacy `TemporalMILModel` checkpoints (`v2`, `v3`, `v3b`) must load without error when `use_bg_delta=False`.
  - Default calls to `fuse_vlm_residual`, `plan_peak_centered_clips`, `evaluate_c3_soft_vlm`, and `evaluate_datastec` must remain byte-identical to `f738491` unless new opt-in flags are passed.
- **CPU-only unit tests:** Every test in `tests/vad_suite/` must run offline on CPU with no model downloads and no GPU.
- **GB10 GPU Gate:** Before any GPU job on GB10, check `notes/gb10-gate.md` and `nvidia-smi`; run CPU-only tasks with `CUDA_VISIBLE_DEVICES=""`.

---

## Review Focus

- **Rank preservation in `fuse_vlm_residual`:** Verify contrast-gated suppression (`contrast_gate_margin > 0`) protects localized Tier-1 peaks (`s_base(t) - median(s_base) >= margin`) while still suppressing flat high-baseline false positives on normal videos.
- **Adaptive decay bounds:** Verify `adaptive_decay=True` computes per-verdict decay `min(decay_tau_s, 0.5 * max(1.0, v.end_s - v.start_s))` and never divides by zero or produces NaN/Inf.
- **Background-delta masking in `TemporalMILModel`:** When `mask` has padding (`False`), the video mean embedding `mean(e)` MUST be computed **only over valid tokens (`mask == True`)**, never diluted by zero-padded tokens.
- **Fold-strict standardization in `eval_datastec.py`:** Motion summary features (`mean_delta`, `std_delta`, `max_delta`, `still_frac`, `p90_delta`, `mil_peak_ratio`) must be z-scored using `tr_idx` mean/std only, with safe `std + 1e-6` clamping.
- **Hostile inputs:** Every new helper must reject NaN/Inf, empty arrays, negative durations/thresholds, and invalid `video_id` path traversal (`../`).

---

### Task 1: Adaptive Decay & Peak-Contrast Suppression Gating (CPU-Only Fusion Fix)

**Targets:** UCF `Burglary` (`-11.52%` VLM regression), `RoadAccidents` (`14.10%` PoolAP), `Arson011/041` regressions.

**Files:**
- Modify: `vad/verify/qwen3_soft.py` (`fuse_vlm_residual`, lines 298–366)
- Modify: `scripts/eval_c3_soft_vlm.py` (CLI flags `--adaptive-decay`, `--contrast-gate-margin`)
- Test: `tests/vad_suite/test_qwen3_soft.py`

**Interfaces:**
- Extend `fuse_vlm_residual(...)` with two opt-in parameters (defaults preserve exact `f738491` behavior):
  - `adaptive_decay: bool = False`: when `True`, each verdict `v` uses `tau_v = min(decay_tau_s, max(1.0, 0.5 * (v.end_s - v.start_s)))` instead of a global `6.0 s` tail, preventing 1–4 s `RoadAccidents` verdicts from smearing over ±12 s of normal traffic.
  - `contrast_gate_margin: float | None = None`: when set (e.g., `0.25`), compute per-video baseline `med = float(np.median(base))` and local peak contrast `c = np.clip(base - med, 0.0, 1.0)`. When `p_cal < base` (suppression) and `c >= contrast_gate_margin`, attenuate `w_down` smoothly by `np.clip(1.0 - (c - contrast_gate_margin) / max(1.0 - contrast_gate_margin, 1e-6), 0.0, 1.0)`.
    - *Why this beats raw `high_conf_floor`:* A normal video with a flat high Tier-1 FP (`base ≈ 0.80`, `med ≈ 0.70`, `c = 0.10`) still gets full VLM suppression (`atten = 1.0`), preserving Micro AUC/AP. An anomalous dark burglary video with a localized Tier-1 peak (`base = 0.85`, `med = 0.05`, `c = 0.80`) is protected from peak-inversion!
- Wire `--adaptive-decay` (`action="store_true"`) and `--contrast-gate-margin` (`type=float, default=None`) into `scripts/eval_c3_soft_vlm.py` and record both in the output JSON `weights` / `fusion` metadata.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_qwen3_soft.py`**
  - Verify default call (`adaptive_decay=False, contrast_gate_margin=None`) is byte-identical to previous formula.
  - Verify `adaptive_decay=True` decays a 2 s clip verdict faster than a 12 s clip verdict at `dist = 4 s`.
  - Verify `contrast_gate_margin=0.25` preserves within-video ranking (`AUC = 1.0`) when a localized peak (`base=0.85`, `med=0.05`) receives `p_vlm=0.02`, while still suppressing a flat normal-video FP (`base=0.80`, `med=0.75`).
  - Verify invalid `contrast_gate_margin` (`< 0`, `>= 1`, `NaN`) raises `ValueError`.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_qwen3_soft.py -k "adaptive_decay or contrast_gate" -v`
- [ ] **Step 3: Implement in `vad/verify/qwen3_soft.py` and wire CLI flags in `scripts/eval_c3_soft_vlm.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_qwen3_soft.py tests/vad_suite/test_eval_xd_pipeline.py -v`
  - Commit: `feat(vlm): add adaptive verdict decay and within-video contrast suppression gating`

---

### Task 2: `cctv_subtle_v2` Prompt (Fire/Arson + Dark Burglary), GraphRAG Cues & Short-Window Temporal Zoom

**Targets:** UCF `Arson` (`63.86%` VidAUC), `RoadAccidents` (`73.81%` VidAUC / `14.10%` PoolAP), `Burglary` (`67.79%`), XD `RoadAccidents` (`71.58%`).

**Files:**
- Modify: `vad/verify/qwen3_soft.py` (`PROMPT_DOMAINS`, `SYSTEM_SOFT_SUBTLE_V2`, `plan_peak_centered_clips`)
- Modify: `configs/graphrag_sop.yaml` (enrich `Arson`, `Burglary`, `Shoplifting`, `RoadAccidents` visual cues & `CONFUSED_WITH` differentiators)
- Modify: `scripts/eval_c3_soft_vlm.py` (`--prompt-domain`, `--adaptive-clip-zoom`)
- Test: `tests/vad_suite/test_prompt_domain.py`, `tests/vad_suite/test_qwen3_soft.py`, `tests/vad_suite/test_graphrag.py`

**Interfaces:**
- Add `"cctv_subtle_v2"` to `PROMPT_DOMAINS = ("cctv", "cctv_subtle", "cctv_subtle_v2", "general")`:
  - Preserves all subtle cues from `cctv_subtle` (retail concealment, low-light forced entry/tampering, coercive counter confrontation, sudden vehicle collisions/swerves/pedestrian impacts) AND explicitly adds **small/distant flames, ignition, smoke plumes, deliberate fire-setting (`Arson`)**, and **nighttime indoor/exterior perimeter intrusion (`Burglary`)**.
- Extend `plan_peak_centered_clips(...)` with `adaptive_zoom: bool = False`:
  - When `adaptive_zoom=True` and `(w_end - w_start) <= 6.0`: set effective `eff_clip_s = max(4.0, min(clip_s, (w_end - w_start) + 2.0))` and `eff_clip_fps = max(clip_fps, 2.5)` (clamped to `[min_frames=8, max_frames=16]`).
  - For a 1.5 s `RoadAccidents` burst, this samples a 4.0 s window at ~3 fps (10–12 frames) instead of a 10.0 s window where 85% of frames are normal traffic.
- Update `configs/graphrag_sop.yaml` `events` entries for `Arson`, `Burglary`, `Shoplifting`, and `RoadAccidents` to add crisp visual differentiators (e.g., `Arson`: flickering orange/white flame glow, rising smoke column, person pouring/igniting near building or vehicle vs headlight glare/streetlights; `Burglary`: flashlight beam in dark room, prying door/window frame, rummaging behind counter after hours vs normal night cleaning).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_prompt_domain.py` and `tests/vad_suite/test_qwen3_soft.py`**
  - Verify `"cctv_subtle_v2"` is in `PROMPT_DOMAINS` and its system prompt mentions fire/smoke/arson alongside shoplifting, burglary, and vehicle collisions.
  - Verify `plan_peak_centered_clips(..., adaptive_zoom=True)` produces a `<= 5.0 s` clip with `>= 8` frames for a `1.5 s` window, while `adaptive_zoom=False` produces the exact legacy `10.0 s` clip.
  - Verify `configs/graphrag_sop.yaml` loads cleanly with `SurveillanceGraphRAG.from_yaml(...)`.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_prompt_domain.py tests/vad_suite/test_qwen3_soft.py -k "subtle_v2 or adaptive_zoom" -v`
- [ ] **Step 3: Implement `cctv_subtle_v2`, `adaptive_zoom`, GraphRAG SOP cues, and wire `--adaptive-clip-zoom` in `scripts/eval_c3_soft_vlm.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_prompt_domain.py tests/vad_suite/test_qwen3_soft.py tests/vad_suite/test_graphrag.py -v`
  - Commit: `feat(vlm): add cctv_subtle_v2 arson/burglary prompt, GraphRAG cues, and short-window zoom`

---

### Task 3: Uncertainty-Band Boost-Only VLM Routing for Missed Subtle Windows

**Targets:** UCF `Shoplifting` (`C1 = 57.31%`, `PoolAP = 6.00%`) and slow `Arson` windows whose Tier-1 scores sit in `[0.25, 0.50)` and never trigger Tier-2 VLM.

**Files:**
- Modify: `scripts/eval_c3_soft_vlm.py` (`evaluate_c3_soft_vlm`, CLI flag `--boost-trigger-threshold`)
- Test: `tests/vad_suite/test_eval_xd_pipeline.py` (or new `tests/vad_suite/test_c3_routing.py`)

**Interfaces:**
- Add `boost_trigger_threshold: float | None = None` to `evaluate_c3_soft_vlm(...)` and `--boost-trigger-threshold` to CLI:
  - Validation: if set, must satisfy `0.0 < boost_trigger_threshold < trigger_threshold`.
  - Behavior:
    1. Primary windows: `wins_main = candidate_windows(s_c2, sample_fps, threshold=trigger_threshold, video_id=vid)` — fused with the configured fusion weights (`vlm_weight`, `vlm_weight_down`, `contrast_gate_margin`).
    2. Secondary uncertainty windows: `wins_low = candidate_windows(s_c2, sample_fps, threshold=boost_trigger_threshold, video_id=vid)` filtered to windows with `max_score < trigger_threshold` (non-overlapping with `wins_main`).
    3. Verdicts from `wins_low` are fused **strictly boost-only** (`vlm_weight_down = 0.0`): if Qwen3-VL confirms a missed subtle shoplifting/arson clip (`p_cal > s_c2`), it lifts the score; if Qwen3-VL says `"No"`, it leaves `s_c2` untouched (zero risk of hurting normal videos or inverting rankings).
    4. Respects the same resumable JSONL verdict cache (`--verdict-cache`).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_c3_routing.py`**
  - Verify a window peaking at `0.35` (below `trigger_threshold=0.50`) is skipped when `boost_trigger_threshold=None`, scored and lifted when `boost_trigger_threshold=0.25` and `p_vlm=0.95`, and never lowered when `p_vlm=0.05`.
  - Verify `boost_trigger_threshold >= trigger_threshold` or `<= 0` raises `ValueError`.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_c3_routing.py -v`
- [ ] **Step 3: Implement dual-band boost-only routing in `scripts/eval_c3_soft_vlm.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_c3_routing.py tests/vad_suite/test_eval_xd_pipeline.py -v`
  - Commit: `feat(vlm): add uncertainty-band boost-only VLM routing for subtle Tier-1 misses`

---

### Task 4: Tier-1 `TemporalMILModel` v4 Upgrades (`bg_delta` + Burst `top_k=0.01`)

**Targets:** Tier-1 blind spots on UCF `Shoplifting` (`57.31%`), `Arson` (`62.67%`), `RoadAccidents` (`61.97%`), and XD `RoadAccidents` (`71.58%`).

**Files:**
- Modify: `vad/models/temporal_mil.py` (`TemporalMILModel.__init__`, `TemporalMILModel.forward`)
- Modify: `scripts/train_temporal_mil.py` (`--use-bg-delta`, checkpoint config serialization)
- Modify: `scripts/eval_temporal_mil.py` (`load_mil_checkpoint` reading `use_bg_delta` with default `False`)
- Test: `tests/vad_suite/test_temporal_mil.py`

**Interfaces:**
- Extend `TemporalMILModel.__init__(..., use_bg_delta: bool = False)`:
  - When `use_bg_delta=True`, instantiate `self.bg_proj` (same `Linear(in_dim, hidden_dim) -> LayerNorm -> GELU -> Dropout` structure as `delta_proj`) and `self.bg_gate = nn.Parameter(torch.tensor(0.2))`.
  - In `forward(x, mask=None, domain_ids=None)`:
    - Compute masked per-video mean embedding `bg`:
      ```python
      if mask is not None:
          w = mask.unsqueeze(-1).to(dtype=x.dtype)
          bg = (x * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)
          bg_diff = (x - bg) * w
      else:
          bg = x.mean(dim=1, keepdim=True)
          bg_diff = x - bg
      h = h + self.bg_gate * self.bg_proj(bg_diff)
      ```
    - *Why this helps `Shoplifting` / `Arson` / `Burglary`:* Static store aisles, parking lots, and dark rooms dominate raw SigLIP 2 embeddings; subtracting the video's own temporal mean isolates foreground deviations (concealment, small flame, intruder entering) even when frame-to-frame motion `e_t - e_{t-1}` is tiny.
- Training recipe additions (already supported via existing flags once `--use-bg-delta` is added):
  - `--use-bg-delta --use-motion-delta --domain-film --multiscale --top-k-fracs 0.01,0.03,0.0625,0.125,0.25`
  - `--balance-classes --class-balance-power 0.75` (with `normal_share=0.5` locked in `train_temporal_mil.py` from `v3b`).
- Checkpoint backward compatibility: `load_mil_checkpoint` defaults `use_bg_delta = bool(cfg.get("use_bg_delta", False))` so all `v2`/`v3`/`v3b` checkpoints load cleanly.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_temporal_mil.py`**
  - Test `TemporalMILModel(use_bg_delta=True)` forward pass with and without `mask` (verify padded positions do not alter valid-token `bg` mean!).
  - Test gradient flows to `bg_proj` and `bg_gate`.
  - Test legacy checkpoint dict (missing `use_bg_delta` key) loads cleanly via `load_mil_checkpoint`.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_temporal_mil.py -k "bg_delta" -v`
- [ ] **Step 3: Implement `use_bg_delta` in `vad/models/temporal_mil.py`, `scripts/train_temporal_mil.py`, and `scripts/eval_temporal_mil.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_temporal_mil.py tests/vad_suite/test_train_temporal_mil.py -v`
  - Commit: `feat(mil): add masked video-background deviation branch (use_bg_delta) for subtle anomalies`

---

### Task 5: `Data_stec` Temporal-Motion & Stillness Summary Features

**Targets:** `Data_stec` `Sleeping_On_Duty` (`0.667` F1, `mean_mil=0.0005`), `Fallen_Person` (`0.611` F1, confused with sleeping), `Fighting` (`0.704` F1).

**Files:**
- Modify: `scripts/eval_datastec.py` (`compute_temporal_motion_features`, `cross_validate_datastec_head`, `train_datastec_multiclass_head`, `evaluate_datastec`, CLI flag `--use-motion-features`)
- Test: `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Add `compute_temporal_motion_features(embs: np.ndarray, mil_probs: np.ndarray) -> np.ndarray` returning a 6-D `float32` vector per video:
  1. `mean_delta`: mean L2 embedding velocity `mean(||e_t - e_{t-1}||)` (0 if `T <= 1`).
  2. `std_delta`: std of embedding velocity (separates steady walking from bursty fall/fight).
  3. `max_delta`: peak velocity (captures sudden fall or fence jump).
  4. `still_frac`: fraction of consecutive steps with `||e_t - e_{t-1}|| < 0.05` (high for `Sleeping_On_Duty`, moderate for `Fallen_Person`, low for `Fighting`/`Unauthorized_Access`).
  5. `second_half_still_ratio`: ratio of mean velocity in second half vs first half (`log1p(v_2nd) - log1p(v_1st)` — strongly negative for `Fallen_Person` where a person falls then lies still, near zero for `Sleeping_On_Duty`).
  6. `mil_peak_score`: `max(mil_probs)` (preserves peak anomaly intensity without washing out short events).
- Wire `--use-motion-features` (`action="store_true"`, default `False` for backward compatibility):
  - Concatenate the 6-D motion vector to the pooled video embedding (+ optional prototype features) **after** z-scoring strictly on each fold's `tr_idx` (`(x - tr_mean) / (tr_std + 1e-6)`).
  - Save `motion_mean` and `motion_std` inside the checkpoint dict when `--head-out` is written.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_eval_datastec.py`**
  - Test `compute_temporal_motion_features` distinguishes a completely static video (`still_frac == 1.0`, `mean_delta == 0.0`), a fall-then-still video (`second_half_still_ratio < 0`), and a continuously moving video (`still_frac == 0.0`).
  - Test `T == 1` single-frame edge case returns finite 6-D vector without NaN/Inf.
  - Test `cross_validate_datastec_head(..., use_motion_features=True)` runs cleanly with zero fold leakage and improves/maintains OOF metrics on synthetic static-vs-dynamic data.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_eval_datastec.py -k "motion_features" -v`
- [ ] **Step 3: Implement `compute_temporal_motion_features` and wire `--use-motion-features` in `scripts/eval_datastec.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_eval_datastec.py -v`
  - Commit: `feat(datastec): add fold-standardized temporal motion and stillness features for multiclass head`

---

### Task 6: `Data_stec` Zero-Shot Qwen3-VL Clip Classifier & `Unknown` Triage Script

**Targets:** `Data_stec` `Unauthorized_Access` (`n = 3`, `0.000` F1 — cannot be fixed by static SigLIP 2 prototypes) and the 406 `"Unknown"` (`SmartHome Bench LLM`) videos.

**Files:**
- Create: `scripts/classify_datastec_vlm.py`
- Modify: `scripts/eval_datastec.py` (optional `--vlm-predictions` JSONL override/fallback for ultra-low-shot classes with `train_count < low_shot_threshold`)
- Test: `tests/vad_suite/test_classify_datastec_vlm.py`

**Interfaces:**
- `scripts/classify_datastec_vlm.py`:
  - Uses `Qwen3SoftVerifier` (or injectable runner for CPU tests) over 12–16 evenly sampled frames per video (or peak-centered 12 s clip if video > 20 s) with a strict 7-class JSON prompt (`Normal`, `Stealing`, `Fighting`, `Fallen_Person`, `Sleeping_On_Duty`, `Unauthorized_Access`, `Unknown`) that explicitly defines temporal cues:
    - `Unauthorized_Access`: climbing/jumping over a fence, gate, or barrier, or entering a restricted zone without authorization.
    - `Fallen_Person`: person collapsing, tripping, or lying motionless on the ground/floor after a fall.
    - `Sleeping_On_Duty`: guard/worker sitting or lying motionless with head down at a desk/chair/post for the clip duration.
  - Resumable JSONL output (`--out results/datastec_vlm_preds.jsonl`): `{"video_id", "event_type", "confidence", "caption"}`.
  - Optional `--export-review-csv results/datastec_unknown_triage.csv`: exports predictions for the 406 `"Unknown"` videos sorted by `confidence` descending so a human can spot-check and pass verified rows directly into `scripts/eval_datastec.py --external-labels`.
- In `scripts/eval_datastec.py`:
  - Add `--vlm-fallback-preds` (optional JSONL path) + `--vlm-fallback-conf` (float, default `0.70`): inside `cross_validate_datastec_head`, if the VLM predicts a low-shot class (`train_counts[c] < low_shot_threshold`) with `confidence >= vlm_fallback_conf`, emit that class instead of letting the MLP collapse it to a majority class.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_classify_datastec_vlm.py`**
  - Test strict JSON parsing of 7-class VLM output (valid JSON, fenced JSON, unknown label rejected, NaN confidence rejected).
  - Test resumable JSONL cache skips already-classified `video_id`s.
  - Test `--vlm-fallback-preds` rescues a 3-sample `Unauthorized_Access` class in `cross_validate_datastec_head` when VLM confidence >= 0.70 without altering high-support classes.
- [ ] **Step 2: Run test to verify RED**
  - `python -m pytest tests/vad_suite/test_classify_datastec_vlm.py -v`
- [ ] **Step 3: Implement `scripts/classify_datastec_vlm.py` and wire `--vlm-fallback-preds` in `scripts/eval_datastec.py`**
- [ ] **Step 4: Run tests to verify GREEN and commit**
  - `python -m pytest tests/vad_suite/test_classify_datastec_vlm.py tests/vad_suite/test_eval_datastec.py -v`
  - Commit: `feat(datastec): add Qwen3-VL 6-class clip classifier and low-shot fallback`

---

### Task 7: Phased Verification Runbook (CPU-First, Then GB10 GPU) & Exit Criteria

All GB10 commands run on `gx10@aitopatom-d4ac`. Run `python scripts/check_leakage.py --check-all` before Phase B/C.

#### Phase A — Zero-GPU / CPU-Only Verification (Run Immediately After Tasks 1 & 5)
- [ ] **Step A1: Test Adaptive Decay + Contrast-Gated Fusion on existing UCF cached verdicts (`cctv` + `cctv_subtle`)**
  Pre-registered, zero-sweep structural setting: `--adaptive-decay --contrast-gate-margin 0.25 --verdict-merge max`:
  ```bash
  CUDA_VISIBLE_DEVICES="" ~/vlm-lora-venv/bin/python scripts/eval_c3_soft_vlm.py \
    --checkpoint checkpoints/temporal_mil_so400m_v3b_replay.pt \
    --rag-dir index/rag_so400m \
    --test-manifest manifests/ucf_test.csv \
    --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
    --dataset ucf_crime --allowed-sources ucf_crime \
    --verdict-cache results/c3_joint_ucf_verdicts.jsonl \
    --verdict-cache-extra results/c3_soft_verdicts_v3b_subtle.jsonl \
    --verdict-merge max \
    --weights 0.85,0.0,0.15 --fusion-mode residual --vlm-temp 3.0 \
    --adaptive-decay --contrast-gate-margin 0.25 \
    --out results/eval_C3_v3b_ens_max_contrast_ucf.json --device cpu
  ```
- [ ] **Step A2: Test `Data_stec` temporal-motion features on CPU**
  ```bash
  CUDA_VISIBLE_DEVICES="" ~/vlm-lora-venv/bin/python scripts/eval_datastec.py \
    --manifest manifests/datastec_videos.csv \
    --checkpoint checkpoints/temporal_mil_so400m_v2.pt \
    --use-text-prototypes --use-motion-features --train-head --exclude-unknown \
    --cv-folds 5 --head-out checkpoints/datastec_multiclass_head_v3_motion.pt \
    --out results/eval_D1_v3_motion_datastec.json --device cpu
  ```

#### Phase B — GB10 GPU Tier-1 v4 Training & Eval (Requires GB10 Gate `go`)
- [ ] **Step B1: Train `v4` Stage-1 Joint (UCF + XD, `use_bg_delta` + burst `top_k=0.01`)**
  ```bash
  ~/vlm-lora-venv/bin/python scripts/train_temporal_mil.py \
    --manifest manifests/ucf_train.csv \
    --extra-manifest manifests/xd_train.csv \
    --val-manifest manifests/ucf_val_tune.csv \
    --extra-val-manifest manifests/xd_val_tune.csv \
    --balance-datasets --balance-classes --class-balance-power 0.75 \
    --use-motion-delta --use-bg-delta --domain-film \
    --multiscale --top-k-fracs 0.01,0.03,0.0625,0.125,0.25 \
    --debias-beta 0.5 --xd-debias-beta 0.0 \
    --epochs 30 --batch-size 32 --lr 1e-4 \
    --out checkpoints/temporal_mil_so400m_v4_joint.pt
  ```
- [ ] **Step B2: Stage-2 80/20 UCF Replay fine-tune (`checkpoints/temporal_mil_so400m_v4_replay.pt`)**
  ```bash
  ~/vlm-lora-venv/bin/python scripts/train_temporal_mil.py \
    --manifest manifests/ucf_train.csv \
    --extra-manifest manifests/xd_train.csv \
    --val-manifest manifests/ucf_val_tune.csv \
    --init-checkpoint checkpoints/temporal_mil_so400m_v4_joint.pt \
    --dataset-weights ucf_crime=0.8,xd_violence=0.2 \
    --balance-classes --class-balance-power 0.75 \
    --use-motion-delta --use-bg-delta --domain-film \
    --multiscale --top-k-fracs 0.01,0.03,0.0625,0.125,0.25 \
    --debias-beta 0.5 --xd-debias-beta 0.0 \
    --epochs 15 --batch-size 32 --lr 5e-5 \
    --out checkpoints/temporal_mil_so400m_v4_replay.pt
  ```
- [ ] **Step B3: Evaluate Tier-1 `C1_v4` on UCF (`v4_replay`) and XD (`v4_joint`)**
  - Emit `results/eval_C1_v4_replay_ucf.json` and `results/eval_C1_v4_joint_xd.json`.
  - Keep `v4` only if it improves `val_tune` AUC and lifts weak-class Tier-1 (`Shoplifting`, `Arson`, `RoadAccidents`) without regressing `FA/hr` or XD AP.

#### Phase C — GB10 GPU VLM Scoring (`cctv_subtle_v2` + Short-Window Zoom + Uncertainty Routing + `Data_stec` VLM)
- [ ] **Step C1: Score UCF test windows with `--prompt-domain cctv_subtle_v2 --adaptive-clip-zoom --boost-trigger-threshold 0.25`**
  - Cache verdicts in `results/c3_soft_verdicts_v4_subtle2.jsonl`.
  - Evaluate standalone (`results/eval_C3_v4_subtle2_ucf.json`) and 3-prompt `max` ensemble (`cctv` + `cctv_subtle` + `cctv_subtle_v2`, `results/eval_C3_v4_ens_max_ucf.json`).
- [ ] **Step C2: Score `Data_stec` 141 labelled clips (and optionally 406 `Unknown` clips) with `scripts/classify_datastec_vlm.py`**
  - Re-run `scripts/eval_datastec.py --use-text-prototypes --use-motion-features --vlm-fallback-preds results/datastec_vlm_preds.jsonl --train-head --exclude-unknown --cv-folds 5 --out results/eval_D1_v3_vlm_datastec.json`.

---

### Exit Criteria Scorecard

| Criterion | Baseline (`f738491`) | Target |
|---|---:|---:|
| UCF `C3` Micro AUC | `89.72%` | **`>= 90.0%`** (no regression `< 89.72%`) |
| UCF `C3` Mean-Class VidAUC | `77.59%` | **`>= 80.0%`** |
| UCF `Burglary` VidAUC (VLM delta vs C1) | `67.79%` (`-11.52%`) | **`>= 76.0%`** (`>= -3.5%`) |
| UCF `Arson` VidAUC | `63.86%` | **`>= 72.0%`** |
| UCF `Shoplifting` VidAUC / PoolAP | `65.34%` / `6.00%` | **`>= 70.0%`** / **`>= 12.0%`** |
| UCF `RoadAccidents` VidAUC / PoolAP | `73.81%` / `14.10%` | **`>= 78.0%`** / **`>= 22.0%`** |
| XD `RoadAccidents` VidAUC (overall AP) | `71.58%` (`75.68%` AP) | **`>= 75.0%`** (`>= 75.5%` AP) |
| `Data_stec` `Unauthorized_Access` (`n=3`) OOF F1 | `0.000` | **`>= 0.60`** |
| `Data_stec` `Fallen_Person` / `Sleeping_On_Duty` OOF F1 | `0.611` / `0.667` | **`>= 0.70`** / **`>= 0.75`** |
| `Data_stec` 6-Class OOF Macro F1 (`Stealing` F1) | `0.632` (`0.833`) | **`>= 0.76`** (`>= 0.82`) |
| Offline CPU test suite (`python -m pytest -q`) | Passing | **100% passing, 0 skipped new tests** |

- [ ] **Final Step:** Record full results (including any negative findings honestly) in `notes/2026-12-16-weak-labels-v4-results.md` and regenerate report figures via `python scripts/make_v3b_figures.py`.
