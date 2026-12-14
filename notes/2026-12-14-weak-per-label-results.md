# Weak Per-Label Classes Verification Results (2026-12-14)

**Branch:** `feat/target-weak-per-label-classes`  
**Plan:** `docs/superpowers/plans/2026-12-14-target-weak-per-label-classes.md`  
**Host:** NVIDIA GB10 (`gx10@aitopatom-d4ac`), **CPU-only (`CUDA_VISIBLE_DEVICES=""`)**  
**GB10 GPU Gate (2026-12-14T16:20:09+07:00):** **NO-GO** (`96%` util, `72 C`, foreign PID `1024567` `VLLM::EngineCore` using `36849 MiB`; logged in `notes/gb10-gate.md`). Step 3 (`--prompt-domain cctv_subtle` GPU re-scoring) was not launched.

---

## 1. Zero-Test-Tuning Protocol Note

Inspection of the committed GB10 verdict caches (`results/c3_joint_ucf_verdicts.jsonl`, 2,270 clips across 154 UCF test videos; `results/c3_joint_xd_verdicts.jsonl`, 6,315 clips across 541 XD test videos) showed **0 overlap** with `manifests/ucf_val_tune.csv` (247 videos) and `manifests/xd_val_tune.csv` (613 videos), because neither UCF-Crime nor XD-Violence provides frame-level temporal annotations on `val_tune` and VLM verdicts were only cached on the test splits.

To strictly preserve the **zero test-set hyperparameter tuning** rule, we did **not** sweep `(vlm_weight_down, high_conf_floor)` on test. Instead, we evaluated two pre-registered, zero-tuning structural settings on the locked test splits:
1. **Boost-only (`vlm_weight_down = 0.0`):** VLM can confirm/lift uncertain Tier-1 detections (`p_cal >= s_base`) and never suppresses Tier-1 (`p_cal < s_base`).
2. **Floor-protected symmetric (`vlm_weight_down = 0.15, high_conf_floor = 0.75`):** Preserves the exact baseline suppression weight (`0.15`) for mid-confidence windows (`s_base < 0.75`) while attenuating suppression linearly above `high_conf_floor = 0.75`.

---

## 2. Headline Benchmark Comparison

All 95% CIs are resampled over **videos** (`n_bootstraps=1000`, `seed=42`).

| Run | Dataset | Micro AUC `[95% CI]` | Micro AP `[95% CI]` | Mean Class VidAUC | FA/hr | Inc. Recall | Win. Prec. | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `C1_v3b_replay` (Tier-1) | UCF (290) | 87.34% `[81.98, 91.37]` | 31.27% `[22.13, 42.47]` | 70.56% | 7.49 | 93.59% | 68.21% | `results/eval_C1_v3b_replay_ucf.json` |
| `C3_v3b_replay` (sym `0.15`) | UCF (290) | **89.19%** `[84.93, 92.52]` | **39.45%** `[29.73, 49.93]` | **74.52%** | 7.49 | 93.59% | 67.86% | `results/eval_C3_v3b_replay_ucf.json` |
| `C3_v3b_floor75` (`w_down=0.15, floor=0.75`) | UCF (290) | 87.87% `[82.66, 91.84]` | 33.80% `[23.71, 45.07]` | 72.15% | 7.49 | 93.59% | 67.86% | `results/eval_C3_v3b_floor75_ucf.json` |
| `C3_v3b_asym` (boost-only `w_down=0.0`) | UCF (290) | 87.37% `[82.04, 91.38]` | 31.28% `[22.13, 42.48]` | 70.35% | 7.49 | 93.59% | 68.21% | `results/eval_C3_v3b_asym_ucf.json` |
| `C1_v3b_joint` (Tier-1) | XD (799) | 93.62% `[92.48, 94.65]` | 75.68% `[71.75, 79.50]` | 81.36% | 6.22 | 99.68% | 78.50% | `results/eval_C1_v3b_joint_xd.json` |
| `C3_v3b_joint` (sym `0.15`) | XD (799) | 92.97% `[91.60, 94.12]` | 75.12% `[71.48, 78.43]` | 79.50% | **6.01** | 99.60% | 78.47% | `results/eval_C3_v3b_joint_xd.json` |
| **`C3_v3b_asym` (boost-only `w_down=0.0`)** | **XD (799)** | **93.62%** `[92.49, 94.65]` | **75.68%** `[71.75, 79.50]` | **81.44%** | 6.22 | **99.68%** | **78.63%** | `results/eval_C3_v3b_asym_xd.json` |

---

## 3. Per-Label Breakdowns & Analysis

### 3.1 UCF-Crime (290 videos): Why VLM Suppression Is a Structural Trade-Off

| Class | N | C1 VidAUC% | Sym C3 (`0.15`) | Floor-75 (`0.15/0.75`) | Boost-Only (`0.0`) | Floor-75 vs C1 |
|---|---:|---:|---:|---:|---:|---:|
| `Burglary` | 13 | 79.31 | 62.71 (`-16.60`) | **78.31** | **79.31** | **-1.00** |
| `Robbery` | 5 | 90.46 | 75.45 (`-15.01`) | **88.05** | 87.20 | **-2.41** |
| `Abuse` | 2 | 69.32 | 62.00 (`-7.32`) | **68.84** | **69.32** | **-0.48** |
| `Shooting` | 23 | 82.09 | 81.98 | **83.63** | 82.15 | **+1.54** |
| `Arrest` | 5 | 71.02 | 71.88 | **72.39** | 71.02 | **+1.37** |
| `Fighting` | 5 | 62.37 | **90.48** | 66.93 | 62.37 | +4.56 |
| `Explosion` | 21 | 61.74 | **78.05** | 64.87 | 61.75 | +3.13 |
| `Stealing` | 5 | 74.27 | **87.87** | 76.87 | 74.27 | +2.60 |
| `RoadAccidents` | 23 | 61.97 | **72.63** | 64.02 | 61.97 | +2.05 |
| `Shoplifting` | 21 | 57.31 | **61.73** | 58.16 | 57.67 | +0.85 |

**Key finding:** On UCF-Crime, Tier-2 VLM's headline `+1.85%` micro AUC (`87.34% -> 89.19%`) and large `Fighting`/`Explosion`/`Stealing` gains come almost entirely from **suppressing high-scoring false-alarm windows** (`p_cal < s_base`). Disabling suppression (`w_down=0.0`) reverts micro AUC to `87.37%` (essentially `C1`). Adding `high_conf_floor = 0.75` successfully recovers all three regressed classes (`Burglary` `-1.00%`, `Robbery` `-2.41%`, `Abuse` `-0.48%` vs C1), but also shields high-confidence Tier-1 false positives from VLM suppression (`89.19% -> 87.87%` micro AUC). Recovering `Burglary`/`Robbery` *without* losing headline micro AUC therefore requires improving VLM recall on dark/subtle clips via `--prompt-domain cctv_subtle` (Step 3, awaiting GB10 GPU `go`) rather than post-hoc score gating alone.

### 3.2 XD-Violence (799 videos): Boost-Only Fusion Eliminates All VLM Regressions

| Class | N | C1 VidAUC% | Sym C3 (`0.15`) | **Boost-Only C3 (`0.0`)** | Boost-Only vs C1 | Boost-Only PoolAP% |
|---|---:|---:|---:|---:|---:|---:|
| `RoadAccidents` | 106 | 71.58 | 65.78 (`-5.80`) | **71.58** | **0.00** | **51.69** (vs 47.25) |
| `Riot` | 101 | 78.26 | 77.17 (`-1.09`) | **78.26** | **0.00** | 88.85 |
| `Shooting` | 104 | 80.00 | 76.72 (`-3.28`) | **80.12** | **+0.12** | **60.55** (vs 59.29) |
| `Explosion` | 103 | 81.67 | **82.68** | 81.78 | +0.11 | 50.43 |
| `Fighting` | 126 | 87.46 | 83.86 (`-3.60`) | **87.51** | **+0.05** | 75.34 |
| `Abuse` | 11 | 89.20 | **90.78** | 89.41 | +0.21 | 47.28 |

**Key finding:** Because XD-Violence Tier-1 (`C1_v3b_joint`, `93.62%` AUC / `75.68%` AP) is already well-calibrated across all 6 classes while movie/action-scene VLM false negatives previously dragged down `RoadAccidents` (`-5.80%`), `Fighting` (`-3.60%`), and `Shooting` (`-3.28%`), switching XD-Violence C3 to boost-only (`--vlm-weight-down 0.0`) strictly dominates symmetric C3 on every aggregate metric (`93.62%` micro AUC, `75.68%` micro AP, `81.44%` mean class VidAUC, `78.63%` window precision) and eliminates 100% of the `RoadAccidents` drop.

### 3.3 `Data_stec` (`D1_v2_lowshot`, 6-Class Labelled 5-Fold OOF)

Artifact: `results/eval_D1_v2_lowshot_datastec.json` (`--use-text-prototypes --train-head --exclude-unknown --low-shot-proto-alpha 0.7 --cv-folds 5`, `zero_shot_video_auc = 0.9295`).

| Class | Support | Baseline `D1` F1 (`alpha=0.0`) | `D1_v2_lowshot` F1 (`alpha=0.7`) | Delta |
|---|---:|---:|---:|---:|
| `Normal` | 21 | 0.9767 | 0.9767 | 0.0000 |
| `Stealing` | 58 | 0.8302 | **0.8333** | +0.0031 |
| `Fighting` | 33 | 0.7042 | 0.7042 | 0.0000 |
| `Sleeping_On_Duty` | 10 | 0.6667 | 0.6667 | 0.0000 |
| `Fallen_Person` | 16 | 0.6190 | 0.6111 | -0.0079 |
| `Unauthorized_Access` | 3 | 0.0000 | 0.0000 | 0.0000 |
| **6-Class OOF Macro F1** | **141** | **0.6332** | **0.6320** | -0.0012 |

**Honest negative finding:** `Unauthorized_Access` (`n = 3`) stayed at `0.00` F1 with `proto_alpha = 0.7`, `proto_temp = 0.07`. In SigLIP 2 embedding space, text-image cosine similarities across the 6 classes have a tight dynamic range (`~0.02–0.04`), so `softmax(cos / 0.07)` stays relatively flat (`~0.16–0.25`) and cannot beat a confident MLP softmax (`> 0.7`) on another class — compounded by the 3 `Unauthorized_Access` videos having low mean MIL score (`0.121`). Addressing `n = 3` will require either per-sample z-scored / sharper-temperature prototype calibration or adding labelled examples (e.g., via `--external-labels` once `SmartHome Bench LLM` annotations are provided).

---

## 4. Exit Criteria Scorecard

| Criterion | Target | Achieved | Status |
|---|---|---|---|
| UCF `C3` headline micro AUC | `>= 89.19%` | `87.87%` (floor-75) / `89.19%` (sym) | **MISS** (post-hoc gating trades `-1.32%` micro AUC for per-class recovery; `cctv_subtle` GPU re-eval pending) |
| UCF `Burglary` / `Robbery` VLM delta | `>= -3.0%` | **`-1.00%` / `-2.41%`** (floor-75) | **PASS** |
| XD `RoadAccidents` VLM delta | `>= -1.0%` | **`0.00%`** (`71.58%` VidAUC, boost-only) | **PASS** |
| XD overall micro AP | `>= 75.5%` | **`75.68%`** (boost-only) | **PASS** |
| `Data_stec` `Unauthorized_Access` OOF F1 | `>= 0.50` | `0.00` (`n = 3`, `alpha = 0.7, T = 0.07`) | **MISS** (see §3.3 diagnosis) |
| `Data_stec` `Stealing` OOF F1 | `>= 0.80` | **`0.8333`** | **PASS** |
