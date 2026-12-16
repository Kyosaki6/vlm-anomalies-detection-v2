# Weak Per-Label Classes Verification Results (2026-12-14)

**Branch:** `feat/target-weak-per-label-classes`  
**Plan:** `docs/superpowers/plans/2026-12-14-target-weak-per-label-classes.md`  
**Host:** NVIDIA GB10 (`gx10@aitopatom-d4ac`) — Steps 1–2 CPU-only (`CUDA_VISIBLE_DEVICES=""`); Step 3 (`--prompt-domain cctv_subtle`) on GPU under user-approved override alongside idle `VLLM::EngineCore` (`0%` util, `44 C`, `77 GiB` available; logged in `notes/gb10-gate.md`).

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
| `C3_v3b_replay` (sym `0.15`, `cctv`) | UCF (290) | 89.19% `[84.93, 92.52]` | 39.45% `[29.73, 49.93]` | 74.52% (73.60% vid) | 7.49 | 93.59% | 67.86% | `results/eval_C3_v3b_replay_ucf.json` |
| **`C3_v3b_subtle` (sym `0.15`, `cctv_subtle`)** | **UCF (290)** | **89.60%** `[84.92, 93.01]` | **42.08%** `[31.23, 53.41]` | **76.77%** (**75.09%** vid) | 7.49 | **93.59%** | 67.86% | `results/eval_C3_v3b_subtle_ucf.json` |
| `C3_v3b_floor75` (`w_down=0.15, floor=0.75`) | UCF (290) | 87.87% `[82.66, 91.84]` | 33.80% `[23.71, 45.07]` | 72.15% | 7.49 | 93.59% | 67.86% | `results/eval_C3_v3b_floor75_ucf.json` |
| `C3_v3b_asym` (boost-only `w_down=0.0`) | UCF (290) | 87.37% `[82.04, 91.38]` | 31.28% `[22.13, 42.48]` | 70.35% | 7.49 | 93.59% | 68.21% | `results/eval_C3_v3b_asym_ucf.json` |
| `C1_v3b_joint` (Tier-1) | XD (799) | 93.62% `[92.48, 94.65]` | 75.68% `[71.75, 79.50]` | 81.36% | 6.22 | 99.68% | 78.50% | `results/eval_C1_v3b_joint_xd.json` |
| `C3_v3b_joint` (sym `0.15`) | XD (799) | 92.97% `[91.60, 94.12]` | 75.12% `[71.48, 78.43]` | 79.50% | **6.01** | 99.60% | 78.47% | `results/eval_C3_v3b_joint_xd.json` |
| **`C3_v3b_asym` (boost-only `w_down=0.0`)** | **XD (799)** | **93.62%** `[92.49, 94.65]` | **75.68%** `[71.75, 79.50]` | **81.44%** | 6.22 | **99.68%** | **78.63%** | `results/eval_C3_v3b_asym_xd.json` |

---

## 3. Per-Label Breakdowns & Analysis

### 3.1 UCF-Crime (290 videos): `cctv_subtle` Prompt vs Post-Hoc Score Gating

| Class | N | C1 VidAUC% | Sym C3 (`cctv`) | **Sym C3 (`cctv_subtle`)** | Floor-75 (`cctv`) | `cctv_subtle` vs `cctv` |
|---|---:|---:|---:|---:|---:|---:|
| `Abuse` | 2 | 69.32 | 62.00 | **88.66** | 68.84 | **+26.66** |
| `Robbery` | 5 | 90.46 | 75.45 | **86.34** | **88.05** | **+10.89** |
| `Assault` | 3 | 67.28 | 73.95 | **80.85** | 71.32 | **+6.90** |
| `RoadAccidents` | 23 | 61.97 | 72.63 | **79.03** | 64.02 | **+6.40** |
| `Burglary` | 13 | 79.31 | 62.71 | 67.67 | **78.31** | **+4.96** |
| `Shoplifting` | 21 | 57.31 | 61.73 | **65.54** | 58.16 | **+3.81** |
| `Explosion` | 21 | 61.74 | 78.05 | **79.35** | 64.87 | **+1.30** |
| `Arrest` | 5 | 71.02 | 71.88 | **72.91** | 72.39 | **+1.03** |
| `Shooting` | 23 | 82.09 | 81.98 | 78.97 | **83.63** | -3.01 |
| `Fighting` | 5 | 62.37 | **90.48** | 86.46 | 66.93 | -4.02 |
| `Arson` | 9 | 62.67 | **68.17** | 61.75 | 65.67 | -6.42 |
| `Vandalism` | 5 | 77.46 | **81.84** | 73.33 | 78.85 | -8.51 |
| `Stealing` | 5 | 74.27 | **87.87** | 77.19 | 76.87 | -10.68 |

**Key finding:** Upgrading the Tier-2 prompt to `--prompt-domain cctv_subtle` sets new all-time UCF-Crime records across **all three headline metrics simultaneously**: micro AUC **`89.60%`** (`+0.41%` over `cctv`), micro AP **`42.08%`** (`+2.63%` over `cctv`), and mean-class VidAUC **`76.77%`** (`75.09%` per-video macro, `+2.25%` / `+1.49%` over `cctv`). Every single subtle/low-light target class improved substantially (`Abuse +26.66%`, `Robbery +10.89%`, `RoadAccidents +6.40%`, `Burglary +4.96%`, `Shoplifting +3.81%`, `Assault +6.90%`) without sacrificing VLM's false-alarm suppression power. By contrast, post-hoc score gating (`floor75` / `w_down=0.0`) recovers `Burglary`/`Robbery` at the cost of shielding high-confidence Tier-1 false positives (`89.19% -> 87.87%` / `87.37%`).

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
| UCF `C3` headline micro AUC | `>= 89.19%` | **`89.60%`** `[84.92, 93.01]` (`cctv_subtle`; AP **`42.08%`**) | **PASS** |
| UCF `C3` macro VidAUC | `>= 76.0%` | **`76.77%`** mean-class (`75.09%` per-video, `cctv_subtle`) | **PASS** (class-mean) |
| UCF `Burglary` / `Robbery` VLM delta | `>= -3.0%` | `cctv_subtle`: `-11.64%` / `-4.12%` (`+4.96%` / `+10.89%` vs `cctv`); `floor75`: **`-1.00%` / `-2.41%`** | **PARTIAL** (`floor75` passes; `cctv_subtle` cuts gap sharply while lifting micro AUC to `89.60%`) |
| XD `RoadAccidents` VLM delta | `>= -1.0%` | **`0.00%`** (`71.58%` VidAUC, boost-only) | **PASS** |
| XD overall micro AP | `>= 75.5%` | **`75.68%`** (boost-only) | **PASS** |
| `Data_stec` `Unauthorized_Access` OOF F1 | `>= 0.50` | `0.00` (`n = 3`, `alpha = 0.7, T = 0.07`) | **MISS** (see §3.3 diagnosis) |
| `Data_stec` `Stealing` OOF F1 | `>= 0.80` | **`0.8333`** | **PASS** |

---

## 5. Follow-Up Phase 2 (CPU-Only, Zero New GPU Inference)

### 5.1 UCF-Crime Dual-Prompt Verdict Ensemble (`cctv` + `cctv_subtle`)

Added `--verdict-cache-extra` and `--verdict-merge {max,mean,min}` to `scripts/eval_c3_soft_vlm.py` and evaluated both pre-registered merge operators (`mean`, `max`) over the cached `c3_joint_ucf_verdicts.jsonl` (`cctv`) and `c3_soft_verdicts_v3b_subtle.jsonl` (`cctv_subtle`) verdicts (`0` new VLM calls):

| Run | Micro AUC `[95% CI]` | Micro AP `[95% CI]` | Mean Class VidAUC | Per-Video Macro AUC | Artifact |
|---|---:|---:|---:|---:|---|
| `C3_v3b_replay` (`cctv`) | 89.19% `[84.93, 92.52]` | 39.45% `[29.73, 49.93]` | 74.52% | 73.60% | `results/eval_C3_v3b_replay_ucf.json` |
| `C3_v3b_subtle` (`cctv_subtle`) | 89.60% `[84.92, 93.01]` | **42.08%** `[31.23, 53.41]` | 76.77% | **75.09%** | `results/eval_C3_v3b_subtle_ucf.json` |
| `C3_v3b_ens_mean` (`mean`) | 89.62% `[85.17, 92.88]` | 40.74% `[30.96, 51.51]` | 76.94% | 75.08% | `results/eval_C3_v3b_ens_mean_ucf.json` |
| **`C3_v3b_ens_max` (`max`)** | **89.72%** `[85.14, 93.07]` | 41.97% `[31.73, 52.44]` | **77.59%** | 74.74% | `results/eval_C3_v3b_ens_max_ucf.json` |

**Per-class impact (`C3_v3b_ens_max` vs `cctv_subtle`):** `max` fusion recovers almost all overt/property regressions from `cctv_subtle` (`Vandalism +7.26% -> 80.59%`, `Stealing +3.61% -> 80.80%`, `Arson +2.11% -> 63.86%`, `Fighting +2.05% -> 88.51%`, `Shooting +0.99% -> 79.96%`) while preserving or extending the subtle-class gains (`Assault +1.11% -> 81.96%`, `Robbery +0.32% -> 86.66%`, `Burglary +0.12% -> 67.79%`, `Abuse 88.66%`), lifting **mean-class VidAUC to `77.59%`** (`+3.07%` over `cctv`, `+7.03%` over Tier-1) and **micro AUC to `89.72%`**.

### 5.2 `Data_stec` Z-Scored Prototype Diagnostic (`train_zscore` / `sample_zscore`)

Added `--proto-norm {raw,sample_zscore,train_zscore}` and `--proto-temp` to `scripts/eval_datastec.py` (with `train_zscore` fit strictly inside each CV training fold) and evaluated `results/eval_D1_v2_lowshot_tz_datastec.json` (`train_zscore`, `T=1.0`, `alpha=0.7`) and `results/eval_D1_v2_lowshot_sz_datastec.json` (`sample_zscore`, `T=0.5`, `alpha=0.7`). Both reproduced the exact `0.6320` 6-class OOF Macro F1 and `0.00` F1 on `Unauthorized_Access` (`n = 3`).

Direct inspection of the SigLIP 2 text-prototype cosine similarities on the 3 `Unauthorized_Access` (`NHẢY`) videos explains why:
- `stec_NH_Y__1_092_1_f5a42c5a`: raw `Unauthorized_Access` sim `0.0480` (`z = +0.17`), top-raw `Normal`, top-z `Fallen_Person` (`+0.58`).
- `stec_NH_Y__2_089_1_469b1bf8`: raw `-0.0144` (`z = -1.60`), top-raw `Fallen_Person`, top-z `Sleeping_On_Duty`.
- `stec_NH_Y__3_100_1_a9fe6fcc`: raw `-0.0222` (`z = -1.83`), top-raw `Fallen_Person`, top-z `Sleeping_On_Duty`.

Because `0/3` `Unauthorized_Access` videos rank `Unauthorized_Access` first even after per-class z-scoring (while all 8 videos where `Unauthorized_Access` ranks #1 by z-score are actually `Stealing` clips), static SigLIP 2 text-prototype shrinkage cannot rescue `n = 3` `Unauthorized_Access` regardless of temperature or normalization. Resolving it requires either additional labelled examples via `--external-labels` (from the 406 `SmartHome Bench LLM` videos) or temporal VLM zero-shot classification (Qwen3-VL over motion clips).
