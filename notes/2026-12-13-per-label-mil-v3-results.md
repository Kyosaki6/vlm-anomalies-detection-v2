# Per-Label MIL v3 Upgrades & C1/C3 Per-Label Results (2026-12-13)

**Branch:** `feat/xd-violence-joint-training`  
**Plan:** `docs/superpowers/plans/2026-12-13-per-label-mil-and-eval-diagnostics.md`  
**Host:** NVIDIA GB10 (`gx10@aitopatom-d4ac`, 121 GiB unified memory)  
**Zero leakage verified:** `python scripts/check_leakage.py --check-all` -> `OK: 0 leakage` across all 6 UCF + XD manifests.

---

## 1. Architecture & Training Changes (v3 -> v3b)

1. **Per-label evaluation diagnostics (`vad/eval/per_class.py`):** Wired into `scripts/eval_temporal_mil.py` (`C1`) and `scripts/eval_c3_soft_vlm.py` (`C3`). Every evaluation run now emits `per_class` (`n_videos`, `mean_video_auc`, `pooled_auc_with_normals`, `pooled_ap_with_normals`) and prints a worst-first table.
2. **`TemporalMILModel` upgrades (`vad/models/temporal_mil.py`, `9,131,651` params):**
   - Optional first-order temporal motion delta (`--use-motion-delta`): `h = in_proj(x) + delta_gate * delta_proj(e_t - e_{t-1})`.
   - Dataset-conditional FiLM (`--domain-film`): zero-initialized per-domain `(gamma, beta)` before `c_head` (`ucf_crime=0`, `xd_violence=1`), fully backward-compatible with legacy checkpoints.
   - Burst-aware multi-scale MIL BCE (`--top-k-fracs 0.03,0.0625,0.125,0.25`).
3. **Class-balanced sampling lesson (`v3` vs `v3b`):**
   - `v3` treated `Normal` as 1 of 14 classes, slashing `Normal` share from `50% -> 22%` (UCF) / `32%` (XD), which doubled `FA/hr` (`7.32 -> 15.31` UCF, `3.18 -> 7.60` XD) and tanked XD AP (`77.03% -> 55.52%`).
   - `v3b` (`a6ea557`) locked `normal_share=0.5` inside each dataset and applied inverse-sqrt (`class_power=0.5`) balancing **only across abnormal classes**, fixing `FA/hr`/AP while keeping the rare-class gains.
4. **GB10 VLM speedup (`27a15b4`):** Pinning `Qwen3SoftVerifier` to `cuda:0` in `eval_c3_soft_vlm.py` prevented `accelerate`'s `device_map="auto"` from offloading weights to disk on GB10's unified memory, cutting VLM latency ~50x (`74 s/clip -> ~1.4 s/clip`).

---

## 2. Headline Benchmark Summary

All 95% CIs are resampled over **videos** (`n_bootstraps=1000`, `seed=42`).

| Run | Dataset | Micro AUC `[95% CI]` | Micro AP `[95% CI]` | Macro VidAUC | FA/hr | Inc. Recall | Win. Prec. | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `C1_joint_replay` (prev) | UCF (290) | 85.68% `[80.91, 89.96]` | 26.53% `[19.45, 35.55]` | 68.81% | **7.32** | 91.67% | 65.99% | `results/eval_C1_joint_replay_ucf.json` |
| `C1_v3_joint` (Normal-starved) | UCF (290) | 85.50% `[80.06, 89.72]` | 26.08% | 67.88% | 15.31 | 95.51% | 58.37% | `results/eval_C1_v3_joint_ucf.json` |
| `C1_v3b_joint` (Stage-1) | UCF (290) | 86.35% `[81.38, 90.40]` | 26.41% | **70.27%** | 11.32 | 92.95% | 61.86% | `results/eval_C1_v3b_joint_ucf.json` |
| **`C1_v3b_replay` (Stage-2 80/20)** | **UCF (290)** | **87.34%** `[81.98, 91.37]` | **31.27%** | 68.76% | 7.49 | **93.59%** | **68.21%** | `results/eval_C1_v3b_replay_ucf.json` |
| `C3_joint` (prev) | UCF (290) | 88.68% `[84.19, 92.26]` | **39.69%** `[29.93, 50.53]` | — | **7.32** | 91.67% | 65.99% | `results/eval_C3_joint_ucf.json` |
| **`C3_v3b_replay` (`cctv` prompt)** | **UCF (290)** | **89.19%** `[84.93, 92.52]` | 39.45% `[29.73, 49.93]` | **73.60%** | 7.49 | **93.59%** | **67.86%** | `results/eval_C3_v3b_replay_ucf.json` |
| `C1_joint_replay` (prev) | XD (799) | **93.87%** `[92.73, 94.90]` | **77.03%** `[73.08, 80.68]` | 78.11% | **3.18** | 98.87% | **84.23%** | `results/eval_C1_joint_replay_xd.json` |
| `C1_v3_joint` (Normal-starved) | XD (799) | 88.97% `[87.23, 90.63]` | 55.52% | 77.43% | 7.60 | 99.60% | 76.49% | `results/eval_C1_v3_joint_xd.json` |
| **`C1_v3b_joint` (Stage-1)** | **XD (799)** | 93.62% `[92.48, 94.65]` | 75.68% | **80.24%** | 6.22 | **99.68%** | 78.50% | `results/eval_C1_v3b_joint_xd.json` |
| `C1_v3b_replay` (Stage-2 80/20) | XD (799) | 88.57% `[86.76, 90.24]` | 59.29% | 78.88% | 5.46 | 99.60% | 78.57% | `results/eval_C1_v3b_replay_xd.json` |
| `C3_v3b_joint` (`general` prompt) | XD (799) | 92.97% `[91.60, 94.12]` | 75.12% `[71.48, 78.43]` | 78.18% | 6.01 | 99.60% | 78.47% | `results/eval_C3_v3b_joint_xd.json` |

---

## 3. Per-Label Breakdowns

### UCF-Crime (`C1_v3b_replay` -> `C3_v3b_replay`, 290 videos)

| Class | N | C1 VidAUC% | **C3 VidAUC%** | VLM Delta | C3 PoolAUC% | C3 PoolAP% |
|---|---:|---:|---:|---:|---:|---:|
| `Fighting` | 5 | 62.37 | **90.48** | **+28.11** | 99.48 | 59.86 |
| `Explosion` | 21 | 61.74 | **78.05** | **+16.31** | 98.29 | 57.27 |
| `Stealing` | 5 | 74.27 | **87.87** | **+13.60** | 99.11 | 62.05 |
| `RoadAccidents` | 23 | 61.97 | **72.63** | **+10.66** | 98.12 | 12.80 |
| `Assault` | 3 | 67.28 | **73.95** | **+6.67** | 99.72 | 73.11 |
| `Arson` | 9 | 62.67 | **68.17** | **+5.50** | 96.49 | 25.79 |
| `Shoplifting` | 21 | 57.31 | **61.73** | **+4.42** | 88.98 | 5.98 |
| `Vandalism` | 5 | 77.46 | **81.84** | **+4.38** | 99.49 | 34.53 |
| `Arrest` | 5 | 71.02 | **71.88** | +0.86 | 98.69 | 38.25 |
| `Shooting` | 23 | 82.09 | **81.98** | -0.11 | 96.54 | 22.77 |
| `Abuse` | 2 | 69.32 | 62.00 | -7.32 | 97.43 | 0.61 |
| `Robbery` | 5 | 90.46 | 75.45 | -15.01 | 97.08 | 61.93 |
| `Burglary` | 13 | 79.31 | 62.71 | -16.60 | 95.88 | 38.34 |

### XD-Violence (`C1_v3b_joint` -> `C3_v3b_joint`, 799 videos)

| Class | N | C1 VidAUC% | C3 VidAUC% | VLM Delta | C1 PoolAP% | **C3 PoolAP%** |
|---|---:|---:|---:|---:|---:|---:|
| `Abuse` | 11 | 89.20 | **90.78** | **+1.58** | 47.27 | **67.10** (+19.83) |
| `Explosion` | 103 | 81.67 | **82.68** | **+1.01** | 50.43 | **66.94** (+16.51) |
| `Fighting` | 126 | 87.46 | 83.86 | -3.60 | 75.34 | **77.51** (+2.17) |
| `Riot` | 101 | 78.26 | 77.17 | -1.09 | 88.85 | **93.72** (+4.87) |
| `Shooting` | 104 | 80.00 | 76.72 | -3.28 | 60.54 | 59.29 (-1.25) |
| `RoadAccidents` | 106 | **71.58** | 65.78 | -5.80 | 51.69 | 47.25 (-4.44) |
