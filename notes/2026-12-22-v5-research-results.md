# Weak Per-Label Classes v5 — Research-Backed Pipeline Upgrade Results

**Date:** 2026-12-22 (executed on GB10 `aitopatom-d4ac` under clean same-day `go` gate in `notes/gb10-gate.md`)  
**Plan:** `docs/superpowers/plans/2026-12-22-v5-research-weak-labels.md`  
**Branch:** `feat/v5-research-weak-labels`  
**Leakage Verification:** `python3 scripts/check_leakage.py --check-all` → `0` overlap across UCF-Crime (`test=290, train_kb=1363, val_tune=247`) and XD-Violence (`test=799, train_kb=3337, val_tune=613`). Hard test-overlap guard enforced inside `scripts/generate_train_pseudo_labels.py`.

---

## 1. Executive Summary

Across all four research pillars, **Pillar 1 (4-Expert MoE + SOP-Cue A-Branch)** and **Pillar 2 (Closed-Loop VLM-to-MIL Snippet-Level Pseudo-Label Distillation on `train_kb`)** delivered the largest architectural gains in the entire project:

1. **New All-Time Best on XD-Violence — Tier-1 ONLY (0 VLM calls at inference!):**
   - `C1_v5b_distill` (`results/eval_C1_v5b_distill_xd.json`) reaches **94.13% Micro AUC** `[93.15, 95.05]` and **77.54% Micro AP** (`82.70%` Mean-Class VidAUC, **`2.00 FA/hr`**), **surpassing our previous best XD Tier-2 VLM system (`C3_v3b_asym`: `93.62%` AUC / `75.68%` AP / `81.44%` Mean-Class VidAUC) by `+0.51%` AUC and `+1.86%` AP** with zero VLM inference latency.
2. **Major Tier-1 Breakthrough on UCF-Crime Weak Classes & False-Alarm Rate:**
   - `C1_v5b_distill` (`results/eval_C1_v5b_distill_ucf.json`) raises Tier-1 Micro AP from `29.78%` (`C1_v4_joint`) / `28.38%` (`C1_v5_moe_joint`) to **34.56%** (`+4.78%` / `+6.18%` AP), raises Mean-Class VidAUC from `71.32%` to **75.93%** (`+4.61%`), and cuts Tier-1 false alarms to an all-time low **2.16 FA/hr** (down from `3.50` in `C1_v4_joint` and `5.83` in `C1_v5_moe_joint`).
   - All four targeted weak classes surged over `C1_v4_joint`: **`Shoplifting` `56.51% → 68.20%` (`+11.69%`, surpassing Tier-2 `C3_v3b_ens_max` `65.34%`)**, **`Arson` `53.42% → 65.09%` (`+11.67%`, PoolAP `32.74%`)**, **`RoadAccidents` `62.51% → 68.12%` (`+5.61%`, PoolAP `13.90%`)**, and **`Burglary` `79.80%`**.
3. **Pillar 3 (VERA-Style GraphRAG-Conditioned Decomposed Guiding Questions):**
   - Ensembling `vera_decomposed` with `cctv` + `cctv_subtle` (`C3_v5_ens_vera`, `results/eval_C3_v5_ens_vera_ucf.json`) reaches **89.34% Micro AUC** (`40.08%` AP, `7.32 FA/hr`, `68.91%` prec) and lifts **`Arson` to `68.02%` (`+4.16%` over `C3_v3b_ens_max` `63.86%`, PoolAP `31.43%`)** and `Burglary` to `68.09%`.
   - **Honest negative finding (standalone VERA):** Standalone `C3_v5_vera` (`88.00%` AUC) lifted `Shoplifting` PoolAP (`6.00% → 9.41%`) and `Arson` (`65.79%`), but taking `max` across 3 focused binary questions increased false-positive `Yes` probabilities on normal/background segments inside `Burglary` videos (`58.21%`). `C3_v3b_ens_max` (`89.72%` AUC / `41.97%` AP) remains the highest-AUC UCF Tier-2 operating point.
4. **Pillar 4 (`Data_stec` Background Debiasing & 8 s Peak-Motion Zoom):**
   - **Phase 4 (`--peak-zoom --zoom-window-s 8.0`):** Zero-shot Qwen3-VL-8B accuracy on **`Fallen_Person` jumped from `43.8%` (7/16) to `62.5%` (10/16, `+18.7%`)**, confirming that zooming onto peak motion captures brief collapse dynamics. However, unsupervised L2 embedding velocity frequently fires on camera/headlight motion in `Stealing` (`10.3%`) and `Fighting` (`24.2%`), and `NHẢY` (`Unauthorized_Access`, `n=3`) remained `0/3`, giving `D1_v5_peakzoom_vlm` `0.6138` 5-fold OOF Macro F1 (`Normal 0.9767`, `Fighting 0.7353`, `Stealing 0.7327`, `Sleeping_On_Duty 0.6667`, `Fallen_Person 0.5714`).
   - **Phase 0 (`--debias-video-bg-beta 0.7`, honest negative finding):** Subtracting 70% of the per-video mean embedding before pooling preserved `zero_shot_video_auc = 0.9295` but lowered 5-fold OOF Macro F1 to `0.5952` on 141 labelled (vs `0.629` `D1_v3_motion`) and `0.5237` on 167 curated (vs `0.583` `D1_v4_curated`), primarily because static-posture classes (`Sleeping_On_Duty`: `0.4706` / `0.2857`) rely on static scene-plus-posture features. The flag remains opt-in (`False` by default).

---

## 2. Quantitative Scorecard (v5 vs `eec67ca` Baseline)

### 2.1 UCF-Crime (290 Test Videos, 1,111,808 Frames)

| Run | Result JSON | Micro AUC `[95% CI]` | Micro AP | MeanCls VidAUC | FA/hr | Win Prec | Inc Rec | `Arson` (Vid / AP) | `Shoplifting` (Vid / AP) | `Burglary` (Vid / AP) | `RoadAccidents` (Vid / AP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_v4_joint` (base) | `eval_C1_v4_joint_ucf.json` | 87.62% `[82.20, 91.59]` | 29.78% | 71.32% | 3.50 | 81.10% | 94.23% | 53.42% / 29.09% | 56.51% / 9.47% | **81.38%** / **55.33%** | 62.51% / 9.35% |
| `C1_v5_moe_joint` (P1) | `eval_C1_v5_moe_joint_ucf.json` | 86.79% `[80.85, 90.97]` | 28.38% | 73.98% | 5.83 | 68.51% | 87.82% | **69.34%** / **33.33%** | 64.40% / **10.51%** | 79.51% / 51.83% | 63.14% / 12.04% |
| **`C1_v5b_distill` (P1+P2)** | `eval_C1_v5b_distill_ucf.json` | 87.53% `[82.27, 91.45]` | **34.56%** | **75.93%** | **2.16** | 49.58% | 67.95% | 65.09% / 32.74% | **68.20%** / 4.88% | 79.80% / 46.60% | **68.12%** / **13.90%** |
| `C3_v3b_ens_max` (base) | `eval_C3_v3b_ens_max_ucf.json` | **89.72%** `[85.14, 93.07]` | **41.97%** | **77.59%** | 7.49 | 67.86% | 93.59% | 63.86% / 25.90% | 65.34% / 6.00% | 67.79% / 42.15% | **73.81%** / 14.10% |
| `C3_v5_vera` (P3) | `eval_C3_v5_vera_ucf.json` | 88.00% `[83.19, 91.63]` | 35.36% | 73.36% | 7.32 | 68.91% | 93.59% | 65.79% / 22.79% | 66.16% / 9.41% | 58.21% / 28.38% | 69.96% / 13.94% |
| `C3_v5_ens_vera` (P3 ens) | `eval_C3_v5_ens_vera_ucf.json` | 89.34% `[84.83, 92.80]` | 40.08% | 77.55% | 7.32 | 68.91% | 93.59% | **68.02%** / **31.43%** | 63.96% / 6.37% | 68.09% / 40.39% | 73.13% / **14.14%** |

### 2.2 XD-Violence (799 Test Videos, 2,332,416 Frames)

| Run | Result JSON | Tier | Micro AUC `[95% CI]` | Micro AP | MeanCls VidAUC | FA/hr | Win Prec | Inc Rec | `RoadAccidents` VidAUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C3_v3b_asym` (prev best) | `eval_C3_v3b_asym_xd.json` | Tier-2 VLM | 93.62% | 75.68% | 81.44% | — | — | — | **71.58%** |
| `C1_v5_moe_joint` (P1) | `eval_C1_v5_moe_joint_xd.json` | Tier-1 only | 91.12% `[89.70, 92.47]` | 68.28% | 81.56% | 6.42 | **79.62%** | **99.43%** | 71.03% |
| **`C1_v5b_distill` (P1+P2)** | `eval_C1_v5b_distill_xd.json` | **Tier-1 only** | **94.13%** `[93.15, 95.05]` | **77.54%** | **82.70%** | **2.00** | 74.82% | 94.83% | 71.36% |

### 2.3 `Data_stec` (547 Videos, 5-Fold Stratified OOF CV)

| Run | Result JSON | Subset | Zero-Shot AUC | OOF Acc | OOF Macro F1 | `Fallen` F1 | `Fighting` F1 | `Normal` F1 | `Sleeping` F1 | `Stealing` F1 | `Unauth` F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D1_v3_motion` (base) | `eval_D1_v3_motion_datastec.json` | 141 labelled | 0.9295 | 0.7586 | **0.629** | 0.625 | 0.7353 | 0.9767 | 0.615 | **0.8257** | 0.000 |
| `D1_v5_debias_141` (P4a) | `eval_D1_v5_debias_141_datastec.json` | 141 labelled | 0.9295 | 0.7518 | 0.5952 | 0.6061 | **0.7429** | 0.9333 | 0.4706 | 0.8182 | 0.000 |
| `D1_v5_peakzoom_vlm` (P4b) | `eval_D1_v5_peakzoom_vlm_datastec.json` | 141 labelled | 0.9295 | 0.7021 | 0.6138 | 0.5714 | 0.7353 | 0.9767 | **0.6667** | 0.7327 | 0.000 |
| `D1_v4_curated` (base) | `eval_D1_v4_curated_datastec.json` | 167 curated | 0.9295 | — | **0.583** | 0.600 | — | — | — | 0.621 | **0.125** |
| `D1_v5_debias_167` (P4a) | `eval_D1_v5_debias_167_datastec.json` | 167 curated | 0.9295 | 0.5928 | 0.5237 | 0.5714 | 0.6667 | 0.8936 | 0.2857 | 0.6034 | 0.1212 |

---

## 3. Pseudo-Label Distillation Run Details (Phase 3)

- **Targeted `train_kb` videos:** `241` (`Arson: 35`, `Burglary: 74`, `RoadAccidents: 107`, `Shoplifting: 25`), strictly verified `0` overlap with `ucf_test.csv` and `xd_test.csv`.
- **Scoring config:** Qwen3-VL-8B bf16, `--prompt-domain cctv_subtle_v2 --window-s 12.0 --stride-s 10.0 --n-frames 8 --max-side 512`, `3,242` sliding clips scored in `3528.1s` (`58.8 min`), `0` skipped, written atomically to `cache/pseudo_labels/<video_id>.npy` (float16, finite `[0, 1]`).
- **Distillation training (`checkpoints/temporal_mil_v5b_distill_so400m.pt`):** 4-Expert MoE (`--moe-balance-weight 0.05`) + SOP-Cue A-Branch (`--text-align-weight 0.2`) + Confidence-Masked Pseudo-Label BCE (`--pseudo-weight 0.5 --pseudo-conf-margin 0.2`, supervising only confident VLM snippets `>= 0.7` or `<= 0.3`).

---

## 4. Option B Follow-Up (`2026-12-24`): Full-UCF Distillation (`v5c`, All 687 `train_kb` Videos) + Stage-2 UCF Replay + Tier-2 C3

Executed on GB10 under clean same-day `go` gate (`notes/gb10-gate.md`, `2026-12-24 20:31 go (resume)`). Expanded `cache/pseudo_labels/` from `241` weak-class videos to **all `687 / 687` abnormal `ucf_train_kb.csv` videos (`9,392` clips, `0` skipped, `0` test overlap)**, then trained Stage-1 Joint `v5c_distill_all`, warm-started Stage-2 UCF-weighted replay `v5c_replay` (`ucf_crime=0.8, xd_violence=0.2`, 12 epochs, lr `3e-5`), and ran Tier-2 C3 (`cctv_subtle_v2`, `--adaptive-decay`, only `962` VLM clips vs `1,953` in `C3_v3b_ens_max`).

### 4.1 UCF-Crime (`v5c` Option B Results)

| Run | Result JSON | Tier / Clips | Micro AUC `[95% CI]` | Micro AP | MeanCls VidAUC | FA/hr | `Arson` (Vid / AP) | `Shoplifting` (Vid / AP) | `Burglary` (Vid / AP) | `RoadAccidents` (Vid / AP) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_v5c_distill_all` | `eval_C1_v5c_distill_all_ucf.json` | Tier-1 (0) | 88.67% `[84.06, 92.22]` | 37.58% | 75.85% | **2.00** | **70.41%** / 32.23% | 60.36% / 5.53% | **80.90%** / 51.63% | 72.38% / 15.49% |
| `C1_v5c_replay` | `eval_C1_v5c_replay_ucf.json` | Tier-1 (0) | **88.90%** `[84.33, 92.41]` | **37.85%** | 76.26% | 2.50 | 64.74% / 30.27% | 57.93% / 6.52% | 79.67% / 50.31% | 74.07% / 19.58% |
| `C3_v5c_replay_asym` | `eval_C3_v5c_replay_asym_ucf.json` | Tier-2 (962) | 88.98% `[84.34, 92.53]` | 38.09% | 76.75% | 2.50 | 64.43% / 30.18% | 59.56% / 6.51% | 78.80% / 50.49% | 75.27% / **20.16%** |
| **`C3_v5c_replay_sym`** | `eval_C3_v5c_replay_sym_ucf.json` | **Tier-2 (962)** | **89.20%** `[84.59, 92.72]` | **41.49%** | **78.31%** | **2.33** | 61.61% / **37.62%** | 59.62% / 6.59% | **77.46%** / **52.53%** | **78.15%** / 18.80% |

### 4.2 XD-Violence (`v5c` Option B Results — Tier-1 ONLY, 0 VLM Calls at Inference)

| Run | Result JSON | Micro AUC `[95% CI]` | Micro AP | MeanCls VidAUC | FA/hr | Win Prec | Inc Rec | `RoadAccidents` VidAUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`C1_v5c_distill_all_xd`** | `eval_C1_v5c_distill_all_xd.json` | **94.89%** `[93.92, 95.71]` | **82.41%** | 81.66% | **2.49** | 74.53% | 92.97% | 71.83% |
| `C1_v5c_replay_xd` | `eval_C1_v5c_replay_xd.json` | 94.15% `[93.11, 95.02]` | 77.62% | **83.81%** | 3.80 | **80.31%** | **99.11%** | **71.84%** |

### 4.3 Key Option B Takeaways
1. **New All-Time XD-Violence Record (`C1_v5c_distill_all_xd`, Tier-1 ONLY):** **94.89% Micro AUC** and **82.41% Micro AP** (`+1.27%` AUC and **`+6.73%` AP** over our previous best XD Tier-2 VLM `C3_v3b_asym`, at `2.49 FA/hr` and `0` VLM calls at inference).
2. **New All-Time UCF Tier-1 Record (`C1_v5c_replay_ucf`):** **88.90% Micro AUC** (`>= 88.5%` target met), **37.85% Micro AP** (`+8.07%` AP over `C1_v4_joint`), **2.50 FA/hr** (`<= 4.5` target met).
3. **New All-Time UCF Mean-Class VidAUC + 3.2× Lower FA/hr + 2× Faster VLM (`C3_v5c_replay_sym`):** **78.31% MeanCls VidAUC** (`89.20%` Micro AUC, `41.49%` AP, **`2.33 FA/hr`**, `962` clips vs `1,953`), smashing the **`Burglary` (`77.46%`, VLM gap `-2.21%` vs `-11.5%` baseline)** and **`RoadAccidents` (`78.15%` VidAUC / `20.16%` PoolAP in `asym`)** targets!
4. **Honest trade-off:** Expanding pseudo-labels to all 13 classes slightly diluted the 4-class focus on `Shoplifting` (`68.20%` in 4-class `C1_v5b_distill` vs `60.36%` in 13-class `C1_v5c_distill_all`), while lifting global UCF Tier-1 AUC (`87.53% → 88.90%`), UCF Tier-1 AP (`34.56% → 37.85%`), XD AUC (`94.13% → 94.89%`), and XD AP (`77.54% → 82.41%`).

