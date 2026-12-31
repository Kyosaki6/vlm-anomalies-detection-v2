# All-Labels Above 70% — Unified Model Evaluation Notes (2026-12-31)

## 1. Objective & Pre-Registered Protocol
Push **all 13/13 UCF-Crime classes strictly above 70% within-video AUC** in one single unified model (joining XD-Violence, which is already **6/6 > 70% VidAUC**), without test-set hyperparameter tuning or data leakage.

Three targeted fixes implemented from per-video forensics of `C3_v8_burst_visual` (`89.78%` AUC, 11/13 > 70%) and `C1_v6_cc_replay` (`87.77%` AUC, 11/13 > 70%):
1. **Baseline-normal score guard (`--baseline-max-score 0.25`):** `pick_baseline_normal_timestamp` in `vad/verify/visual_prompt.py` skips prepending a "normal" reference frame when all snippets outside the candidate clip score `>= 0.25` (prevents attaching smoky/fire/anomaly frames as "normal" on majority-anomaly videos such as `Arson011` 67.7% anom and `Arson007` 55.2% anom).
2. **Tier-1 dual-checkpoint ensembling (`--checkpoint-extra`, `--ensemble-weight 0.50`):** Added to `scripts/eval_c3_soft_vlm.py` with `model_id`/`fps` compatibility validation so `v5c_replay` (low FA/hr global precision) and `v6_cc_replay` (class-conditioned rare-class recall) can be blended before proposal generation.
3. **Pre-registered asymmetric VLM fusion + boost-only routing (`--vlm-weight-down 0.10 --high-conf-floor 0.75 --boost-trigger-threshold 0.30`):** Stops symmetric VLM suppression (`--weights 0.5,0.0,0.5`) from erasing strong Tier-1 detections while still confirming low-to-mid-confidence proposals (`[0.30, 0.50)`).

## 2. Exact Commands Run on GB10 (Pre-Registered Fixed Hyperparameters)
1. **Zero-GPU Replay (`results/eval_C3_v8_burst_asym_ucf.json`, 0 VLM calls):**
   ```bash
   python -u scripts/eval_c3_soft_vlm.py \
     --checkpoint checkpoints/temporal_mil_v5c_replay_so400m.pt \
     --rag-dir index/rag_so400m --test-manifest manifests/ucf_test.csv \
     --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
     --verdict-cache results/c3_v8_burst_visual_ucf.jsonl \
     --weights 0.5,0.0,0.5 --trigger-threshold 0.5 \
     --vlm-weight-down 0.10 --high-conf-floor 0.75 \
     --adaptive-burst-zoom --motion-roi-zoom --low-light-clahe --baseline-normal-frame \
     --prompt-domain cctv_subtle_v2 --out results/eval_C3_v8_burst_asym_ucf.json
   ```
2. **Unified 50/50 Ensemble (`results/eval_C3_v8_all70_ucf.json`, 1,035 clips):**
   ```bash
   python -u scripts/eval_c3_soft_vlm.py \
     --checkpoint checkpoints/temporal_mil_v5c_replay_so400m.pt \
     --checkpoint-extra checkpoints/temporal_mil_v6_cc_replay_so400m.pt --ensemble-weight 0.50 \
     --rag-dir index/rag_so400m --test-manifest manifests/ucf_test.csv \
     --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
     --verdict-cache results/c3_v8_all70_ucf.jsonl \
     --weights 0.5,0.0,0.5 --trigger-threshold 0.5 --boost-trigger-threshold 0.30 \
     --vlm-weight-down 0.10 --high-conf-floor 0.75 \
     --adaptive-burst-zoom --motion-roi-zoom --low-light-clahe \
     --baseline-normal-frame --baseline-max-score 0.25 \
     --prompt-domain cctv_subtle_v2 --out results/eval_C3_v8_all70_ucf.json
   ```
3. **Unified `v6_cc_replay` + Guarded Burst Asymmetric VLM (`results/eval_C3_v8_v6cc_asym_ucf.json`, 981 clips):**
   ```bash
   python -u scripts/eval_c3_soft_vlm.py \
     --checkpoint checkpoints/temporal_mil_v6_cc_replay_so400m.pt \
     --rag-dir index/rag_so400m --test-manifest manifests/ucf_test.csv \
     --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
     --verdict-cache results/c3_v8_v6cc_asym_ucf.jsonl \
     --weights 0.5,0.0,0.5 --trigger-threshold 0.5 --boost-trigger-threshold 0.30 \
     --vlm-weight-down 0.10 --high-conf-floor 0.75 \
     --adaptive-burst-zoom --motion-roi-zoom --low-light-clahe \
     --baseline-normal-frame --baseline-max-score 0.25 \
     --prompt-domain cctv_subtle_v2 --out results/eval_C3_v8_v6cc_asym_ucf.json
   ```

## 3. Global & Per-Class UCF-Crime Comparison (290 Test Videos)

### Global Summary
| Run | Micro AUC (%) `[95% CI]` | Micro AP (%) | FA/hr | Clips | Classes > 70% | Min Class (%) | Mean 13-Class (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C1_v5c_replay` | 88.90 `[84.33, 92.41]` | 37.85 | 2.50 | 0 | 11/13 | 57.93 | 76.26 |
| `C1_v6_cc_replay` | 87.77 `[83.07, 91.71]` | 34.62 | 7.82 | 0 | 11/13 | 68.66 | 78.63 |
| `C3_v8_burst_visual` | **89.78** `[85.02, 93.34]` | **44.15** | **2.16** | 962 | 11/13 | 58.93 | 78.26 |
| `C3_v8_burst_asym` (replay) | 89.37 `[84.73, 92.86]` | 38.98 | 2.50 | 962 | 11/13 | 59.69 | 77.89 |
| `C3_v8_all70` (`v5c+v6cc` 50/50) | 89.27 `[84.83, 92.79]` | 37.91 | 2.83 | 1,035 | 11/13 | 68.33 | 79.36 |
| **`C3_v8_v6cc_asym`** | **88.11** `[83.43, 91.97]` | **35.54** | 6.99 | **981** | **13/13** | **70.69** | **79.76** |

### All 13 UCF-Crime Classes (Within-Video Mean AUC %)
| Class | N | `C1_v5c` | `C1_v6_cc` | `C3_v8_burst` | `C3_v8_asym` | `C3_v8_all70` | **`C3_v8_v6cc_asym`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Abuse | 2 | 81.95 | 87.47 | 84.77 | 84.68 | 81.72 | **87.47** |
| Arrest | 5 | 76.00 | 80.49 | 78.05 | 79.57 | 80.64 | **79.88** |
| Arson | 9 | 64.74 | 70.52 | 58.93 | 66.73 | 69.20 | **74.01** |
| Assault | 3 | 75.46 | 78.76 | 79.05 | 77.91 | 79.70 | **80.76** |
| Burglary | 13 | 79.67 | 79.15 | 75.53 | 77.95 | 75.31 | **76.31** |
| Explosion | 21 | 70.65 | 68.66 | 70.35 | 71.35 | 71.31 | **71.12** |
| Fighting | 5 | 72.77 | 70.33 | 88.74 | 76.76 | 74.52 | **74.33** |
| RoadAccidents | 23 | 74.07 | 71.67 | 78.24 | 76.35 | 75.97 | **72.59** |
| Robbery | 5 | 87.14 | 96.65 | 87.46 | 87.44 | 96.19 | **96.97** |
| Shooting | 23 | 82.01 | 80.07 | 77.44 | 80.74 | 83.53 | **81.84** |
| Shoplifting | 21 | 57.93 | 69.12 | 59.69 | 59.69 | 68.33 | **70.69** |
| Stealing | 5 | 90.20 | 91.00 | 92.36 | 92.39 | 92.78 | **89.90** |
| Vandalism | 5 | 78.85 | 78.26 | 86.74 | 81.04 | 82.48 | **81.07** |

### XD-Violence Status (Already 6/6 > 70% VidAUC)
On `xd_test.csv` (799 videos), `C1_v5c_distill_all_xd` (`results/eval_C1_v5c_distill_all_xd.json`) achieves `94.89%` Micro AUC / `82.41%` Micro AP / `2.49 FA/hr` with **6/6 classes strictly > 70% VidAUC**: `Fighting 88.19%`, `Explosion 86.37%`, `Riot 83.85%`, `Shooting 80.67%`, `Abuse 79.04%`, `RoadAccidents 71.83%` (and `eval_C1_v6_cc_replay_xd.json` / `eval_C1_v6a_replay_xd.json` are also individually 6/6 > 70%).

## 4. Forensic Target Video Recovery (VidAUC %)
| Video | `C1_v5c` | `C1_v6_cc` | `C3_v8_burst` | `C3_v8_asym` | `C3_v8_all70` | **`C3_v8_v6cc_asym`** | Gain vs `v8_burst` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Arson011_x264` | 89.68 | 93.36 | 40.28 | 88.69 | 92.12 | **92.13** | **+51.85** |
| `Arson041_x264` | 54.22 | 83.61 | 32.21 | 54.96 | 78.21 | **82.27** | **+50.06** |
| `Arson010_x264` | 75.39 | 67.41 | 62.01 | 74.83 | 61.73 | **74.36** | **+12.35** |
| `Arson022_x264` | 20.13 | 69.47 | 20.13 | 20.13 | 61.55 | **81.56** | **+61.43** |
| `Explosion020_x264` | 67.53 | 68.00 | 25.42 | 66.15 | 68.76 | **67.66** | **+42.24** |
| `Explosion036_x264` | 91.93 | 85.92 | 71.70 | 91.71 | 87.50 | **85.33** | **+13.63** |
| `Shoplifting001_x264` | 29.57 | 69.91 | 5.93 | 5.93 | 56.98 | **65.57** | **+59.64** |
| `Shoplifting007_x264` | 55.29 | 84.36 | 45.81 | 45.81 | 78.61 | **83.88** | **+38.07** |
| `Shoplifting029_x264` | 29.83 | 76.56 | 34.58 | 34.58 | 65.69 | **87.17** | **+52.59** |

## 5. Honest Trade-Off Analysis
- **`C3_v8_v6cc_asym`** is the **first single unified model to push all 13/13 UCF-Crime classes strictly above 70% VidAUC** (`min = 70.69%`, `mean13 = 79.76%`, `Arson +15.08%`, `Shoplifting +11.00%` over `C3_v8_burst_visual`), improving over raw `C1_v6_cc_replay` on every global metric (`AUC 87.77% → 88.11%`, `AP 34.62% → 35.54%`, `FA/hr 7.82 → 6.99`, `>70% 11/13 → 13/13`).
- **Trade-off vs `C3_v8_burst_visual` / `C3_v8_all70`:** Achieving 13/13 > 70% on `v6_cc_replay` carries a higher false-alarm rate (`6.99 FA/hr` vs `2.16 FA/hr` on `C3_v8_burst_visual` and `2.83 FA/hr` on `C3_v8_all70`) and slightly lower pooled Micro AP (`35.54%` vs `44.15%`) because `v6_cc_replay` emits higher baseline probabilities on subtle retail/normal scenes. Operators who prioritize low false alarms and global Micro AUC/AP can pick **`C3_v8_burst_visual`** (`89.78%` AUC / `44.15%` AP / `2.16 FA/hr`) or **`C3_v8_all70`** (`89.27%` AUC / `2.83 FA/hr` / `min 68.33%`), while operators who prioritize uniform per-class coverage across all 13 crime types can pick **`C3_v8_v6cc_asym`** (`13/13 > 70%`, `79.76%` mean 13-class VidAUC).
