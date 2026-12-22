# Weak Per-Label Classes v4 — Code & Phase A CPU Results (2026-12-16)

**Branch:** `feat/improve-weak-labels-v4`  
**Plan:** `docs/superpowers/plans/2026-12-16-improve-weak-labels-v4.md`  
**Host:** NVIDIA GB10 (`gx10@aitopatom-d4ac`) — Phase A ran CPU-only (`CUDA_VISIBLE_DEVICES=""`).  
**GB10 GPU Gate (`notes/gb10-gate.md`):** `2026-12-16T07:42:49+07:00` returned **no-go** (`96%` util, `68 C`, resident PID `1610083` `VLLM::EngineCore` at `51571 MiB`). Phase B (`TemporalMILModel` v4 training) and Phase C (`cctv_subtle_v2` / `Data_stec` Qwen3-VL scoring) are ready to launch as soon as a same-day `go` reading lands.  
**Zero leakage verified:** `python3 scripts/check_leakage.py --check-all` → `OK: 0 leakage` (`UCF` 290/1363/247, `XD` 799/3337/613).  
**Offline CPU test suite:** `python3 -m pytest -q` → **941 passed** (up from 929 baseline; +12 new unit tests across Tasks 1–6).

---

## 1. Completed Code Tracks (Tasks 1–6)

| Task | Commit | Summary |
|---|---|---|
| Task 1 | `9215e6a` | Added `adaptive_decay` and `contrast_gate_margin` to `vad/verify/qwen3_soft.py::fuse_vlm_residual` and wired `--adaptive-decay` / `--contrast-gate-margin` in `scripts/eval_c3_soft_vlm.py`. |
| Task 2 | `edf7984` | Added `cctv_subtle_v2` prompt (explicit fire/smoke/arson + dark burglary cues), enriched `configs/graphrag_sop.yaml` (`Arson`, `Burglary`), and added `adaptive_zoom` (`--adaptive-clip-zoom`) to `plan_peak_centered_clips` for short `<= 6 s` bursts. |
| Task 3 | `6328685` | Added `--boost-trigger-threshold` dual-band boost-only VLM routing (`w_down = 0.0` in `[boost_thr, trigger_thr)`) to `scripts/eval_c3_soft_vlm.py`. |
| Task 4 | `011c00b` | Added masked video-background deviation branch (`--use-bg-delta`: `e_t - mean(e)` over valid `mask` tokens only) to `vad/models/temporal_mil.py`, `scripts/train_temporal_mil.py`, and `scripts/eval_temporal_mil.py` (100% backward-compatible with `v2`/`v3`/`v3b` checkpoints). |
| Task 5 | `7f14c88` | Added 6-D fold-standardized temporal motion & stillness summary features (`compute_temporal_motion_features`, `--use-motion-features`) to `scripts/eval_datastec.py`. |
| Task 6 | `5218ce4` | Added resumable 7-class Qwen3-VL clip classifier + `Unknown` triage CSV exporter (`scripts/classify_datastec_vlm.py`) and `--vlm-fallback-preds` / `--vlm-fallback-conf` low-shot override in `scripts/eval_datastec.py`. |

---

## 2. Phase A CPU-Only Verification Results (Zero GPU Inference)

### 2.1 UCF-Crime (`C3_v3b_ens_max`, 290 videos, cached `cctv` + `cctv_subtle` verdicts)

Pre-registered, zero-sweep structural runs on `results/c3_joint_ucf_verdicts.jsonl` + `results/c3_soft_verdicts_v3b_subtle.jsonl` (`max` merge, `w1=0.85, w3=0.15`):

| Run | Micro AUC `[95% CI]` | Micro AP | Mean Class VidAUC | Per-Video Macro AUC | `Burglary` VidAUC | `Abuse` VidAUC | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| `C3_v3b_ens_max` (baseline) | **89.72%** `[85.14, 93.07]` | **41.97%** | 77.59% | 74.74% | 67.79% | 88.66% | `results/eval_C3_v3b_ens_max_ucf.json` |
| `C3_v3b_ens_max_adaptdecay` (`--adaptive-decay`) | **89.72%** `[85.13, 93.07]` | 41.87% | 77.60% | 74.74% | 67.79% | 88.88% | `results/eval_C3_v3b_ens_max_adaptdecay_ucf.json` |
| `C3_v3b_ens_max_contrast` (`--adaptive-decay --contrast-gate-margin 0.25`) | 88.01% `[83.82, 91.69]` | 29.90% | **77.87%** | **74.78%** | 67.79% | **92.34%** | `results/eval_C3_v3b_ens_max_contrast_ucf.json` |

**Honest findings:**
1. **`--contrast-gate-margin 0.25` (negative for Micro AUC/AP):** Even on normal videos, Tier-1 false-positive spikes are localized (`s_base - median(s_base) >= 0.25`), so attenuating VLM suppression on high-contrast peaks shields normal-video FPs (`89.72% → 88.01%` Micro AUC, `41.97% → 29.90%` AP) while leaving `Burglary` unchanged at `67.79%`. This confirms post-hoc score gating is exhausted; recovering `Burglary`, `Arson`, `Shoplifting`, and `RoadAccidents` requires **Phase B** (`v4` Tier-1 with `--use-bg-delta` + burst `top_k=0.01`) and **Phase C** (`cctv_subtle_v2` + `--adaptive-clip-zoom` + `--boost-trigger-threshold 0.25`).
2. **`--adaptive-decay` alone:** Neutral on existing `10–12 s` cached clips (`89.72%` AUC, `77.60%` mean-class VidAUC) because `0.5 * 10 s = 5.0 s ≈ 6.0 s`. Its tightening effect activates in Phase C once `--adaptive-clip-zoom` generates `4–5 s` clips (`tau = 2.0–2.5 s`) for 1–2 s `RoadAccidents`.

### 2.2 `Data_stec` (`D1_v3_motion`, 6-Class Labelled 5-Fold OOF, CPU-only)

Artifact: `results/eval_D1_v3_motion_datastec.json` (`--use-text-prototypes --use-motion-features --train-head --exclude-unknown --cv-folds 5`, `zero_shot_video_auc = 0.9295`).

| Class | Support | Baseline `D1_v2_lowshot` OOF F1 | `D1_v3_motion` OOF F1 | Delta |
|---|---:|---:|---:|---:|
| `Normal` | 21 | 0.9767 | 0.9767 | 0.0000 |
| `Stealing` | 58 | 0.8333 | 0.8257 | -0.0076 |
| `Fighting` | 33 | 0.7042 | **0.7353** | **+0.0311** |
| `Sleeping_On_Duty` | 10 | 0.6667 | 0.6667 | 0.0000 |
| `Fallen_Person` | 16 | 0.6111 | 0.5714 | -0.0397 |
| `Unauthorized_Access` | 3 | 0.0000 | 0.0000 | 0.0000 |
| **6-Class OOF Macro F1** | **141** | **0.6320** | **0.6293** | -0.0027 |

**Honest finding:** Adding the 6 fold-standardized motion features lifted `Fighting` OOF F1 (`0.7042 → 0.7353`, precision `0.6579 → 0.7143`) and held-out val accuracy (`0.6897 → 0.7586`), while `Unauthorized_Access` (`n = 3`) and `Fallen_Person` vs `Sleeping_On_Duty` remain bounded by static embedding ambiguity until **Phase C** (`scripts/classify_datastec_vlm.py` + `--vlm-fallback-preds`) runs on GPU.

---

## 3. Phase B & Phase C GPU Results (2026-12-21, GB10 `override-go`)

Logged in `notes/gb10-gate.md` (`2026-12-21T09:45:53+07:00`, `0%` util, `37 C`, `93 GiB` free alongside idle LEAP process, user-approved `override-go`).

### 3.1 Phase B — Tier-1 `TemporalMILModel` v4 (`--use-bg-delta`, burst `top_k=0.01`, `class_power=0.75`)

| Run | Dataset | Micro AUC `[95% CI]` | Micro AP | Mean Class VidAUC | FA/hr | Inc. Recall | Win. Prec. | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `C1_v3b_replay` (prev best UCF) | UCF (290) | 87.34% `[81.98, 91.37]` | 31.27% | 70.56% | 7.49 | 93.59% | 68.21% | `results/eval_C1_v3b_replay_ucf.json` |
| **`C1_v4_joint` (Stage-1)** | **UCF (290)** | **87.62%** `[82.20, 91.59]` | 29.78% | **71.32%** | **3.50** | **94.23%** | **81.10%** | `results/eval_C1_v4_joint_ucf.json` |
| `C1_v4_replay` (Stage-2 80/20) | UCF (290) | 87.37% `[82.17, 91.26]` | 29.59% | 65.48% | 5.16 | 95.51% | 79.41% | `results/eval_C1_v4_replay_ucf.json` |
| `C1_v3b_joint` (prev best XD) | XD (799) | **93.62%** `[92.48, 94.65]` | **75.68%** | **81.36%** | 6.22 | 99.68% | 78.50% | `results/eval_C1_v3b_joint_xd.json` |
| `C1_v4_joint` (Stage-1) | XD (799) | 92.40% `[90.90, 93.78]` | 74.61% | 79.32% | **2.76** | **99.84%** | **92.58%** | `results/eval_C1_v4_joint_xd.json` |

**Key Tier-1 findings:**
- `C1_v4_joint` sets a **new all-time UCF-Crime Tier-1 record** (`87.62%` Micro AUC, `71.32%` mean-class VidAUC) while cutting false alarms by **`-53%`** (`7.49 → 3.50 FA/hr`) and lifting window precision by **`+12.89%`** (`68.21% → 81.10%`).
- Major UCF Tier-1 weak-class gains vs `C1_v3b_replay`: `Burglary` `79.31% → 81.38%` (`+2.07%`), `Stealing` `74.27% → 85.15%` (`+10.88%`), `Arrest` `71.02% → 80.59%` (`+9.57%`), `Abuse` `69.32% → 74.89%` (`+5.57%`), `Explosion` PoolAP `7.49% → 22.71%`, `Arson` PoolAP `19.49% → 29.09%`, `Shoplifting` PoolAP `7.59% → 9.47%`.
- On XD-Violence, `C1_v4_joint` slashes `FA/hr` by `-56%` (`6.22 → 2.76`), pushes window precision to `92.58%` (`+14.08%`), and lifts `Riot` (`78.26% → 83.22%`) and `Explosion` PoolAP (`50.43% → 67.82%`), while `C1_v3b_joint` retains higher XD Micro AUC (`93.62%` vs `92.40%`).

### 3.2 Phase C1 — UCF-Crime `cctv_subtle_v2` + `--adaptive-clip-zoom` + 3-Prompt `max` Ensemble

| Run | Micro AUC `[95% CI]` | Micro AP | Mean Class VidAUC | FA/hr | Win. Prec. | `Arson` | `Shoplifting` | `Burglary` | `Robbery` | `Shooting` | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `C3_v3b_ens_max` (`cctv`+`subtle`) | **89.72%** `[85.14, 93.07]` | **41.97%** | **77.59%** | 7.49 | 67.86% | 63.86% | 65.34% | **67.79%** | 86.66% | 79.96% | `results/eval_C3_v3b_ens_max_ucf.json` |
| `C3_v3b_ens3_max` (3-prompt `max`) | 89.55% `[85.02, 92.91]` | 41.41% | 76.64% | 7.49 | 67.86% | **65.18%** | **66.63%** | 66.15% | 87.70% | 81.18% | `results/eval_C3_v3b_ens3_max_ucf.json` |
| `C3_v4_subtle2` (`v4_joint` + zoom + boost025) | 88.55% `[83.95, 92.29]` | 40.36% | 70.72% | **3.50** | **80.61%** | 57.88% | 59.12% | 62.24% | **90.02%** | **83.07%** | `results/eval_C3_v4_subtle2_ucf.json` |
| `C3_v4_ens3_max` (`v4_joint` 3-prompt `max`) | 89.00% `[84.56, 92.55]` | 40.09% | 74.72% | **3.50** | **80.61%** | 60.78% | 61.55% | 66.88% | 88.53% | 80.53% | `results/eval_C3_v4_ens3_max_ucf.json` |

**Key Tier-2 findings:**
- Adding `cctv_subtle_v2` into the `v3b` 3-prompt `max` ensemble (`C3_v3b_ens3_max`) improved **7 of 13 classes** including both primary weak targets: `Arson` (`63.86% → 65.18%`, `+1.32%`) and `Shoplifting` (`65.34% → 66.63%`, `+1.29%`, PoolAP `6.00% → 6.42%`), plus `Shooting` (`+1.22%`), `Robbery` (`+1.04%`), `Explosion` (`+0.94%`), `Fighting` (`+0.51%`), and `Arrest` (`+0.24%`).
- `C3_v4_ens3_max` offers a **high-precision operating point** (`89.00%` Micro AUC, `40.09%` AP, **`3.50` FA/hr**, **`80.61%` window precision** — cutting false alarms in half compared to `v3b` `7.49` FA/hr).

### 3.3 Phase C2 — `Data_stec` Qwen3-VL-8B 141 Labelled Clips (`results/eval_D1_v3_vlm_datastec.json`)

- Patched `_default_frame_loader` in `scripts/classify_datastec_vlm.py` (`max_side=640`) after clip #108 (`3840×2160` 4K video `stec__n_tr_m__smartbench_0908_a16e8d39`) triggered an OOM kill (`SIGTERM 143`) at full resolution; all `141/141` labelled clips then completed with `0` errors (`results/datastec_vlm_preds_labelled.jsonl`).
- **Definitive diagnosis on `Unauthorized_Access` (`NHẢY`, `n = 3`):** Qwen3-VL-8B classified all `3/3` `NHẢY` clips as **`Normal`** (`conf = 0.97–0.98`, describing ordinary parking-lot walking/entering a Jeep), while all 8 clips it predicted as `Unauthorized_Access` were actually `Stealing` clips (reducing `Stealing` recall `0.7759 → 0.6379` and 6-class OOF Macro F1 `0.6293 → 0.6138`). Combined with the Dec 14 SigLIP 2 prototype diagnostic (`0/3`), this confirms `NHẢY` (`n = 3`) cannot be rescued without clean labelled examples via `--external-labels`. `D1_v3_motion` (`Fighting` `0.7353`, `Stealing` `0.8257`, `Normal` `0.9767`) remains the strongest `Data_stec` multiclass head.

### 3.4 Phase C3 — `Data_stec` 406 `"Unknown"` (`SmartHome Bench LLM`) Triage & Curated `--external-labels` (`2026-12-22`)

- Ran `scripts/classify_datastec_vlm.py --only-unknown --skip-unreadable` on GB10 GPU (`0%` util, `34 C`, `0` foreign PIDs): **406/407** clips classified (`1` corrupt MP4 `smartbench_0136.mp4` skipped, `0` errors; `results/datastec_unknown_triage.csv`).
- Raw breakdown: `296 Normal`, `76 Unknown` (mostly wildlife), `19 Unauthorized_Access`, `7 Fallen_Person`, `5 Stealing`, `3 Fighting`.
- Auditing the 34 anomalous captions removed 6 animal clips (dogs climbing pet gates, wild cats, bears, monkeys) and 2 ambiguous car-entry clips, yielding **26 curated human anomaly labels** (`results/datastec_external_labels_curated.csv`: `+12 Unauthorized_Access`, `+7 Fallen_Person`, `+5 Stealing`, `+2 Fighting`, expanding the labelled set from `141 → 167`).
- **5-fold OOF eval (`results/eval_D1_v4_curated_datastec.json`):** `Unauthorized_Access` moved off `0.000 → 0.125` (`n=15`) and `Fallen_Person` rose `0.571 → 0.600` (`n=23`), while `Stealing` dropped `0.826 → 0.621` (6-class OOF Macro F1 `0.583`). **Key insight:** previously, `SmartHome Bench LLM` residential night-camera clips appeared almost exclusively in `Stealing` (`Ăn trộm`), letting the MLP exploit camera-domain cues as a shortcut; adding 12 nighttime residential `Unauthorized_Access` clips exposed that shortcut and confirmed that distinguishing nighttime trespassing from nighttime theft requires temporal VLM reasoning rather than pooled static frame embeddings.
