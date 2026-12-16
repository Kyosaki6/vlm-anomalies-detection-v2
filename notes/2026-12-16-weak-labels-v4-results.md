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

## 3. Blocked GPU Steps (Pending Next GB10 `go` Gate)

All scripts are already synced to `gx10@100.104.163.47:~/vlm-anomalies-detection-v2/`. Once `nvidia-smi` shows `< 10%` util and zero foreign compute PIDs (logged in `notes/gb10-gate.md`):
1. **Phase B (`B1`–`B3`):** Train `TemporalMILModel` v4 (`--use-bg-delta --use-motion-delta --domain-film --multiscale --top-k-fracs 0.01,0.03,0.0625,0.125,0.25 --class-balance-power 0.75`) and evaluate `C1_v4_replay_ucf` / `C1_v4_joint_xd`.
2. **Phase C (`C1`–`C2`):** Score UCF with `--prompt-domain cctv_subtle_v2 --adaptive-clip-zoom --boost-trigger-threshold 0.25 --adaptive-decay`, and run `scripts/classify_datastec_vlm.py` for `Data_stec` (`--vlm-fallback-preds` + `Unknown` triage CSV).
