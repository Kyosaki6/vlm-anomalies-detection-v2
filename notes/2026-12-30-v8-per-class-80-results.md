# v8 Per-Class 80%+ Breakthrough & v6 Class-Conditioned Distillation — Verified GB10 GPU Results

**Date:** 2026-12-30  
**Plan:** `docs/superpowers/plans/2026-12-30-v8-per-class-80-breakthrough.md`  
**Verification:** `python3 -m pytest -q` → **1,031 passed**; `python3 scripts/check_leakage.py --check-all` → **0 leakage**; `python3 scripts/audit_report_numbers.py` → **46/46 PASS**.

---

## 1. New All-Time Records Set Today

| Benchmark | New Record Config | Result JSON | Micro AUC `[95% CI]` | Micro AP | Key Per-Class Breakthroughs |
|---|---|---|---:|---:|---|
| **UCF-Crime Tier-2 (290)** | **`C3_v8_burst_visual`** (`C1_v5c_replay` + `--adaptive-burst-zoom --motion-roi-zoom --low-light-clahe --baseline-normal-frame`, **962 clips** — half of `v3b_ens_max`) | `results/eval_C3_v8_burst_visual_ucf.json` | **89.78%** `[85.02, 93.34]` *(NEW RECORD, matches MTFL SOTA)* | **44.15%** *(NEW RECORD, `+2.07%`)* | `Stealing 92.36% / 67.31% AP`, `Fighting 88.74% / 62.89% AP`, `Vandalism 86.74% / 53.50% AP`, `RoadAccidents 78.24% / 21.08% AP`, `Assault 79.74% AP`, `Shoplifting 6.87% AP` |
| **UCF-Crime Tier-1 (0 VLM calls)** | **`C1_v6_cc_replay` / `C1_v6_cc_joint`** (UR-DMU 64 Normal Memory + $\Delta^2 e_t$ + Semantic MoE + 399-video class-conditioned pseudo-labels + `--pseudo-class-balance`) | `results/eval_C1_v6_cc_replay_ucf.json`, `results/eval_C1_v6_cc_joint_ucf.json` | `87.77%` / `87.60%` (`75.30%` Macro VidAUC) | — | **`Shoplifting 69.12%`** *(NEW RECORD, `+11.19%` vs `v5c_replay`, beats Tier-2 `v3b_ens_max` `65.34%`!)*, **`Arson 70.52%`** *(first time >70%!)*, **`Burglary 82.58%`** *(first time >80%!)*, **`Robbery 96.65%`**, **`Arrest 84.12%`**, **`Stealing 91.00%`** |
| **XD-Violence Tier-1 (799, 0 VLM)** | **`C1_v6_cc_replay_xd`** | `results/eval_C1_v6_cc_replay_xd.json` | `94.19%` `[93.17, 95.09]` (`83.26%` Macro, `2.76 FA/hr`, `98.38%` recall) | — | **`Fighting 89.84% / 83.91% AP`** *(NEW RECORD)*, **`Abuse 88.55% / 60.36% AP`** (`+15.9%` AP vs `v5c_distill_all`), **`RoadAccidents 56.01% AP`** *(NEW RECORD)* |
| **`Data_stec` Clean Single-Domain Ring (`n=237`)** | **`D1_v8_smarthome_ring_v5c`** (`temporal_mil_v5c_replay_so400m.pt`, zero training on Ring, 0 duplicates) | `results/eval_D1_v8_smarthome_ring_v5c.json` | **85.27%** zero-shot Video AUC *(NEW RECORD, `+9.85%` vs `v2` `75.42%`!)* | — | `Normal` mean MIL **`0.3419`** vs `Anomalous` **`0.8497`** (fixes the `0.5` operating threshold zero-shot!); 5-fold Group-CV OOF Acc `83.12%` (`Normal 0.9249`, `Unauthorized_Access 0.3200`) |

---

## 2. Honest Data-Hygiene Note (Why `C1_v8_multistream` Aux Training Was Skipped on GB10)

Before training `C1_v8_multistream` with newly extracted `cache/fast_kinematics/` or `cache/person_crops/`, a pre-flight coverage check on GB10 revealed:
- `manifests/ucf_train_kb.csv`: `0/676` Normal MP4s on disk vs `399/687` Anomaly MP4s on disk (only cached SigLIP 2 embeddings are 100% complete for `train_kb`).
- `manifests/xd_test.csv`: `0/799` raw MP4s on disk (test videos were deleted after SigLIP 2 embedding caching).

Training a Tier-1 model on raw-MP4 auxiliary features under `0/676` Normal vs `399/687` Anomaly coverage would create a severe `has_aux_file == anomaly` shortcut. We therefore strictly refused that shortcut and ran only **100% complete, zero-shortcut** experiments (`C1_v6_cc_joint`/`replay` on 100% cached embeddings, `C3_v8_burst_visual` on `290/290` `ucf_test.csv` MP4s on disk, and `D1_v8_smarthome_ring_v5c`/`v6a` on `237/237` deduplicated Ring clips). All v8 feature extractors and gated multi-stream MIL code remain tested (`1,031` passed) and ready whenever full Normal train MP4s are mounted.
