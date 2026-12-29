# Data_stec v7 — Label Hygiene Audit, Deduplication & Single-Domain Evaluation

**Date:** 2026-12-29  
**Plan:** `docs/superpowers/plans/2026-12-29-datastec-label-hygiene-and-clean-eval.md`  
**Branch:** `feat/v7-datastec-hygiene`  
**Execution:** 100% CPU-only (`--device cpu` on GB10 using cached SigLIP 2 embeddings, `cache/pose_physics/`, and `index/rag_v5c_pseudo/`); zero GPU used, zero leakage.

---

## 1. Forensic Data Hygiene Audit (`results/datastec_hygiene_audit.json`)

Running `scripts/audit_datastec_hygiene.py --manifest manifests/datastec_videos.csv --external-labels results/datastec_smarthome_gt_labels.csv` across all **548** manifest rows (`547` readable + `1` corrupt `smartbench_0136`) revealed 4 structural data defects that previously distorted `Data_stec` metrics:

| Defect | Exact Count | Concrete Evidence | Impact Before v7 Fix |
|---|---:|---|---|
| **Exact duplicate clip stems** | **42** (`548 → 506` unique; `547 → 505` readable) | `38/38` `Ăn trộm/smartbench_*` duplicated `SmartHome Bench LLM/smartbench_*`; `2` `Fallen_person/` duplicated `NGÃ/` (`1_078_1`, `1_084_1`); `1` `1_090_1` duplicated `NGÃ/` + `NGỦ/`; `1` `2_071_1` duplicated `NGÃ/` + `TRỘM CẮP/` | Train↔val leakage in 5-fold CV (`n=378`) |
| **Contradictory labels on duplicate clips** | **12** | `10` `smartbench_*` clips labeled `Stealing` in `Ăn trộm/` vs `Unauthorized_Access` in official `SmartHome-Bench` GT; `1_090_1` (`Fallen_Person` vs `Sleeping_On_Duty`); `2_071_1` (`Fallen_Person` vs `Stealing`) | Conflicting ground-truth targets for identical videos |
| **Staged single-camera guard shoot** | **28** clips in **1** group (`stec_guard_shoot_20260806`) | Consecutive ~30 s slices (`clip_20260806_150314`–`151730`) of one guard on one camera; `smoking`/`unprofessional_posture`/`sitting_in_motorbike` (`21` clips) previously mapped to `Normal` | Inflated `Normal` OOF F1 (`0.9767`) via camera memorization |
| **Suspicious `*_0` filenames in anomaly folder** | **3** clips | `stec_TR_M_C_P__1_051_0_f592738e`, `1_057_0`, `2_034_0` inside `TRỘM CẮP/` | Noise inside parking-lot `Stealing` subset |

---

## 2. Why Global Mixed-Domain Zero-Shot AUC Collapsed (`92.95% → 72.26% → 50.45% → 34.00%`)

Per-domain breakdown from `results/eval_D1_v7_dedup_strict_all.json` (`505` unique readable videos, `336` labelled + `169` out-of-scope excluded):

| Physical Source Domain | Unique Videos (`Labelled`) | `Normal` (`mean MIL`) | `Anomalous` (`mean MIL`) | Within-Domain Zero-Shot AUC |
|---|---:|---:|---:|---:|
| **`smarthome_ring`** (US Ring doorbell, SmartHome-Bench GT) | 406 (`237`) | 173 (`0.8771`) | 64 (`0.9781`) | **75.42%** |
| `parking_lot_bench` (`1_xxx` 4K parking-lot clips) | 71 (`71`) | 0 (`—`) | 71 (`0.1777`) | `—` (no Normal clips) |
| `stec_guard_shoot` (VN staged guard shoot) | 28 (`28`) | 0 (`—`) | 28 (`0.0146`) | `—` (no Normal clips) |
| **Pooled all 3 domains (invalid cross-domain mix)** | **505 (`336`)** | **173 (`0.8771`)** | **163 (`0.4640` mix)** | **34.00%** (domain-shift inversion) |

**Key finding:** Because `parking_lot_bench` and `stec_guard_shoot` have **zero** genuine `Normal` clips under `--strict-guard-policy`, pooling all three domains into one global binary AUC compares Ring doorbell `Normal` (`mean 0.8771`) against VN parking-lot/guard `Anomalous` (`mean 0.0146–0.1777`), inverting global AUC to `34.00%`. When evaluated **within the single clean `smarthome_ring` domain** (where `Normal` and `Anomalous` share the same camera type and official human GT), **true zero-shot video AUC is `75.42%`** (`mean 0.8771` vs `0.9781`; `Fallen_Person 1.0000`, `Unauthorized_Access 0.9999`, `Fire_Leak_Damage 0.9978`, `Stealing 0.9677`). The issue on Ring footage is **operating-threshold shift** (`0.5` calibrated on UCF/XD flags `89%` of Ring normals), not ranking collapse.

---

## 3. Clean Leak-Free v7 Benchmarks (`results/eval_D1_v7_*.json`)

| Benchmark | Result JSON | `n` (Unique Labelled) | Zero-Shot AUC | Val Acc | 5-Fold Group-CV OOF Acc | Key Per-Class OOF F1 |
|---|---|---:|---:|---:|---:|---|
| **Single-Domain SmartHome-Bench Ring (`v7`)** | `eval_D1_v7_smarthome_ring_237.json` | **237** (`237` groups) | **75.42%** | **85.71%** | **83.54%** | `Normal 0.9249` (`n=173`), `Stealing 0.7356` (`n=43`), `Unauthorized_Access 0.3200` (`n=13`), `Fallen_Person 0.3333` (`n=5`), `Fire 0.0000` (`n=3`) |
| **Ring Normal-Reference Calibration (`v7`)** | `eval_D1_v7_smarthome_ring_normref.json` | 194 eval (`43` calib Normal held out) | `76.76%` raw MIL vs `56.08%` norm-ref (`72.67%` blend) | — | — | Honest diagnostic: cross-house Ring static cosine distance (`56.08%`) underperforms TemporalMIL (`76.76%`) because each Ring clip is a different house/porch |
| **All Unique + Strict Guard Policy + Group-CV (`v7`)** | `eval_D1_v7_dedup_strict_all.json` | **336** (`309` groups, `42` dupes removed) | `34.00%` pooled (**75.42%** within `smarthome_ring`) | 73.02% (group-split) | **73.51%** | `Normal 0.9222`, `Fighting 0.7397`, `Stealing 0.6014`, `Fallen_Person 0.4118`, `Unauthorized_Access 0.3077`; `Guard_Policy_Violation 0.0000` & `Sleeping_On_Duty 0.0000` (honest reflection of single-shoot `stec_guard_shoot_20260806`) |
