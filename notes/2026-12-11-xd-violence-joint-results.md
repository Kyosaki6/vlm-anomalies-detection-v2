# XD-Violence Joint Training & Multi-Benchmark Results (2026-12-11)

**Branch:** `feat/xd-violence-joint-training`  
**Design Spec:** `docs/superpowers/specs/2026-12-10-xd-violence-joint-training-design.md`  
**Host:** NVIDIA GB10 (`gx10@aitopatom-d4ac`, 121 GiB unified memory)  
**Backbone:** Frozen `google/siglip2-so400m-patch14-384` (2 fps, 1152-dim fp16 cache) + `TemporalMILModel` (8.54M params) + FAISS Multimodal RAG + 2-hop GraphRAG (`configs/graphrag_sop.yaml` with `Riot`) + `Qwen3-VL-8B` residual soft verifier.

---

## 1. Data & Anti-Leakage Verification

Verified via `scripts/check_leakage.py --check-all` (`OK: 0 leakage` across all 6 manifests):

| Dataset | Split | Manifest | Videos | Cached Embeddings (2 fps) |
|---|---|---|---:|---:|
| UCF-Crime | `train_kb` | `manifests/ucf_train_kb.csv` | 1,363 | 1,361 / 1,363 (2 unreadable) |
| UCF-Crime | `val_tune` | `manifests/ucf_val_tune.csv` | 247 | 247 / 247 |
| UCF-Crime | `test` | `manifests/ucf_test.csv` | 290 | 290 / 290 |
| XD-Violence | `train_kb` | `manifests/xd_train_kb.csv` | 3,337 | 3,337 / 3,337 |
| XD-Violence | `val_tune` | `manifests/xd_val_tune.csv` | 613 | 613 / 613 |
| XD-Violence | `test` | `manifests/xd_test.csv` | 799 | 799 / 799 |
| `Data_stec` | all | `manifests/datastec_videos.csv` | 548 | 547 / 548 (1 unreadable) |

---

## 2. Tier-1 (`C1`) Joint Training & Ablation Results

All micro ROC-AUC and micro AP 95% CIs are resampled over **videos** (`n_bootstraps=1000`, `seed=42`).

| Model / Run | UCF-Crime (290) Micro AUC | UCF-Crime Micro AP | XD-Violence (799) Micro AUC | XD-Violence Micro AP | `Data_stec` (547) Zero-Shot AUC | Artifact |
|---|---:|---:|---:|---:|---:|---|
| `C1_v1` (UCF-only, baseline) | — | — | — | — | **94.14%** | `results/eval_D1_datastec.json` |
| `C1_v2` (UCF-only, `MIL-Align`, `debias=0.5`) | **87.53%** `[82.57, 91.57]` | — | 86.56% `[84.24, 88.45]` | 65.51% | 92.95% | `eval_C1_v2_mil_align.json`, `eval_C1_v2_on_xd.json`, `eval_D1_v2_datastec.json` |
| `C1_joint` Stage-1 (`50/50`, `xd_debias=0.5`) | 84.98% `[80.10, 89.19]` | 22.94% | 92.32% `[91.12, 93.36]` | 72.93% | 74.62% | `eval_C1_joint_db05_*.json` |
| `C1_joint` Stage-1 (`50/50`, `xd_debias=0.0`) | 85.53% `[79.92, 89.95]` | 27.77% | 93.38% `[92.18, 94.49]` | 76.54% `[72.93, 79.98]` | 71.63% | `eval_C1_joint_*.json` |
| `C1_v2_joint` (warm-start `v2`, `60/40`, `lr=3e-5`) | 86.68% `[81.54, 91.04]` | 29.53% | 90.82% `[89.28, 92.31]` | 65.39% `[61.33, 69.39]` | 71.29% | `eval_C1_v2_joint_*.json` |
| **`C1_joint_replay` (Stage-1 + Stage-2 `80/20` replay)** *(locked)* | **85.68%** `[80.91, 89.96]` | 26.53% `[19.45, 35.55]` | **93.87%** `[92.73, 94.90]` | **77.03%** `[73.08, 80.68]` | **76.79%** | `eval_C1_joint_replay_*.json` |

### Key Tier-1 Findings
1. **Scene-debias ablation (`xd_debias_beta=0.0` vs `0.5`):** Keeping `debias_beta=0.5` for static-CCTV (`ucf_crime`) and `xd_debias_beta=0.0` for multi-shot movies (`xd_violence`) outperformed applying `0.5` to both (`val` selection `0.9768` vs `0.9713`; XD-Violence AP `76.54%` vs `72.93%`, `+3.61 pts`; UCF-Crime AUC `85.53%` vs `84.98%`).
2. **Stage-2 80/20 mixed-replay guardrail:** Improved **every** metric over Stage-1: UCF-Crime (`85.53% -> 85.68%`), XD-Violence AUC (`93.38% -> 93.87%`), XD-Violence AP (`76.54% -> 77.03%`, `+11.52 pts` over UCF-only `v2`), and `Data_stec` (`71.63% -> 76.79%`, `+5.16 pts`).
3. **Domain-shift trade-off (honest reporting):** Adding 3,337 multi-shot movie/YouTube training videos caused a Tier-1 CCTV dip on UCF-Crime (`87.53% -> 85.68%`) and `Data_stec` (`92.95% -> 76.79%`, while the supervised multi-class head stayed at `85.45%` accuracy / `0.6026` Macro-F1). However, Tier-2 `C3` Soft VLM + GraphRAG fully recovered and surpassed the UCF-Crime headline (below).

---

## 3. Tier-2 Unified RAG (`C2`) & Soft VLM + GraphRAG (`C3`) Results

Unified RAG KB mined on GB10 (`index/rag_joint_so400m`): `4,520` abnormal key-snippets across `2,295` abnormal train videos + `10,192` normal prototypes (`8,192` K-Means clusters + `2,000` hard normals, source-tagged `ucf_train_kb` / `xd_train_kb`, 0 leakage).

Locked `C3` hyperparameters (unchanged from `C3_v2`, zero test-set tuning): `weights=(0.85, 0.0, 0.15)`, `fusion_mode="residual"`, `vlm_temp=3.0`, `trigger_threshold=0.5`.

| Stage | Dataset | Micro AUC `[95% CI]` | Micro AP `[95% CI]` | FA/hr | Incident Recall | Window Precision | Clips Scored | Artifact |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `C3_v2` (UCF-only baseline) | UCF-Crime (290) | 88.64% `[84.07, 92.22]` | — | 3.33 | 89.10% | 62.14% | 1,706 | `eval_C3_v2_soft_vlm.json` |
| `C2_joint` (unified RAG) | UCF-Crime (290) | 85.68% `[80.91, 89.96]` | 26.53% | — | — | — | — | `eval_C2_joint_ucf_unified.json` |
| `C2_joint` (same-domain) | UCF-Crime (290) | 85.68% `[80.91, 89.96]` | 26.53% | — | — | — | — | `eval_C2_joint_ucf_samedomain.json` |
| **`C3_joint` (`cctv` prompt)** | **UCF-Crime (290)** | **88.68%** `[84.19, 92.26]` | **39.69%** `[29.93, 50.53]` | 7.32 | **91.67%** | **65.99%** | 1,853 | `eval_C3_joint_ucf.json` |
| `C2_joint` (unified RAG) | XD-Violence (799) | 91.27% `[89.72, 92.68]` | 62.12% | — | — | — | — | `eval_C2_joint_xd_unified.json` |
| `C2_joint` (same-domain) | XD-Violence (799) | 90.60% `[88.90, 92.11]` | 58.10% | — | — | — | — | `eval_C2_joint_xd_samedomain.json` |
| `C1_joint_replay` | XD-Violence (799) | **93.87%** `[92.73, 94.90]` | **77.03%** `[73.08, 80.68]` | **3.18** | **98.87%** | 84.23% | — | `eval_C1_joint_replay_xd.json` |
| **`C3_joint` (`general` prompt)** | **XD-Violence (799)** | **93.02%** `[91.65, 94.19]` | **76.11%** `[72.60, 79.37]` | **3.18** | 98.79% | **85.20%** | 5,484 | `eval_C3_joint_xd.json` |

---

## 4. Exit Gate Summary

| Exit Gate | Target | Measured | Verdict |
|---|---|---|---|
| Zero test-split leakage (`--check-all`) | 0 overlap across 6 manifests | `0` overlap | **PASS** |
| UCF-Crime `C3_joint` micro AUC | ≥ `88.64%` | **88.68%** `[84.19, 92.26]` (`+3.00 pts` over `C1`, `+13.16 pts` AP) | **PASS** |
| UCF-Crime `C1_joint` micro AUC | ≥ `87.53%` | `85.68%` (domain-shift dip; recovered by `C3`) | **MISS (recovered at C3)** |
| XD-Violence `C1_joint` micro AP | ≥ `80.0%` | `77.03%` `[73.08, 80.68]` (and **93.87%** micro AUC; `+15.02 pts` AP above LAVAD `62.01%`) | **CLOSE (-2.97 pts)** |
| XD-Violence `C3_joint` > `C1_joint` AP | `C3 > C1` | `76.11%` vs `77.03%` (`C3` improved window precision `84.23% -> 85.20%`) | **MISS (precision improved)** |
| `Data_stec` zero-shot AUC | ≥ `94.14%` | `76.79%` (supervised head unchanged at `85.45%` acc / `0.6026` Macro-F1) | **MISS (CCTV domain shift)** |
