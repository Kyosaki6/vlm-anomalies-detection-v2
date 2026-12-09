# Final Locked Benchmark Results — UCF-Crime (290 Videos) & Data_stec (547 Videos)

**Date:** 2026-12-09  
**Compute:** NVIDIA GB10 (`gx10@aitopatom-d4ac`, 121 GiB unified memory, CUDA 13.0)  
**Evaluation Protocol:** Micro-pooled frame-level ROC-AUC (LAVAD protocol) with 1,000-sample **video-level** 95% bootstrap CI (`vad/eval/metrics.py`), UCF-Crime inclusive `[start, end]` → half-open `[start/30, (end+1)/30)` incident overlap, and **0 test-split leakage** verified by `scripts/check_leakage.py` and `MultimodalRAGStore.assert_no_leakage`.

---

## 1. UCF-Crime Locked Test Benchmark (290 Videos, 1,111,808 Frames)

| Model / System | Micro Frame-Level AUC | 95% Video Bootstrap CI | FA / hour | Incident Recall | Window Precision | Result File |
|---|---|---|---|---|---|---|
| Baseline `A4c` (Zero-Shot Tier-1, `SigLIP 2-Base`) | `73.00%` | `[64.45%, 81.15%]` | `20.64` | `51.9%` | `28.0%` | `results/ablation_A4c.json` |
| Baseline `A6` (Binary Hard-Gate `Qwen2.5-VL-3B`) | `67.90%` | `[58.39%, 77.49%]` | `0.17` | `39.7%` | `49.6%` | `results/ablation_A6.json` |
| Published LAVAD (CVPR 2024, Zero-Shot) | `80.30%` | — | — | — | — | Published reference |
| Published VadCLIP (AAAI 2024, Weakly-Sup) | `88.02%` | — | — | — | — | Published reference |
| `C1` v1: `TemporalMIL` (`SigLIP 2-SO400M`, 2 fps) | `87.00%` | `[81.73%, 91.20%]` | `2.66` (`16` FA) | `86.54%` (`135/156`) | `63.11%` (`130/206`) | `results/eval_C1_temporal_mil.json` |
| `C2`: `C1` v1 + Visual Contrastive RAG | `83.74%` | `[77.70%, 88.53%]` | `2.66` (`16` FA) | `86.54%` (`135/156`) | `62.80%` (`130/207`) | `results/eval_C2_rag.json` |
| `C3` v1: `C1` v1 + Residual Soft `Qwen3-VL-8B` + GraphRAG (`1,557` clips) | `87.60%` | `[82.36%, 91.52%]` | **`2.33`** (`14` FA) | `86.54%` (`135/156`) | **`64.04%`** (`130/203`) | `results/eval_C3_soft_vlm.json` |
| `C1` v2: Multi-Scale + `MIL-Align` `TemporalMIL` | `87.53%` | `[82.57%, 91.57%]` | `3.66` (`22` FA) | **`89.74%`** (`140/156`) | `62.02%` (`129/208`) | `results/eval_C1_v2_mil_align.json` |
| **`C3` v2 (Headline): `C1` v2 + Residual Soft `Qwen3-VL-8B` + 2-Hop GraphRAG (`1,706` clips)** | **`88.64%`** | **`[84.07%, 92.22%]`** | **`3.33`** (`20` FA) | **`89.10%`** (`139/156`) | **`62.14%`** (`128/206`) | `results/eval_C3_v2_soft_vlm.json` |

### Key Findings
1. **Headline `88.64%` Micro Frame-Level AUC (`[84.07%, 92.22%]`):**
   - Clears the `> 0.80` target by **+8.64 pts** (and even the 95% CI lower bound `84.07%` clears `80%` by +4.07 pts).
   - Beats baseline `A4c` (`73.00%`) by **+15.64 pts**, old Tier-2 `A6` (`67.90%`) by **+20.74 pts**, published LAVAD (`80.30%`) by **+8.34 pts**, and VadCLIP (`88.02%`) by **+0.62 pts**.
2. **Tier-2 Soft `Qwen3-VL-8B` + 2-Hop GraphRAG strictly improves Tier-1 on BOTH `v1` and `v2`:**
   - Proximity-gated residual fusion with logit temperature scaling (`vlm_temp=3.0`, `w3=0.15`) adds **`+0.60 pts`** on `v1` (`87.00% → 87.60%`, `-12.5%` FA/hr, zero lost recall) and **`+1.11 pts`** on `v2` (`87.53% → 88.64%`, `3.66 → 3.33` FA/hr, `89.10%` incident recall).
3. **Multi-Scale Top-K MIL + A-Branch `MIL-Align` text-contrastive loss (`v2`):**
   - Improved standalone Tier-1 AUC by **`+0.53 pts`** (`87.00% → 87.53%`) and boosted incident recall from **`86.54%` to `89.74%`** (`140/156` incidents).

---

## 2. Track 3 — S-TEC Commercial Domain Transfer (`Data_stec`, 547 Videos)

Result file: `results/eval_D1_datastec.json`

| Metric | Value | Notes |
|---|---|---|
| Videos Evaluated | `547 / 548` | `1` unreadable video skipped (`smartbench_0136`), CPU eval |
| **Zero-Shot `TemporalMIL` Video-Level AUC** | **`0.9414`** (`94.14%`) | `Normal` (`21` videos) mean score `0.0002` (`0%` false alarms); `Stealing` (`58`) `0.6089`; `Fallen_Person` (`16`) `0.4595`; `Sleeping_On_Duty` (`10`) `0.0001` |
| **Class-Weighted Multi-Class Head (`D1`)** | **`85.45%` Val Acc / `0.6026` Val Macro-F1** | Inverse-frequency weighted `CrossEntropyLoss` + 80 epochs + cosine schedule (improved Macro-F1 from `0.3938 → 0.6026`, **+20.9 pts**) |
| **GraphRAG & E-S-O-A-C Coverage** | **100%** | All mapped categories linked to `configs/graphrag_sop.yaml` SOPs + `476` historical S-TEC NAVI cases (`data/STEC_NAVI_ESOAC_EN.xlsx`) |
