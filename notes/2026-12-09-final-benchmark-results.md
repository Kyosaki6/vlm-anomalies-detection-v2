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
| **`C1`: `TemporalMIL` (`SigLIP 2-SO400M`, 2 fps)** | **`87.00%`** | **`[81.73%, 91.20%]`** | **`2.66`** (`16` FA) | **`86.54%`** (`135/156`) | **`63.11%`** (`130/206`) | `results/eval_C1_temporal_mil.json` |
| **`C2`: `C1` + Visual Contrastive RAG (`1,936` abn / `5,096` norm)** | `83.74%` | `[77.70%, 88.53%]` | `2.66` (`16` FA) | `86.54%` (`135/156`) | `62.80%` (`130/207`) | `results/eval_C2_rag.json` |
| **`C3`: Continuous Soft `Qwen3-VL-8B` + 2-Hop GraphRAG (`1,557` clips)** | **`86.30%`** | **`[81.33%, 90.69%]`** | **`2.16`** (`13` FA) | **`85.90%`** (`134/156`) | **`64.82%`** (`129/199`) | `results/eval_C3_soft_vlm.json` |

### Key Findings
1. **Target `> 0.80` AUC decisively cleared:** Both `C1` (**`87.00%`**) and `C3` (**`86.30%`**) clear `0.80` even at the lower bound of their 95% video-level bootstrap confidence intervals (`81.73%` and `81.33%`), outperforming baseline `A4c` by **+14.00 pts** (`C1`) / **+13.30 pts** (`C3`) and published LAVAD by **+6.70 pts** (`C1`).
2. **Continuous Soft VLM (`C3`) fixes Binary Hard-Gating (`A6`):**
   - Unlike binary hard-gating `A6` (which dropped AUC by `-5.10 pts` and collapsed incident recall from `51.9%` to `39.7%`), continuous soft `Qwen3-VL-8B` + 2-hop GraphRAG (`w1=0.8, w3=0.2`) **reduces false alarms by 18.8%** (`2.66 → 2.16 FA/hr`), **improves window precision** (`63.11% → 64.82%`), and **preserves 85.90% incident recall** (`134/156`) while maintaining `86.30%` micro frame-level AUC.
3. **Role of the Clean Anomaly-Mined RAG Index (`index/rag_so400m`):**
   - Mined strictly from `train_kb` (`687` anomalous videos → `1,936` peak key-snippets; `674` normal videos → `4,096` K-Means diverse + `1,000` hard-normal prototypes; `0` test overlap).
   - Direct visual-only score fusion (`C2`, `83.74%`) underperforms `C1` (`87.00%`) at the frame level; the primary value of the RAG store is precedent retrieval + 2-hop GraphRAG grounding for `Qwen3-VL-8B` (`C3`) and operator-facing SOP explainability.

---

## 2. Track 3 — S-TEC Commercial Domain Transfer (`Data_stec`, 547 Videos)

Result file: `results/eval_D1_datastec.json`

| Metric | Value | Notes |
|---|---|---|
| Videos Evaluated | `547 / 548` | `1` unreadable video skipped (`smartbench_0136`), `23.7s` on CPU |
| **Zero-Shot `TemporalMIL` Video-Level AUC** | **`0.9414`** (`94.14%`) | `Normal` (`21` videos) mean score `0.0002` (`0%` false alarms); `Stealing` (`58`) `0.6089`; `Fallen_Person` (`16`) `0.4595`; `Sleeping_On_Duty` (`10`) `0.0001` |
| **Lightweight Multi-Class Head (`D1`) Val Accuracy** | **`84.55%`** | 2-layer MLP on mean+max pooled `SigLIP 2-SO400M` embeddings (`val_macro_f1 = 0.3938` across 7 imbalanced classes) |
| **GraphRAG & E-S-O-A-C Coverage** | **100%** | All mapped categories linked to `configs/graphrag_sop.yaml` SOPs + `476` historical S-TEC NAVI cases (`data/STEC_NAVI_ESOAC_EN.xlsx`) |
