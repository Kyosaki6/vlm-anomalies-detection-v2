# Data_stec (`D1`) Per-Label Overhaul — Verification Results

**Date:** 2026-12-14  
**Plan:** `docs/superpowers/plans/2026-12-13-datastec-per-label-overhaul.md`  
**Result JSON:** `results/eval_D1_v2_overhaul_datastec.json`  
**Baseline Reference:** `results/eval_D1_joint_replay_datastec.json`  
**Execution Mode:** CPU-only on GB10 (`CUDA_VISIBLE_DEVICES="" --device cpu`, zero GPU impact alongside resident vLLM process), `checkpoints/temporal_mil_so400m_v2.pt`, `SigLIP 2-SO400M` text prototypes (`--use-text-prototypes`), 5-fold stratified OOF CV (`--cv-folds 5`), elapsed `44.95 s`.

---

## 1. Folder Audit Finding (`Unknown` = 406 / 547)

Auditing `manifests/datastec_videos.csv` (548 rows, 547 cached, 1 unreadable `smartbench_0136`) on GB10 revealed that **100% of the 406 `"Unknown"` videos come from a single flat folder**:

| Raw Folder (`split`) | Rows | Cached | Mapped S-TEC Class | Notes |
|---|---:|---:|---|---|
| `SmartHome Bench LLM` | 407 | 406 | `Unknown` | Flat folder of `smartbench_*.mp4` clips with **no label CSV/JSON/txt** on GB10 |
| `Ăn trộm` | 38 | 38 | `Stealing` | Contains `smartbench_*.mp4` clips (same source camera domain as `SmartHome Bench LLM`) |
| `TRỘM CẮP` | 20 | 20 | `Stealing` | — |
| `Đánh nhau` | 33 | 33 | `Fighting` | — |
| `NGÃ` + `Fallen_person` | 16 | 16 | `Fallen_Person` | `14` + `2` |
| `Security_guard_using_phone` + `NGỦ` | 10 | 10 | `Sleeping_On_Duty` | `7` + `3` |
| `NHẢY` | 3 | 3 | `Unauthorized_Access` | Tiny support (`n=3`) |
| `Security_guard_{sitting_in_motorbike,smoking,unprofessional_posture}` | 21 | 21 | `Normal` | `7` + `7` + `7` |

**Root-cause diagnosis:** `SmartHome Bench LLM` was not mapped to a fabricated single incident class because it contains mixed unlabelled clips with no ground-truth label file on disk. It is now transparently surfaced in `unknown_folder_breakdown: {"SmartHome Bench LLM": 406}`. Moreover, because `Ăn trộm` (`38/58` of `Stealing`) also consists of `smartbench_*.mp4` clips, including 406 unlabelled `smartbench_*.mp4` clips as class `"Unknown"` directly causes `Stealing` vs `"Unknown"` label-noise confusion.

---

## 2. Quantitative Comparison (Baseline vs Overhaul)

| Metric | Baseline (`eval_D1_joint_replay_datastec.json`) | Overhaul (`eval_D1_v2_overhaul_datastec.json`) | Notes |
|---|---:|---:|---|
| Videos Evaluated | `547 / 548` | `547 / 548` | 1 corrupt (`smartbench_0136`) skipped |
| `zero_shot_video_auc` | `0.7679` | **`0.9295`** | `+0.1616` on `temporal_mil_so400m_v2.pt` |
| `use_text_prototypes` | `false` | `true` | 9 S-TEC classes via `SigLIP 2-SO400M` |
| Single-split `val_accuracy` | `0.8545` | `0.8455` | `n_val=110` |
| Single-split `val_macro_f1` | `0.6026` | `0.5800` | Noisy on tiny val supports (`n=1,2,3`) |
| **5-Fold OOF Accuracy** | — (not measured) | **`0.8282`** | Full `547`-video out-of-fold |
| **5-Fold OOF Macro F1** | — (not measured) | **`0.5830`** | Full `547`-video out-of-fold |

### Per-Class 5-Fold OOF Breakdown (`n_evaluated = 547`)

| Class | Support | Baseline Single-Split F1 | Overhaul 5-Fold OOF Precision | Overhaul 5-Fold OOF Recall | Overhaul 5-Fold OOF F1 |
|---|---:|---:|---:|---:|---:|
| `Normal` | 21 | 0.8889 (`n=4`) | 0.9524 | 0.9524 | **0.9524** |
| `Unknown` (`SmartHome Bench LLM`) | 406 | 0.9506 (`n=81`) | 0.9513 | 0.9138 | 0.9322 |
| `Fighting` | 33 | 0.7059 (`n=7`) | 0.6053 | 0.6970 | 0.6479 |
| `Fallen_Person` | 16 | 0.8571 (`n=3`) | 0.5217 | 0.7500 | 0.6154 |
| `Sleeping_On_Duty` | 10 | 0.5000 (`n=2`) | 0.5455 | 0.6000 | **0.5714** |
| `Stealing` | 58 | 0.3158 (`n=12`) | 0.3621 | 0.3621 | **0.3621** |
| `Unauthorized_Access` | 3 | 0.0000 (`n=1`) | 0.0000 | 0.0000 | 0.0000 |

---

## 3. Exit Criteria Check & Next Steps

- **`Unknown` count `< 20`:** **Not met (data limitation, not mapping bug)** — all `406` remaining `"Unknown"` videos belong to `SmartHome Bench LLM`, which has no ground-truth label file on GB10 (`unknown_folder_breakdown` now exposes this explicitly).
- **`Stealing` OOF F1 `>= 0.65` & `oof_macro_f1 >= 0.75`:** **Not met while 406 unlabelled `smartbench_*` clips remain in class `"Unknown"`** (`Stealing` OOF F1 improved `0.3158 -> 0.3621`, recall `0.2500 -> 0.3621`; `Normal` OOF F1 `0.9524`, `Sleeping_On_Duty` OOF F1 `0.5714`).
- **Actionable follow-up:** Obtain the upstream `SmartHome Bench LLM` annotation CSV (or exclude unlabelled `"Unknown"` videos when training/evaluating the supervised S-TEC multi-class head) to remove the `smartbench_*` label collision with `Ăn trộm` (`Stealing`) and measure true 6-class S-TEC OOF macro F1.
