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

## 3. Clean 6-Class Labelled Evaluation (`--exclude-unknown`)

**Result JSON:** `results/eval_D1_v2_overhaul_labelled_datastec.json` (`n_evaluated = 141` labelled S-TEC videos across 6 classes; `406` unlabelled `SmartHome Bench LLM` clips excluded from supervised head training/CV while still reported in `unknown_folder_breakdown`).

| Class | Support | Baseline Single-Split F1 | Overhaul + `Unknown` OOF F1 | Overhaul `--exclude-unknown` OOF Precision | Overhaul `--exclude-unknown` OOF Recall | Overhaul `--exclude-unknown` OOF F1 |
|---|---:|---:|---:|---:|---:|---:|
| `Normal` | 21 | 0.8889 (`n=4`) | 0.9524 | 0.9545 | 1.0000 | **0.9767** |
| `Stealing` | 58 | 0.3158 (`n=12`) | 0.3621 | 0.9167 | 0.7586 | **0.8302** |
| `Fighting` | 33 | 0.7059 (`n=7`) | 0.6479 | 0.6757 | 0.7576 | **0.7143** |
| `Sleeping_On_Duty` | 10 | 0.5000 (`n=2`) | 0.5714 | 0.7500 | 0.6000 | **0.6667** |
| `Fallen_Person` | 16 | 0.8571 (`n=3`) | 0.6154 | 0.5500 | 0.6875 | **0.6111** |
| `Unauthorized_Access` | 3 | 0.0000 (`n=1`) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Overall (6-class OOF)** | **141** | **0.6026** (7-cls val) | **0.5830** (7-cls OOF) | — | **0.7589** acc | **0.6332** (5-cls `n>=10`: **0.7598**) |

---

## 4. Exit Criteria Check & Next Steps

- **`Unknown` count `< 20`:** All `406` remaining `"Unknown"` videos belong to `SmartHome Bench LLM`, which has no ground-truth label file on GB10 (`unknown_folder_breakdown` now exposes this explicitly).
- **`Stealing` OOF F1 `>= 0.65`:** **MET (`0.8302`, `+0.5144` vs `0.3158` baseline)** once unlabelled `SmartHome Bench LLM` clips are excluded via `--exclude-unknown`, confirming the `smartbench_*` label collision hypothesis.
- **`oof_macro_f1 >= 0.75`:** **0.6332** across all 6 labelled classes (`0.7598` across the 5 classes with `n >= 10`); `Unauthorized_Access` has only `n = 3` total videos in `Data_stec`, limiting supervised learning on that class until more samples (or pure zero-shot prototype scoring) are added.
