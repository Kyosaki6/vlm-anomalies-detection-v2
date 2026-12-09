# Phase 0–2 Training & Embedding Extraction Report (2026-12-09)

**Date:** 2026-12-09  
**Branch:** `feat/phase4-report-gate`  
**Compute:** NVIDIA GB10 (`gx10@aitopatom-d4ac`, 121 GiB unified memory, CUDA 13.0)  
**Gate:** `2026-12-09 go` logged in `notes/gb10-gate.md` (two idle readings 16 minutes apart: `0%` util, `36°C`, `117 GiB` available RAM)  
**Master Plan:** `notes/2026-12-07-plan-above-080-auc.md`

---

## 1. Executive Summary

We completed **Phase 0** (anti-leakage splits), **Phase 1** (`google/siglip2-so400m-patch14-384` 2 fps embedding extraction for UCF-Crime train and `Data_stec`), and **Phase 2.1** (weakly-supervised `TemporalMILModel` training on `train_kb`), plus a full authenticated `rclone` recovery of `Data_stec`.

| Milestone | Scope | Result | Status |
|---|---|---|---|
| **Phase 0: Anti-Leakage Splits** | `manifests/ucf_train.csv` (1,610) | `train_kb=1,363`, `val_tune=247`, `test=290`, **0 overlap** (`scripts/check_leakage.py`) | **Done** |
| **Phase 1a: UCF-Crime Train Embeddings** | `google/siglip2-so400m-patch14-384`, 2 fps, `bf16`, `bs=64` | **1,608 / 1,610** valid `.npy` cached (2 corrupt files from a mid-run reboot removed before training) | **Done** |
| **Phase 1b: UCF-Crime Test Embeddings** | `manifests/ucf_test.csv` (290 videos) | `0 / 290` (`FileNotFoundError`: `datasets/ucf_crime/test/` is not present on GB10 yet) | **Pending test video sync** |
| **Phase 2.1: Temporal MIL Head (`C1`)** | `TemporalMILModel` (8.54M params, `debias_beta=0.5`, 30 epochs) | **Best `val_tune` video-level AUC = `0.9911`** (6.9 min total, `checkpoints/temporal_mil_so400m.pt`, 33 MB) | **Done** |
| **`Data_stec` Download Recovery** | Google Drive folder via authenticated `rclone` | **100% complete** (`1,948` newly transferred, `41,349 / 41,349` checked; fixed anonymous `gdown` 403 rate-limit failure) | **Done** |
| **`Data_stec` Embeddings (Phase 6 prep)** | `manifests/datastec_videos.csv` (548 videos), `SigLIP 2-SO400M`, 2 fps | **547 / 548** videos (`31,717` frames, 35.2 min, 15.0 fps avg; 1 unreadable file: `smartbench_0136`) | **Done** |

---

## 2. Detailed Measurements & Engineering Notes

### 2.1 Phase 0 — Anti-Leakage Gate
- Implemented `scripts/check_leakage.py` with deterministic SHA-256 stratified splitting (`--make-splits`) and automated overlap verification:
  - `manifests/ucf_train_kb.csv`: **1,363** videos (`split=train_kb`)
  - `manifests/ucf_val_tune.csv`: **247** videos (`split=val_tune`, 123 anomalous / 124 normal)
  - `manifests/ucf_test.csv`: **290** videos (strictly eval-only; 0 intersection with `train_kb` or `val_tune`).

### 2.2 Phase 1 — `SigLIP 2-SO400M` (2 fps) Extraction
- Added `bfloat16` support to `vad/embed/siglip.py` and `--batch-size` CLI flag to `scripts/precompute_embeddings.py`.
- Throughput on GB10 (`bfloat16`, `batch_size=64`): **~38.5 – 49.0 frames/s** on UCF-Crime train videos.
- A mid-run box reset around `11:08` stopped extraction at `1,277 / 1,610` and left 2 truncated `.npy` files (`Normal_Videos563_x264`, `Normal_Videos564_x264`). Resuming finished the remaining `333 / 333` videos (`195,343` frames in `84.6` min); the 2 corrupt files were detected via `np.load(..., mmap_mode="r")` and removed cleanly.
- Total `siglip2-so400m` cache footprint on GB10: **2,155 `.npy` files, `1.9 GiB`** (`1,608` UCF-Crime train + `547` `Data_stec`).

### 2.3 Phase 2.1 — Weakly-Supervised Temporal MIL (`C1`)
- Implemented `vad/models/temporal_mil.py` (`LocalGlobalTemporalBlock` + `TemporalMILModel` + `mil_bce_loss`) and `scripts/train_temporal_mil.py`, with unit tests in `tests/vad_suite/test_temporal_mil.py`.
- Architecture & Hyperparameters:
  - Input: frozen L2-normalized `SigLIP 2-SO400M` 2 fps embeddings (`dim=1152`), scene-debiased with running video median (`debias_beta=0.5`), `max_len=256`.
  - Encoder: 2× `LocalGlobalTemporalBlock` (dilated 1D conv `d=1,2` + 4-head self-attention + FFN, `hidden_dim=512`, `dropout=0.5`, **8,538,242** trainable parameters).
  - Branches: Binary anomaly `C-Branch` (Top-K MIL BCE with `top_k_frac=0.125`, smoothness `8e-5`, sparsity `8e-5`) + residual SigLIP-aligned `A-Branch` (`a_gate` initialized at `0.1`).
  - Optimizer: `AdamW(lr=1e-4, weight_decay=1e-2)` + `CosineAnnealingLR(T_max=30)`, `batch_size=32`, `seed=42`.
- Training curve highlights (`train_kb=1,361`, `val_tune=247`, `411.8s` total / `~13.7s/epoch`):
  - Epoch 01: `loss=0.3587`, `val_video_auc=0.9870`
  - Best epoch: **`val_video_auc=0.9911`** → saved to `checkpoints/temporal_mil_so400m.pt` (`33 MB`)
  - Epoch 30: `loss=0.0001`, `val_video_auc=0.9883`
- Bug caught & fixed during run: `vad/eval/metrics.py::roc_auc` expects `(scores, labels)`, not `(labels, scores)`. Fixing this eliminated an initial `val_video_auc=nan` before relaunching the full 30-epoch run.

### 2.4 `Data_stec` Download & Embeddings
- Anonymous `gdown` (`fast_dl_stec.py`, 16 workers) failed on `22,992 / 23,598` files due to Google Drive anonymous IP rate limiting (`403`).
- Installed `rclone v1.76.0` (`aarch64`) on GB10, configured a personal OAuth client (`gdrive:`), and completed `rclone copy --ignore-existing` (`1,948 / 1,948` newly transferred, `41,349 / 41,349` checked, `9m53.7s`).
- Built `scripts/prepare_datastec_manifest.py` → `manifests/datastec_videos.csv` (**548** videos across `Ăn trộm`, `Đánh nhau`, `TRỘM CẮP`, `NGÃ`, `NGỦ`, `NHẢY`, `Fallen_person`, 4× `Security_guard_*`, and `SmartHome Bench LLM`).
- Extracted `547 / 548` `SigLIP 2-SO400M` 2 fps embeddings (`31,717` frames, `35.2` min). One corrupt video (`smartbench_0136`) was skipped gracefully.

---

## 3. Honest Caveats & What Is NOT Measured Yet

1. **`0.9911` is video-level AUC on `val_tune`, NOT frame-level AUC on `ucf_test`.** Video-level AUC (normal vs anomalous video) is much easier than frame-level micro-AUC on the 290 UCF-Crime test videos. Do **not** cite `0.9911` as a benchmark frame-level AUC.
2. **Locked UCF-Crime Test (`290` videos) has not been evaluated yet** because `datasets/ucf_crime/test/` is not on GB10. Extracting those 290 videos and measuring micro frame-level AUC + video-level 95% bootstrap CI is Priority #1 in `notes/2026-12-09-next-steps-plan.md`.
3. **A-Branch contrastive text alignment loss** is not yet wired into `train_temporal_mil.py` (the current checkpoint trains `C-Branch` via MIL BCE; `A-Branch` starts at frozen SigLIP 2 via the small residual gate). Adding MIL-Align contrastive loss is planned for the next iteration if needed after the C1 test evaluation.
4. **2 train videos** (`Normal_Videos563_x264`, `Normal_Videos564_x264`) can be re-extracted in ~30s when GPU is next idle if full `1,610/1,610` parity is desired.

---

## 4. Published Artifacts (GitHub Release)

The `SigLIP 2-SO400M` 2 fps embedding caches and trained Temporal MIL checkpoint are published as a GitHub Release (`cache-siglip2-so400m-v1`) rather than committed to git:
- `temporal_mil_so400m.pt` (`33 MB`) — best `val_tune` Temporal MIL checkpoint (`val_video_auc=0.9911`)
- `siglip2-so400m-ucf-train-fps2.tar.gz` — `1,608` UCF-Crime train `.npy` embeddings (`fp16`, 2 fps, 1152-dim)
- `siglip2-so400m-datastec-fps2.tar.gz` — `547` `Data_stec` `.npy` embeddings (`fp16`, 2 fps, 1152-dim)
