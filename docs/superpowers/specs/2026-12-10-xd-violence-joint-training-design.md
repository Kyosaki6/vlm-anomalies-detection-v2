# XD-Violence Joint Training & Multi-Benchmark Pipeline — Design Document

**Date:** 2026-12-10  
**Status:** Approved (2026-12-10)  
**Target Codebase:** `vlm-anomalies-detection-v2` (`vad/`, `scripts/`, `configs/`, `tests/vad_suite/`)

---

## 1. Intent & Why

Our current headline system achieves **88.64% micro frame-level ROC-AUC** (`[84.07%, 92.22%]`) on UCF-Crime (290 test videos) and **94.14% video-level AUC** on `Data_stec` (547 commercial CCTV videos) using:
- **Tier-1 (`C1` v2):** `TemporalMILModel` trained on frozen `SigLIP 2-SO400M` (2 fps) embeddings with Multi-Scale Top-K MIL BCE + single-label `MIL-Align` (`87.53%` UCF-Crime AUC).
- **Tier-2 (`C2`/`C3` v2):** FAISS Multimodal RAG (`ucf_train_kb` precedents) + 2-hop GraphRAG (`configs/graphrag_sop.yaml`) + residual soft `Qwen3-VL-8B` verification (`88.64%` UCF-Crime AUC).

Adding **XD-Violence** (4,754 videos: 3,954 train, 800 test; ~217 hours across Fighting, Shooting, Riot, Abuse, Car Accident, Explosion, and Normal) aims to **improve accuracy at all levels** — Tier-1 temporal scoring (`C1`), Multimodal RAG precedent retrieval (`C2`), Soft VLM + 2-hop GraphRAG verification (`C3`), and commercial CCTV transfer (`Data_stec` `D1`) — while establishing a second locked public benchmark evaluated with the standard XD-Violence metric (**frame-level micro Average Precision, AP**).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Improve Tier-1 (`C1`) across all datasets:** Train a single `TemporalMILModel` jointly on UCF-Crime `train_kb` + XD-Violence `train_kb` with 50/50 dataset-balanced batches and multi-label `MIL-Align`, targeting:
   - UCF-Crime 290 test: micro frame-level ROC-AUC **≥ 87.53%** (beat `C1` v2; stretch ≥ 88.5%).
   - XD-Violence 800 test: micro frame-level **AP ≥ 80%** (competitive with visual-only weakly-supervised SOTA; publishable alongside VadCLIP 84.51% AP and LAVAD 62.01% AP) + frame-level ROC-AUC.
   - `Data_stec` 547 videos: zero-shot video-level AUC **≥ 94.14%** (no regression on commercial CCTV).
2. **Improve Tier-2 (`C2`/`C3`) across all datasets:** Expand the FAISS RAG KB with clean anomaly key-snippets mined from XD-Violence `train_kb` (source-tagged to avoid movie-frame pollution of CCTV queries), add `Riot` (`B4`) to `EventType` and `configs/graphrag_sop.yaml`, and achieve **C3 ≥ 88.64%** on UCF-Crime and **C3 > C1** on XD-Violence AP.
3. **Zero test-split leakage:** Enforce strict separation of `ucf_test` (290) and `xd_test` (800) from all training, `val_tune`, and RAG KB indexes via automated leakage checks.
4. **Preserve full backward compatibility:** All existing 725+ CPU unit tests, `RunResult` JSON schema v1, and existing UCF-Crime checkpoints/scripts continue to work unchanged.

### Non-Goals
- **No audio modality in this phase:** XD-Violence includes audio tracks, but our production pipeline (CCTV + `SigLIP 2-SO400M` + `Qwen3-VL-8B`) is visual-only. Audio fusion is explicitly deferred to a future phase.
- **No LoRA fine-tuning of `Qwen3-VL-8B`:** Earlier experiments showed residual soft-logit prompting + GraphRAG outperforms LoRA RAFT; Tier-2 stays training-free on `Qwen3-VL-8B`.
- **No dashboard redesign:** Dashboard changes are limited to ensuring `EventType.RIOT` and `source="xd_train_kb"` render cleanly without schema changes.

### Anti-Goals (Failure Modes to Prevent)
- **Movie-domain takeover:** Letting XD-Violence's 3,954 train videos drown out UCF-Crime's ~1,360 `train_kb` videos (3:1 ratio), causing regressions on static-CCTV non-violent classes (`Shoplifting`, `Stealing`, `Burglary`, `Vandalism`, `Data_stec`).
- **Scene-debias mismatch:** Blindly applying static-CCTV `scene_debias(beta=0.5)` to multi-shot movie clips without ablating `beta=0.0` vs `0.5` on `xd_val_tune`.
- **Frame-level bootstrap CI:** Never report CIs resampled over frames; both ROC-AUC and AP CIs must resample over **videos**.
- **Metric mismatch:** Never report only ROC-AUC on XD-Violence; **frame-level micro AP** is the primary benchmark metric (with ROC-AUC reported alongside it).

---

## 3. Constraints

- **Python 3.10 compatible:** `from __future__ import annotations`, no `StrEnum`, read CSV/JSON/text with `utf-8-sig`.
- **CI tests run on CPU without GPU or model downloads:** All new modules (`xd_violence.py`, AP metrics, multi-label `MIL-Align`, balanced sampler, leakage check, RAG source filtering) must have deterministic CPU unit tests in `tests/vad_suite/` using synthetic embeddings/manifests.
- **Compute & GB10 protocol:** Heavy runs (`SigLIP 2-SO400M` 2 fps embedding extraction for 4,754 XD-Violence videos, `TemporalMIL` training, `Qwen3-VL-8B` captioning/eval) run on NVIDIA GB10 (`gx10@aitopatom-d4ac`, 121 GiB unified memory) respecting `notes/gb10-gate.md`.
- **Embedding cache contract:** Uses existing `vad/embed/cache.py` (`cache_path(model_id, video_id, sample_fps, cache_dir)` -> fp16 `.npy`, atomic write). XD-Violence `video_id`s must be sanitized/validated against path traversal (`/` or `..`) and must not collide with UCF-Crime `video_id`s.
- **No silent skipping of missing files in evaluation:** Evaluation scripts raise `EvalInputError` on missing embeddings, NaN/Inf scores, or frame-length mismatches beyond tolerance.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. Domain-Balanced Joint Training + Unified RAG/GraphRAG** | Train one `TemporalMILModel` on UCF `train_kb` + XD `train_kb` (50/50 batch balancing, multi-label `MIL-Align`, dataset-aware `debias_beta`), expand FAISS RAG with source-tagged XD precedents + `Riot` SOPs, optional 5-epoch CCTV fine-tune guardrail. | Largest engineering & GB10 extraction effort (~4,754 videos), but the **only** option that improves accuracy at all levels (`C1`, `C2`, `C3`, `Data_stec`) and yields publishable results on both benchmarks. | **Picked** |
| **B. Standalone XD-Violence Pipeline** | Separate checkpoint & evaluation solely on XD-Violence; UCF-Crime untouched. | Zero regression risk, faster to ship, but 0% accuracy improvement on UCF-Crime or `Data_stec`. | Rejected |
| **C. XD-Violence Pretrain → UCF Fine-Tune** | Warm-start on XD-Violence, fine-tune on UCF-Crime `train_kb`. | Avoids gradient tug-of-war on UCF-Crime, but forgets XD-Violence (no unified model) and does not enrich RAG/GraphRAG. | Rejected |

---

## 5. Technical Design

### 5.1 Dataset Module & Unified Taxonomy (`vad/datasets/xd_violence.py`, `vad/types.py`)

#### XD-Violence Label & Filename Conventions
XD-Violence encodes video-level multi-labels in the filename:
- Normal: `<name>_label_A.mp4`
- Violent (up to 3 codes, `0` = unused slot): `<name>_label_B1-0-0.mp4`, `<name>_label_B2-G-0.mp4`, etc.

Code-to-unified-class mapping:
| XD-Violence Code | XD-Violence Meaning | Unified Class Name (`UNIFIED_CLASSES`) | `EventType` |
|---|---|---|---|
| `A` | Normal | `Normal` | `EventType.NORMAL` |
| `B1` | Fighting | `Fighting` | `EventType.FIGHTING` |
| `B2` | Shooting | `Shooting` | `EventType.SHOOTING` |
| `B4` | Riot | `Riot` | `EventType.RIOT` *(new)* |
| `B5` | Abuse | `Abuse` | `EventType.ABUSE` |
| `B6` | Car Accident | `RoadAccidents` | `EventType.ROAD_ACCIDENT` |
| `G` | Explosion | `Explosion` | `EventType.EXPLOSION` |

Unified 15-class list (`UNIFIED_CLASSES`):
```python
UNIFIED_CLASSES = (
    "Normal", "Abuse", "Arrest", "Arson", "Assault", "Burglary",
    "Explosion", "Fighting", "RoadAccidents", "Robbery", "Shooting",
    "Shoplifting", "Stealing", "Vandalism", "Riot",
)
```
- Add `RIOT = "Riot"` to `EventType` in `vad/types.py` and map `"b4"`, `"riot"`, `"riots"`, `"protestdisturbance"` in `EventType.from_label` (while keeping `Protest_Disturbance` alias compatibility for `Data_stec`).
- `vad/datasets/xd_violence.py` provides:
  - `XDAnnotation(video_id: str, labels: tuple[str, ...], segments: tuple[tuple[int, int], ...])`
  - `parse_xd_filename_labels(video_id: str) -> tuple[str, ...]` (returns `("Normal",)` for `_label_A`, or tuple of mapped unified class names for violent codes; raises `ValueError` on malformed `_label_` suffix).
  - `parse_xd_annotation_line(line: str) -> XDAnnotation | None`: parses `<video_name> <start1> <end1> [<start2> <end2> ...]` (variable number of non-negative frame pairs, inclusive `[start, end]`, 0-indexed). Rejects odd token counts, non-integers, or `end < start`.
  - `load_xd_annotations(path: str | Path) -> dict[str, XDAnnotation]` (reads `utf-8-sig`).
  - `load_xd_gt(annotations: dict[str, XDAnnotation], video_id: str, n_frames: int) -> np.ndarray`: returns `bool[n_frames]` (all `False` if video not in annotations).
- **FPS handling:** XD-Violence videos are predominantly 24 fps (with some 25/30 fps YouTube clips). Manifests must store each video's probed native `fps` and `n_frames` (via `vad/io/video.py::probe_video`), and evaluation upsamples 2 fps snippet scores to each video's exact `n_frames` using `expand_to_frames(scores, sample_fps=2.0, video_fps=row.fps, n_frames=row.n_frames)`.

### 5.2 Frame-Level Average Precision Metric (`vad/eval/metrics.py`)

Add exact micro frame-level Average Precision (area under precision-recall curve, matching `sklearn.metrics.average_precision_score` / standard XD-Violence protocol) plus video-level bootstrap CI:
- `average_precision(scores: Sequence[float], labels: Sequence[bool]) -> float`: handles ties deterministically (grouping equal scores, computing precision at each unique threshold, summing $\Delta\text{recall} \times \text{precision}$), returns `NaN` if `n_pos == 0`.
- `fast_frame_level_ap(scores_per_video, labels_per_video) -> float`: numpy-vectorized implementation using the same `_concat_checked` + sorted-unique-score grouping as `fast_frame_level_auc` (fast for >2M frames).
- `fast_video_bootstrap_ap_ci(scores_per_video, labels_per_video, n_bootstraps=1000, ci=0.95, seed=42) -> tuple[float, float]`: resamples **videos** with replacement using the same group-weight pattern as `fast_video_bootstrap_auc_ci`.

### 5.3 Manifests, Splits, and Anti-Leakage Gate (`scripts/prepare_xd_manifest.py`, `scripts/check_leakage.py`)

- `scripts/prepare_xd_manifest.py`:
  - Scans XD-Violence train and test video directories, probes `n_frames` and `fps` (with `--dry-run` support), validates `video_id` safety (no path separators), parses multi-labels from filenames, and writes:
    - `manifests/xd_train.csv` (3,954 videos, `dataset="xd_violence"`, `split="train"`, extra column `labels` e.g. `Fighting|Shooting` or `Normal`)
    - `manifests/xd_test.csv` (800 videos, `dataset="xd_violence"`, `split="test"`)
  - Also supports optional `--download-guide` / validation check against official `annotations.txt` (verifies every annotated test video exists in `xd_test.csv`).
- Extend `scripts/check_leakage.py`:
  - Support `--dataset {ucf_crime,xd_violence}` (or auto-detect from `dataset` column) so `_class_from_row` stratifies XD-Violence by its primary label (`Normal`, `Fighting`, `Shooting`, `Riot`, `Abuse`, `RoadAccidents`, `Explosion`) when splitting `xd_train.csv` → `manifests/xd_train_kb.csv` (~85%, ~3,360 videos) and `manifests/xd_val_tune.csv` (~15%, ~594 videos).
  - Add `--check-all` mode that verifies **zero overlap** across all UCF and XD splits simultaneously (`ucf_test`, `xd_test`, `ucf_train_kb`, `xd_train_kb`, `ucf_val_tune`, `xd_val_tune`).

### 5.4 Embedding Extraction on GB10

- Reuse `scripts/precompute_embeddings.py` with `google/siglip2-so400m-patch14-384`, `--fps 2`, `--dtype bfloat16`, `--batch-size 64` on `manifests/xd_train.csv` and `manifests/xd_test.csv`.
- Resumable by cache file existence (`has_cached`), shardable via `--shard i/N`, and verified by a completeness check before training.
- Note: 4,754 videos (~217 hours) at 2 fps ≈ 1.56M frames → ~3.6 GB of fp16 `.npy` cache (1152-dim × 2 bytes) — fits comfortably on GB10 storage and RAM.

### 5.5 Tier-1 Joint Training (`vad/models/temporal_mil.py`, `scripts/train_temporal_mil.py`)

#### Multi-Label `MIL-Align` Loss (`vad/models/temporal_mil.py`)
Current `mil_align_text_loss` assumes 1 integer class index per video (`F.cross_entropy`). XD-Violence videos have 1–3 active classes simultaneously.
- Add `multilabel_mil_align_text_loss(logits, aligned, class_multihot, text_embs, mask=None, top_k_frac=0.125, temperature=0.07) -> torch.Tensor`:
  - `class_multihot`: `(B, C)` float tensor in `{0.0, 1.0}` over `UNIFIED_CLASSES` (15 classes). Rows with `sum == 0` are skipped.
  - Pools top-K `aligned` embeddings per video (L2-normalized), computes scaled cosine similarities `sim = (vid_embs @ text_embs.T) / temperature`.
  - Uses **multi-positive softmax cross-entropy** (normalized target distribution `target = class_multihot / class_multihot.sum(dim=-1, keepdim=True)` with `-(target * F.log_softmax(sim, dim=-1)).sum(dim=-1).mean()`).
  - Mathematical property: **reduces identically to standard `F.cross_entropy`** for single-label UCF-Crime videos while cleanly supervising multi-label XD-Violence videos (e.g. `Fighting` + `Shooting` each receive 0.5 target mass).
  - Keep original `mil_align_text_loss` intact for backward compatibility with existing tests.

#### Domain-Balanced Joint Training (`scripts/train_temporal_mil.py`)
- Accept multiple training manifests (`--train-manifest` accepts comma-separated paths or repeated flags, defaulting to `manifests/ucf_train_kb.csv` for backward compatibility).
- **50/50 Dataset-Balanced Sampling (`--balance-datasets`):** When ≥ 2 datasets are loaded, use `WeightedRandomSampler` assigning each sample weight `1 / (num_datasets * count_in_dataset)` so every epoch draws ~50% UCF-Crime and ~50% XD-Violence videos (preventing 3:1 movie dominance).
- **Dataset-Aware Scene Debiasing:** Accept `--debias-beta` (default `0.5` for CCTV: `ucf_crime`, `datastec`) and `--xd-debias-beta` (default `0.0` for `xd_violence`, with an explicit ablation of `0.0` vs `0.5` on `xd_val_tune`). Store `debias_beta_by_dataset` in the checkpoint `config` dict so evaluation scripts automatically apply the matching debias setting per dataset.
- **Domain-Neutral Text Prompts for `MIL-Align`:** Update class prompts from `"a CCTV surveillance video showing ..."` to `"a video showing <class> incident"` (and `"a normal everyday scene with no violent or anomalous incident"` for `Normal`) so both CCTV and XD-Violence clips align cleanly in SigLIP 2 text space.
- **Dual-Validation Checkpoint Selection:** Support `--val-manifest` (primary, e.g. `ucf_val_tune.csv`) plus optional `--extra-val-manifest` (e.g. `xd_val_tune.csv`). Log both `ucf_val_auc` and `xd_val_ap` every epoch; select best checkpoint by `0.5 * ucf_val_auc + 0.5 * xd_val_ap` when both are provided (and pure `val_auc` when only one is provided).
- **Optional Stage-2 CCTV Guardrail (`--init-checkpoint`):** *(Design call)* Add `--init-checkpoint <path>` + `--dataset-weights` (e.g. `0.8,0.2`) to load weights from a joint checkpoint and run a short low-LR (`2e-5`, 5 epochs) **80/20 UCF/XD mixed-replay fine-tune** if `ucf_val_tune` shows any regression relative to `C1` v2. Using 80/20 replay instead of 100% CCTV prevents catastrophic forgetting on XD-Violence while keeping a **single unified checkpoint** for all three benchmarks.

### 5.6 Tier-2 Unified RAG + GraphRAG + Multi-Benchmark Eval

1. **Multi-Dataset RAG Mining (`scripts/mine_rag_kb.py`):**
   - Accept multiple `--train-kb` manifests and `--test-manifest` paths (checking zero leakage against **all** test manifests).
   - Tag each mined `PastEventRecord` with `source="ucf_train_kb"` or `source="xd_train_kb"` and infer multi-label primary class from `vad/datasets/xd_violence.py` when `dataset == "xd_violence"`.
   - Cap mined XD-Violence key-snippets (`max_peaks_per_video=2`, ~4,000 clips) and cluster normal prototypes **per dataset** (`n_normal_clusters=4096` per dataset + `750` hard normals per dataset), storing a parallel `normal_sources.json` list alongside `normal_vis.faiss` (backward-compatible: legacy indexes without `normal_sources.json` default to `"ucf_train_kb"`).
2. **Domain-Aware Retrieval in `vad/rag/store.py`:** *(Design call)*
   - Add optional `allowed_sources: Sequence[str] | None = None` filter to both `score_contrastive` (filtering **both** `abnormal_vis` and `normal_vis` via `normal_sources`) and `retrieve_precedents`, enabling a mathematically clean **unified vs same-domain** ablation on `val_tune`.
3. **Dataset-Conditional VLM Prompts (`vad/verify/qwen3_soft.py`, `scripts/caption_rag_kb.py`):** *(Design call)*
   - Add `prompt_domain: str = "cctv"` (`"cctv"` | `"general"`). Default `"cctv"` preserves exact existing wording (`"these CCTV frames"`) so UCF-Crime / `Data_stec` verdict caches and the locked 88.64% baseline remain 100% intact. `"general"` replaces `"CCTV frames"` with `"video frames"` for XD-Violence captioning and `C3` scoring so `Qwen3-VL-8B` does not penalize movie/YouTube camera cuts.
4. **GraphRAG SOP Coverage (`configs/graphrag_sop.yaml`):**
   - Add `Riot` entry under `events:` with visual cues (crowd clashes, projectiles, property destruction, barricade/smoke), `confused_with` checks (`Peaceful_Crowd_Gathering`, `Sports_Celebration`), escalation edges (`Riot + Arson`, `Riot + Assault`), and bilingual EN/VI handling SOPs + E-S-O-A-C mapping.
5. **Unified Evaluation & Fusion Tuning Protocol (`scripts/eval_temporal_mil.py`, `scripts/eval_c2_rag.py`, `scripts/eval_c3_soft_vlm.py`):** *(Design call)*
   - Extend `scripts/eval_temporal_mil.py` with `--dataset {ucf_crime,xd_violence}` (default `ucf_crime`): loads annotations via `load_annotations` (UCF) or `load_xd_annotations` (XD), and computes **both** micro frame-level **ROC-AUC** (95% video bootstrap CI) and micro frame-level **AP** (95% video bootstrap CI), plus FA/hour, incident recall, and window precision.
   - **C2 tuning (CPU/FAISS, fast):** Tune `(alpha, w1, w2, allowed_sources)` on `ucf_val_tune` and `xd_val_tune` via video-level top-K AUC/AP; lock one shared config unless per-dataset `allowed_sources` beats unified by > 0.5 pts on `val_tune`.
   - **C3 fusion (avoids ~844 extra VLM `val_tune` runs on GB10):** Keep the locked `C3` v2 residual soft-logit fusion hyperparameters (`vlm_temp=3.0`, `w3=0.15`, proximity-gated residual) shared across both datasets; choose only `trigger_threshold` from Tier-1 scores on `val_tune` to keep VLM clip budget bounded (~1,500–2,000 clips per test set).
   - Extend `scripts/eval_c2_rag.py` and `scripts/eval_c3_soft_vlm.py` with `--dataset {ucf_crime,xd_violence}` and `--prompt-domain {cctv,general}`, and re-run `scripts/eval_datastec.py` with the joint `TemporalMIL` checkpoint to verify `Data_stec` zero-shot AUC and multi-class `D1` Macro-F1.

---

## 6. Execution Phases & Exit Gates (GB10 + Local)

| Phase | Deliverable | Exit Gate |
|---|---|---|
| **P0 — Core Library & Tests (CPU)** | `xd_violence.py`, `EventType.RIOT`, AP metrics + bootstrap CI, multi-label `MIL-Align`, `graphrag_sop.yaml` `Riot` SOP, balanced sampler & multi-manifest support. | `python -m pytest -q` passes 100% (all existing + new CPU tests). |
| **P1 — XD-Violence Data & Embeddings (GB10)** | Download/verify XD-Violence (3,954 train + 800 test + `annotations.txt`), generate manifests + `xd_train_kb` / `xd_val_tune`, run `check_leakage.py --check-all`, extract `SigLIP 2-SO400M` 2 fps cache. | 0 leakage across all 6 manifests; 100% readable videos cached. |
| **P2 — Tier-1 Joint Training & Ablation (GB10)** | Train `temporal_mil_joint_so400m.pt` (50/50 balanced, multi-scale MIL + multi-label `MIL-Align`); ablate `xd_debias_beta ∈ {0.0, 0.5}` on `xd_val_tune`; run optional 5-epoch CCTV fine-tune if `ucf_val_tune` dips. | Locked `C1_joint` beats `87.53%` UCF AUC, achieves ≥ `80%` XD AP, and ≥ `94.14%` `Data_stec` AUC. |
| **P3 — Tier-2 Unified RAG & Soft VLM (GB10)** | Mine unified RAG KB (`ucf_train_kb` + `xd_train_kb`), caption mined XD clips with `Qwen3-VL-8B`, tune `C2`/`C3` fusion weights on `val_tune`, evaluate locked `C2` & `C3` on UCF-Crime (290) and XD-Violence (800). | Locked `C3_joint` beats `88.64%` UCF AUC and improves over `C1_joint` on XD-Violence AP. |

---

## 7. What's Left to the Builder

- Exact CLI flag naming ergonomics where not pinned above (while preserving all existing CLI flags for backward compatibility).
- Choice of `WeightedRandomSampler` vs custom two-stream batch iterator for 50/50 dataset balancing (provided every epoch samples ~50/50 and is deterministic under `--seed`).
- Exact helper decomposition inside `scripts/prepare_xd_manifest.py` and test fixture generation inside `tests/vad_suite/`.
- Exact GB10 download command / mirror for XD-Violence raw `.mp4` files (depends on whether the user already has XD-Violence on GB10 or pulls from HuggingFace / official Google Drive / Baidu mirrors).
