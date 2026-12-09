# Detailed Next-Steps Execution Plan (Post Phase 0–2)

**Date:** 2026-12-09  
**Baseline Report:** `notes/2026-12-09-phase0-2-training-report.md`  
**Master Architecture:** `notes/2026-12-07-plan-above-080-auc.md`  
**Target:** Locked UCF-Crime 290-video frame-level micro-AUC **> 0.80** (stretch **0.85–0.88+**) + live Multimodal RAG / GraphRAG SOP output + S-TEC E-S-O-A-C domain transfer (`Data_stec`).

---

## Priority 1 — Locked `C1` Evaluation on UCF-Crime Test (290 Videos)

**Goal:** Measure our first true frame-level micro-AUC (+ video-level 95% bootstrap CI) for `checkpoints/temporal_mil_so400m.pt` on the 290 frozen test videos, and compare directly against baseline `A4c` (**73.00** [64.45, 81.15]).

1. **Sync UCF-Crime Test Videos to GB10:**
   - Upload or download the 290 test `.mp4` files into `~/vlm-anomalies-detection-v2/datasets/ucf_crime/test/` matching `manifests/ucf_test.csv`.
   - Verify with `python scripts/precompute_embeddings.py --manifest manifests/ucf_test.csv --model google/siglip2-so400m-patch14-384 --fps 2 --dry-run`.
2. **Extract `SigLIP 2-SO400M` (2 fps) Test Embeddings (GB10, ~25–35 min):**
   - Wait for a fresh `go` reading in `notes/gb10-gate.md` (GPU util `< 10%` for 10 min).
   - Run:
     ```bash
     python scripts/precompute_embeddings.py \
       --manifest manifests/ucf_test.csv \
       --model google/siglip2-so400m-patch14-384 \
       --fps 2 --dtype bfloat16 --batch-size 64
     ```
   - Also re-extract the 2 missing train videos (`Normal_Videos563_x264`, `Normal_Videos564_x264`) by re-running `--manifest manifests/ucf_train.csv` (resumable, ~30s).
   - Upload `siglip2-so400m-ucf-test-fps2.tar.gz` to the GitHub Release.
3. **Implement `scripts/eval_temporal_mil.py`:**
   - Load `checkpoints/temporal_mil_so400m.pt` and score every test video at 2 fps (sliding window or full sequence with `debias_beta=0.5`).
   - Upsample 2 fps snippet scores to 30 fps frame-level scores using `vad/temporal/ops.py` alignment + optional temporal smoothing (EMA / median / temporal graph denoising).
   - Compute exact **micro frame-level AUC + video-level 95% bootstrap CI**, **FA/hour**, and **Incident Recall** using `vad/eval/metrics.py` and `vad/datasets/ucf_crime.py::load_annotations` (respecting inclusive `[start, end]` → `[start/30, (end+1)/30)`).
   - **Exit Gate:** `C1` micro frame-level AUC **≥ 0.82** (if `< 0.82`, add multi-scale snippet pooling + MIL-Align text contrastive loss on `A-Branch` and re-tune on `val_tune` only).

---

## Priority 2 — Phase 2.2: Clean Anomaly-Mined Multimodal RAG Index (FAISS)

**Goal:** Build the `Embedding Store` from `train_kb` **only** (verified by `scripts/check_leakage.py`) so retrieval acts as both an anomaly discriminator (`S_rag`) and a historical precedent retriever (*"Event nào trong quá khứ"*).

1. **Mine Pure Anomaly Key-Snippets (`scripts/mine_rag_kb.py`):**
   - Run `checkpoints/temporal_mil_so400m.pt` over the ~680 anomalous videos in `manifests/ucf_train_kb.csv`.
   - Extract the **top-2 to top-3 peak temporal windows** (4–10s each, non-overlapping) per anomalous video → **~1,600–2,000 clean anomaly key-snippets** (eliminating the 75–85% normal-frame pollution that broke earlier LoRA RAFT).
   - Save metadata JSONL (`past_event_id`, `video_id`, `class_label`, `t_start`, `t_end`, `mil_score`, `vis_emb_idx`).
2. **Mine Diverse & Hard-Normal Prototypes:**
   - Run K-Means (`faiss.Kmeans`, `k=4096`) over all normal snippets from the ~680 normal videos in `train_kb`.
   - Explicitly add the top-1,000 **hard-normal snippets** (normal frames with highest `TemporalMILModel` or zero-shot anomaly score) to eliminate camera-shift false alarms.
3. **Caption Mined Key-Snippets with `Qwen3-VL-8B-Instruct` (GB10, ~15–20 min):**
   - Generate a factual 1–2 sentence English + Vietnamese description for each of the ~1,800 mined anomaly clips and encode `[class_label + caption]` with `SigLIP 2-SO400M` text encoder (`abnormal_txt_index`).
4. **Build FAISS Indexes (`vad/rag/store.py`):**
   - `abnormal_vis.faiss`, `abnormal_txt.faiss`, `normal_vis.faiss` (`IndexFlatIP` on L2-normalized vectors).
   - Implement contrastive RAG scorer:
     $$S_{\text{rag}}(t) = \text{TopKMean}_{k=5}(\text{sim}(q_t, \mathcal{D}_{\text{abn}})) - \alpha \cdot \text{TopKMean}_{k=5}(\text{sim}(q_t, \mathcal{D}_{\text{norm}}))$$
   - Tune $\alpha$ and fusion weight $(w_1, w_2)$ for `C2` (`S_temp + S_rag`) strictly on `val_tune`.
   - **Exit Gate:** `C2` beats `C1` on `val_tune` and achieves **≥ 0.85** micro AUC on `ucf_test`.

---

## Priority 3 — Phase 3 & 6.1: True GraphRAG + S-TEC E-S-O-A-C Knowledge Graph

**Goal:** Replace the static YAML alert lookup in `vad/graph/policy.py` with an active **2-hop GraphRAG engine** (`vad/graph/graphrag.py`) that answers *"Event nào trong quá khứ và các xử lý là gì"* and grounds the VLM.

1. **Graph Schema (`vad/graph/graphrag.py`, NetworkX `MultiDiGraph`):**
   - Nodes: `EventType` (13 UCF-Crime + S-TEC commercial classes), `PastEvent` (~1,800 mined UCF-Crime incidents + ~470 translated S-TEC NAVI cases from `data/STEC_NAVI_ESOAC_EN.xlsx`), `VisualCue` (~60–80 atomic indicators), `HandlingProcedure` (bilingual VI/EN step-by-step SOPs), `Context` (`Zone`, `TimeBand`, S-TEC security tier).
   - Edges: `INSTANCE_OF`, `SIMILAR_TO`, `HAS_CUE`, `CONFUSED_WITH` (explicit differentiators like `Shoplifting ↔ Normal_Shopping`), `ESCALATES_TO`, `HANDLED_BY`.
2. **S-TEC 100-Point Risk Score Rubric (`configs/graphrag_sop.yaml`):**
   - Implement deterministic E-S-O-A-C scoring (`Environment` 20 + `Space` 20 + `Object` 30 + `Action` 30 = 100 pts) mapping directly to `Yellow` / `Orange` / `Red Alert` SOPs.
3. **2-Hop Context Packet Builder:**
   - Given Top-5 retrieved `PastEvent` nodes from FAISS, traverse 2 hops to emit a compact JSON/text prompt packet (precedent captions + discriminative checklist + escalation warnings + context-matched SOP).
4. **Unit Tests (`tests/vad_suite/test_graphrag.py`):**
   - Verify 100% SOP coverage, zero test-split IDs in `PastEvent` nodes, and deterministic 2-hop traversal on CPU.

---

## Priority 4 — Phase 4: Continuous Soft VLM Verification (`Qwen3-VL-8B`) & Calibrated Fusion (`C3`)

**Goal:** Ensure Tier-2 VLM **improves** AUC instead of subtracting `-5.10` like binary hard-gating `A6`.

1. **Dense Peak-Centered Clip Sampling (`vad/verify/qwen3_soft.py`):**
   - Sample 8–12s peak-centered clips at 1–2 fps (8–16 frames per clip) rather than sparse frames across 300s windows.
   - For long candidate windows (`> 20s`), slide 12s sub-windows and score each continuously.
2. **Continuous Soft Logit Scoring:**
   - Ground `Qwen/Qwen3-VL-8B-Instruct` (`bf16` or 8-bit on GB10) with the GraphRAG 2-hop context packet and compute first-token softmax probability $p_{\text{VLM}} = P(\text{"Yes"}) / (P(\text{"Yes"}) + P(\text{"No"}))$.
   - For confirmed alerts above operating threshold $\tau$, generate structured JSON with `matched_past_events`, `visual_cues_confirmed`, `handling_plan`, and optional `esoac` block.
3. **Calibrated Continuous Fusion (`val_tune` ONLY):**
   - Fit $(w_1, w_2, w_3)$ on `val_tune`: $S_{\text{final}}(t) = w_1 \tilde{S}_{\text{temp}}(t) + w_2 \tilde{S}_{\text{rag}}(t) + w_3 \tilde{S}_{\text{vlm}}(t)$.
   - Outside VLM-evaluated windows, smoothly decay $\tilde{S}_{\text{vlm}}$ to a prior (never hard-zero Tier-1 scores).
   - **Exit Gate:** Soft fusion $\Delta\text{AUC} \ge 0$ on `val_tune`, locked **C3** headline AUC **> 0.80** (target **0.86–0.89+**) with lower FA/hour than `C1`/`C2`.

---

## Priority 5 — Phase 5 & 6.3: `Data_stec` Track 3 Adaptation + Dashboard & Live Stream Demo

1. **`Data_stec` Track 3 Evaluation (`scripts/eval_datastec.py`):**
   - Map the `Data_stec` folders (547 embedded videos + `Crowd`/`Luggage` image sets + zipped folders if unpacked) to S-TEC E-S-O-A-C incident categories.
   - Evaluate `temporal_mil_so400m.pt` + S-TEC GraphRAG zero-shot on `Data_stec`, and optionally fine-tune a lightweight `Data_stec` multi-class head on top of the cached `SigLIP 2-SO400M` embeddings (trains in < 2 min on CPU/GPU).
2. **Live Stream & Image Mode (`vad/io/stream.py`):**
   - Sliding ring buffer with online running-median scene debiasing (`beta=0.5`) and real-time `SigLIP 2 + TemporalMIL + FAISS` inference, triggering `Qwen3-VL-8B + GraphRAG` only above $\tau_{\text{trigger}}$.
3. **Streamlit Dashboard Upgrade (`app/streamlit_app.py`):**
   - Preserve `RunResult` `schema_version=1` compatibility.
   - Add **Past Event Precedents**, **GraphRAG 2-Hop Subgraph**, **Bilingual SOP Checklist**, **S-TEC 100-Point Risk Gauge**, and **"Confirm & Archive to Past Events"** online memory feedback button.
4. **Final Vietnamese Report & Defense Deck (`report/`):**
   - Update tables with locked `B1–B3` (Track 1 Training-Free), `C1–C3` (Track 2 Weakly-Supervised RAG+GraphRAG), and `D1` (Track 3 S-TEC Domain Transfer), backed by `scripts/audit_report_numbers.py`.
