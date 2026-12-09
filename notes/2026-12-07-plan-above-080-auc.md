# Master Plan: Pushing Multimodal RAG + GraphRAG Video Anomaly Detection Above 0.80 AUC

**Date:** 2026-12-07
**Goal Document:** `notes/research-goal.md`
**Target Benchmark:** UCF-Crime Test Split (290 videos: 150 normal, 140 anomalous), Frame-Level Micro-AUC with Video-Level Bootstrap 95% CI.
**Primary Accuracy Target:** **> 0.80 AUC** (realistic engineering target: **0.84 – 0.88 AUC**).
**Hardware Available:** NVIDIA GB10 (121 GiB unified memory, CUDA 13.0) + team GPUs (RTX 3050 / Colab T4).

---

## 1. Executive Diagnosis — Why Previous Attempts Stalled

Before designing the new architecture, we must be ruthlessly honest about why the previous iterations plateaued at **0.7300 (Tier 1)**, **0.6790 (Tier 2)**, and **0.0632 citation accuracy (LoRA RAFT)**:

| # | Bottleneck in Previous System | Concrete Evidence from Repo | Impact on AUC |
|---|---|---|---|
| **1** | **Static 1-frame SigLIP 2-Base (`86M`, 1 fps)** | `vad/pipeline.py` scores each frame independently. Zero motion or temporal context; subtle actions (`Shoplifting`, `Stealing`, `Assault`) look identical to normal frames in a single still image. | Hard ceiling around ~0.73 |
| **2** | **Centroid Collapse in Text Scoring** | `vad/score/text.py::prompt_centroid()` averages all abnormal prompts into **one single vector**. Arson, car crashes, fighting, and shoplifting point in completely different directions in embedding space — averaging them destroys discriminative power. | Loses ~3–5% AUC |
| **3** | **Camera-Background Dominance in Retrieval** | `A5/A5c` normal memory (`1 - max cosine` vs 60 `calib_normal` videos) **hurt** AUC. Why? ~80% of a CCTV frame's SigLIP vector encodes the static camera background/lighting, not the foreground action. Unseen normal cameras look "far" from the 60-video bank. | Hurt AUC; caused 85/124 FAs on 2 normal videos |
| **4** | **Weak-Label Pollution in Train Retrieval** | UCF-Crime train (810 anomalous videos) has only video-level labels; ~75–85% of frames in an anomalous video are actually *normal*. Indexing raw video averages or random frames pollutes the RAG vector store with normal frames labeled as crimes. | Destroyed LoRA RAFT (100% abstain) |
| **5** | **Binary Hard-Gating in Tier 2 (`A6`)** | `A6` only ran VLM on 307 thresholded windows (missing 48.1% of incidents), sampled ~1 frame per 7.5s, suffered type-verdict contradictions (15/22 lost TPs), and hard-zeroed rejected windows — destroying ROC ranking. | **-5.10 AUC** (73.00 → 67.90) |
| **6** | **Static Policy Table, Not True GraphRAG** | `vad/graph/policy.py` is a post-hoc YAML lookup table. It never feeds event cues, past precedents, or causal relationships *back into* the RAG/VLM reasoning loop. | Missed the core research diagram |

---

## 2. Core Architectural Redesign (100% Faithful to the Research Diagram)

We do **not** need to be shackled to the old frozen Tier-1 (`A4c`) or the failed LoRA RAFT recipe. The new system is designed cleanly around the 4 blocks of the target diagram:

```mermaid
flowchart TB
    subgraph OFFLINE["1. Offline Knowledge Base Construction (UCF-Crime Train 1,610 Videos ONLY)"]
        D1["Train Videos + Class Labels + VLM Captions"] --> S1["SigLIP 2-SO400M (2 fps)\n+ Scene-Debiased Temporal Snippets"]
        S1 --> M1["Weakly-Supervised Temporal MIL Scorer\n(Mines PURE Anomaly Key-Snippets\n+ Clean Normal Prototypes)"]
        M1 --> VDB["Multimodal Embedding Store (FAISS)\n• Abnormal Event Prototypes (Image+Text)\n• Diverse Hard-Normal Prototypes"]
        KB["Event Taxonomy + Historical Cases\n+ Visual Cues + Handling SOPs"] --> KG["GraphRAG Knowledge Graph\n(Event ↔ PastIncident ↔ Cue ↔ SOP)"]
        VDB -. "links PastIncident nodes" .-> KG
    end

    subgraph ONLINE["2. Online / Test Query Pipeline (290 Test Videos or Live Stream)"]
        IN["Image / Stream Video\n(Sliding Buffer, 2 fps)"] --> S2["SigLIP 2-SO400M → Query\n+ Online Scene Debiasing"]
        S2 --> T1["Branch A: Temporal Snippet Scorer\n(Continuous Score S_temp)"]
        S2 --> R1["Branch B: Multimodal RAG Retrieval\n(Contrastive k-NN Score S_rag\n+ Top-K Past Events)"]
        VDB --> R1
        R1 --> GR["Branch C: GraphRAG 2-Hop Expansion\n(Discriminative Cues + Escalations + SOPs)"]
        KG --> GR
        T1 & R1 & GR --> VLM["Branch D: GraphRAG-Grounded VLM\n(Qwen3-VL-8B Zero-Shot, Dense 8–16 Frames)\n→ Continuous Soft Score S_vlm\n→ Matched Past Event + SOP JSON"]
        VLM --> FUSE["Calibrated Continuous Score Fusion\nS_final = w1·S_temp + w2·S_rag + w3·S_vlm"]
        FUSE --> OUT["Output: Anomaly Curve (>0.80 AUC)\n+ Matched Past Event + Handling SOP"]
    end
```

### Why This Architecture Breaks 0.80 AUC (and Targets 0.85+)

Every single piece reinforces the others:
1. **Stronger Visual-Language Backbone + Motion + Scene Debiasing** fixes the representation bottleneck (+4–6% AUC).
2. **Anomaly-Focused Indexing via Lightweight Temporal MIL** solves weak-label pollution in the RAG database AND gives a powerhouse continuous temporal scorer (+8–12% AUC).
3. **Contrastive Multimodal RAG + GraphRAG Cues** turns the RAG store into an active anomaly discriminator AND answers *"Event nào trong quá khứ và các xử lý là gì"*.
4. **Soft VLM Score Calibration (replacing binary gating)** guarantees Tier-2 VLM **adds** AUC instead of subtracting -5.10%.

---

## 3. Detailed Component-by-Component Engineering Plan

### Phase 0: Data Hygiene, Splits & Anti-Leakage Contract (Day 1)

**Rule (Non-Negotiable):** The **290 UCF-Crime test videos** (`manifests/ucf_test.csv`) are **EVAL-ONLY**. Never train, index, calibrate thresholds, or tune fusion weights on them.

1. **Create a Clean Internal Validation Split from Train (1,610 videos):**
   - Split the 1,610 train videos into:
     - `train_kb` (~1,360 videos: ~680 normal + ~680 anomalous) — used for Temporal MIL training and populating the Multimodal RAG Embedding Store.
     - `val_tune` (~250 videos: ~120 normal + ~130 anomalous, stratified by the 13 classes — or reuse the existing disjoint 161-video `notes/holdout.md` split!) — used for hyperparameter tuning, fusion weights $(w_1, w_2, w_3)$, and threshold $\tau$ calibration.
   - Keep `manifests/ucf_calib_normal.csv` (60 normal videos) for backwards-compatible comparison with A4c.
2. **Automated Leakage Gate (`scripts/check_leakage.py`):**
   - Hard-fails any build if a single `video_id` from `manifests/ucf_test.csv` appears in `train_kb`, `val_tune`, the FAISS RAG index, or the GraphRAG `PastIncident` nodes.
3. **Honest Reporting Framing:**
   - Clearly label two evaluation tracks in the paper/defense:
     - **Track 1 — Training-Free / Pure Multimodal RAG + GraphRAG** (no gradient updates on UCF-Crime; only retrieval/prompting/denoising). Target: **0.80 – 0.83 AUC**.
     - **Track 2 — Weakly-Supervised Multimodal RAG + GraphRAG** (uses video-level labels of UCF-Crime train 1,610 to train the lightweight SigLIP 2 temporal adapter + mine clean RAG prototypes). Target: **0.85 – 0.88+ AUC**.
   - Both tracks sit cleanly next to the frozen submitted baseline (**0.7300 Tier 1 / 0.6790 Tier 2**).

---

### Phase 1: Upgraded SigLIP 2 Backbone, Temporal Snippets & Scene Debiasing (Days 2–3)

#### 1.1 Upgrade Encoder: `google/siglip2-so400m-patch14-384`
- Replace `siglip2-base-patch16-384` (86M params, 768-dim) with **`google/siglip2-so400m-patch14-384`** (400M params, 1152-dim).
  - *Why:* Patch size 14 at 384px gives **729 visual tokens** vs 576, and SO400M is dramatically better at small objects (knives, guns, hands grabbing goods, distant flames) and low-light CCTV.
  - *Compute on GB10:* 1,610 train + 290 test videos at **2 fps** (~400k–500k frames total) encodes in ~1.5–2.5 hours in `bf16`/`fp16` with `batch_size=64` on GB10 (121 GiB unified memory). Cache as `fp16` `.npy` using the existing `vad/embed/cache.py` atomic format!
  - *(Note: Verify `vad/embed/siglip.py` supports `bfloat16` on GB10 and uses the model's real `logit_scale` and `logit_bias` rather than hardcoded 100.0.)*

#### 1.2 Multi-Scale Temporal Snippet Representation (Fixing Static Frame Blindness)
Instead of scoring isolated frames $e_t \in \mathbb{R}^D$, construct a **snippet representation** at each timestamp $t$ over a local window $W$ (e.g., $W = 4\text{s}$ = 8 frames at 2 fps):
- **Appearance component:** $\bar{e}_t = \text{L2Norm}(\text{mean}(e_{t-W/2 : t+W/2}))$
- **Motion / Change component:** $\Delta e_t = e_{t+k} - e_{t-k}$ (captures sudden state transitions: person falling, explosion flash, car impact, running away)
- **Scene-Debiased Residual (Creative CCTV Trick!):**
  $$e^{\text{action}}_t = \text{L2Norm}\!\left(e_t - \beta \cdot \text{median}_{s \in \text{buffer}}(e_s)\right), \quad \beta \in [0.4, 0.7]$$
  - *Why this is huge:* In fixed-camera CCTV, the static background dominates cosine similarity. Subtracting a fraction $\beta$ of the video's running median embedding removes the static background ("empty street at night") and isolates **what changed / what action is occurring**!
  - Works identically offline (video median) and in live streaming (causal rolling median over the last 60–120 seconds).

#### 1.3 Multi-Prompt Non-Collapsing Scoring (Replacing `prompt_centroid`)
- Replace `prompt_centroid()` averaging with **LogSumExp (soft-max) over fine-grained atomic visual cues** (e.g., 25–40 diverse generic anomaly visual cues vs 15 diverse normal cues):
  $$s_{\text{text}}(t) = \frac{1}{\gamma} \log \sum_{i=1}^{M_a} \exp(\gamma \, e_t^\top a_i) - \frac{1}{\gamma} \log \sum_{j=1}^{M_n} \exp(\gamma \, e_t^\top n_j)$$
  - *Why:* If a frame shows *fire*, its similarity to the fire cue spikes without being diluted by averaging with *fighting* and *shoplifting* prompts!

---

### Phase 2: Weakly-Supervised Temporal Scorer + Clean Multimodal RAG Index (Days 4–6)

This is the **single biggest AUC leap** (typically **+10 to +14% AUC** on UCF-Crime) AND the key to making the RAG database clean and accurate.

#### 2.1 Lightweight Temporal MIL + Text-Aligned Head (VadCLIP / UR-DMU Inspired)
On top of **frozen SigLIP 2-SO400M snippet embeddings** (so SigLIP 2 itself is never corrupted and remains a universal query encoder!), train a lightweight temporal module (~2–4M parameters, **trains in ~10 minutes on GB10**):
- **Architecture:**
  1. **Local-Global Temporal Encoder:** 2-layer Local-Global Temporal Attention (LGT-Adapter / Multi-Scale Dilated 1D Conv + Temporal Self-Attention) over snippet sequences $(T, 1152)$.
  2. **Dual Branch (VadCLIP-style):**
     - **Binary Anomaly Branch (C-Branch):** Predicts frame/snippet anomaly score $s_t \in [0, 1]$ trained with **Top-$K$ Multiple Instance Learning (MIL) Binary Cross-Entropy** + **Temporal Smoothness Loss** + **Sparsity Loss** (using only video-level normal/abnormal labels from the 1,360 `train_kb` videos).
     - **Fine-Grained Event Alignment Branch (A-Branch):** Projects temporal visual features into SigLIP 2's text space and aligns them with the 13 event-class text embeddings + normal text embedding via **MIL-Align Contrastive Loss** (using video-level class labels from `train_kb`).
  - *Why this fits the diagram 100%:* The A-Branch outputs **temporally enriched SigLIP-aligned query embeddings** (`siglip --> Query`) that still live in the exact same vision-language space as SigLIP 2 text & image embeddings!
  - *Expected standalone AUC on UCF-Crime 290:* **0.84 – 0.875 AUC** (published CLIP ViT-B/16 VadCLIP achieves **88.02%**; SigLIP 2-SO400M is an even stronger backbone!).

#### 2.2 Anomaly-Focused Multimodal RAG Index (`Embedding Store`)
Now solve the #1 flaw of naive video RAG (weak-label pollution):
1. **Mine Clean Anomaly Key-Snippets from `train_kb` (810 anomalous videos):**
   - Run the Phase 2.1 Temporal Scorer (or, for Track 1 training-free, the Phase 1.3 LogSumExp + Scene-Debiased scorer) over every anomalous video in `train_kb`.
   - Extract the **top-scoring 2–3 temporal windows** (peak anomaly moments, 4–10s each) per anomalous train video → ~1,600–2,000 **pure, verified anomalous past-event clips**.
   - Generate a **1–2 sentence factual caption** for each mined key-snippet using `Qwen3-VL-8B-Instruct` on GB10 (~15 minutes total for 2,000 clips!).
   - Encode each key-snippet into **both** visual embedding (`e_vis` = temporal-pooled SigLIP 2) and text embedding (`e_txt` = SigLIP 2 of `[class_label + caption]`).
2. **Mine Diverse & Hard-Normal Prototypes from `train_kb` (800 normal videos):**
   - Cluster all normal snippets via **K-Means / FAISS IVF-PQ** (e.g., 4,000–8,000 normal cluster centroids) + explicitly include **hard-normal snippets** (normal frames that scored highest on zero-shot anomaly prompts: crowds, night headlights, store checkouts, construction).
   - *Why:* Covering 800 diverse normal videos + hard negatives eliminates the camera-shift false positives that ruined `A5/A5c`.
3. **Store in FAISS (`IndexFlatIP` on L2-normalized vectors):**
   - Index 1: `abnormal_vis_index` + `abnormal_txt_index` (with metadata: `past_event_id`, `video_id`, `t_start`, `t_end`, `event_type`, `caption`, `confidence`).
   - Index 2: `normal_vis_index` (diverse + hard-normal prototypes).
4. **Contrastive Multimodal RAG Anomaly Score ($S_{\text{rag}}$):**
   For any query snippet $q_t$:
   $$S_{\text{rag}}(t) = \text{TopKMean}_{k=5}\!\big(\text{sim}(q_t, \mathcal{D}_{\text{abn}})\big) - \alpha \cdot \text{TopKMean}_{k=5}\!\big(\text{sim}(q_t, \mathcal{D}_{\text{norm}})\big)$$
   Combine visual-to-visual retrieval and visual-to-text retrieval (late fusion with weight $\lambda$ tuned on `val_tune`).

---

### Phase 3: True GraphRAG for Past Events & Handling Procedures (Days 7–8)

Upgrade `vad/graph/policy.py` and `configs/policy.yaml` into a genuine **Event-Precedent & SOP Knowledge Graph (`vad/graph/graphrag.py`)** that directly implements `Sự kiện 1, 2, 3... → Graph RAG → Event nào trong quá khứ và các xử lý là gì`.

#### 3.1 Graph Schema (NetworkX MultiDiGraph, JSON/YAML-backed, Zero External DB Overhead)
- **Node Types:**
  1. `EventType` (13 UCF-Crime classes + `Normal` + `Unknown`; extensible to S-TEC commercial security classes in Phase 6) — includes Vietnamese & English definitions, legal/safety severity baseline.
  2. `PastEvent` (the ~1,800 mined historical incidents from `train_kb`, plus optional real-world S-TEC NAVI E-S-O-A-C incident records in Phase 6) — stores `incident_id`, `event_type`, `caption`, `visual_summary`, `outcome`, `embedding_idx`.
  3. `VisualCue` (~50–80 atomic visual/behavioral indicators, e.g., `visible_fire_or_smoke`, `forced_door_entry`, `concealing_item`, `weapon_brandished`, `physical_strike`, `vehicle_collision`, `person_knocked_down`).
  4. `HandlingProcedure` (detailed step-by-step SOPs in Vietnamese & English: immediate containment, responder dispatch, evidence preservation, notification chain, safety warnings; aligned with S-TEC `Yellow` / `Orange` / `Red Alert` tiers in Phase 6).
  5. `Context` (`Zone`: `school_gate`, `market`, `highway`, `parking_lot`, `retail_store`; `TimeBand`: `day`, `night`; extensible to S-TEC E-S-O-A-C `Environment` + `Space` security tiers).
- **Edge Types:**
  - `(PastEvent) -[INSTANCE_OF]-> (EventType)`
  - `(PastEvent) -[SIMILAR_TO {weight}]-> (PastEvent)` (k-NN graph in SigLIP 2 space — enables finding *clusters* of analogous past cases!)
  - `(EventType) -[HAS_CUE {discriminative_weight}]-> (VisualCue)`
  - `(EventType) -[CONFUSED_WITH {differentiator}]-> (EventType)` (e.g., `Shoplifting` ↔ `Stealing` ↔ `Normal_Shopping`, `Fighting` ↔ `Assault` ↔ `Arrest` — explicitly tells the VLM *what to check* to distinguish them!)
  - `(EventType) -[ESCALATES_TO / CO_OCCURS_WITH]-> (EventType)` (e.g., `Fighting → Shooting`, `RoadAccidents → Explosion/Arson`)
  - `(EventType, Context) -[HANDLED_BY]-> (HandlingProcedure)`

#### 3.2 How GraphRAG Operates at Inference Time
1. **Entry Point:** Multimodal RAG retrieves the Top-5 `PastEvent` nodes matching query snippet $q_t$.
2. **2-Hop Graph Traversal:**
   - **Hop 1:** Map retrieved `PastEvent`s → candidate `EventType`s + their top `VisualCue`s + `CONFUSED_WITH` differentiators.
   - **Hop 2:** Pull `ESCALATES_TO` risk warnings + context-matched `HandlingProcedure` (SOP) for the camera's `Zone` and `TimeBand`.
3. **Structured GraphRAG Context Packet:** Pass this concise, structured subgraph (past event captions + discriminative checklist + candidate SOPs) directly into the VLM prompt!
   - *Why this is a massive upgrade:* Instead of asking the VLM an open-ended *"Is this abnormal?"*, we give it **retrieved historical precedents + a targeted verification checklist** (*"Retrieved past events suggest Shoplifting or Normal Checkout. Check whether an item is concealed without payment..."*).

---

### Phase 4: Continuous VLM Verification & Calibrated Score Fusion (Days 9–11)

Fix everything that went wrong in `A6` (which dropped AUC by -5.10) and `LoRA RAFT` (which collapsed to 100% abstain).

#### 4.1 No Fragile LoRA — Use Strong Zero-Shot VLM (`Qwen3-VL-8B-Instruct`) with GraphRAG Grounding
- On GB10 (121 GiB), `Qwen/Qwen3-VL-8B-Instruct` runs cleanly in `bf16` or 8-bit with fast inference and zero catastrophic forgetting.
- **Dense, Focused Clip Sampling:**
  - Never feed 4 frames across a 300-second window!
  - Use **short, peak-centered clips (8–12 seconds)** sampled at **1–2 fps (8–16 frames per clip)** so fast actions (`Shooting`, `Explosion`, `Shoplifting`, `Assault`) are clearly visible.
  - For long candidate windows (>20s), evaluate sliding 12s sub-windows and **score each sub-window continuously** (eliminating the `OR-over-11-chunks` false alarm artifact from `Normal_Videos_924[10]`).

#### 4.2 Continuous Soft VLM Scoring (Never Binary Hard-Gating!)
- **Method A (Best for AUC — First-Token Logit Probability):**
  Ask a calibrated verification question grounded in the GraphRAG cues and compute the exact softmax probability of `"Yes"` vs `"No"` from the model's logits:
  $$p_{\text{VLM}} = \frac{\exp(\text{logit}(\text{"Yes"}))}{\exp(\text{logit}(\text{"Yes"})) + \exp(\text{logit}(\text{"No"}))}$$
  *(Or 0–10 expected score $\sum_{k=0}^{10} k \cdot P(\text{token}=k) / 10$.)*
  - *Why this beats binary JSON:* It is smooth, continuous, calibrated, and immune to type-verdict JSON contradictions!
- **Method B (Structured Past-Event & SOP Generation):**
  For confirmed alerts (above operating threshold $\tau$), generate the full structured JSON answering `"Event nào trong quá khứ và các xử lý là gì"`:
  ```json
  {
    "is_anomaly": true,
    "anomaly_score_vlm": 0.88,
    "event_type": "Fighting",
    "matched_past_events": [
      {"past_event_id": "Fighting012_w0", "similarity": 0.84, "reason": "Two people exchanging punches in a parking lot"}
    ],
    "visual_cues_confirmed": ["physical_strike", "aggressive_posture"],
    "caption": "Two individuals engage in a physical fight near parked cars.",
    "handling_plan": {
      "severity": "high",
      "protocol": "P-VIOLENCE",
      "responders": ["security", "police"],
      "steps": [
        "1. Dispatch on-site security immediately to separate parties safely.",
        "2. Monitor live feed for escalation (weapon/crowd gathering -> trigger P-SHOOT).",
        "3. Lock and archive 2-minute pre/post video clip as evidence."
      ],
      "escalation_watch": ["Assault", "Shooting"]
    }
  }
  ```

#### 4.3 Calibrated Multi-Branch Fusion + Temporal Graph Denoising
1. **Per-Video Temporal Graph Denoising (LAVAD-inspired):**
   Construct a temporal affinity matrix $A_{ij} = \exp(-\|t_i - t_j\|/\sigma_t) \cdot \max(0, e_i^\top e_j)$ across snippets in the video and apply 1–2 steps of normalized graph smoothing. This suppresses isolated 1-second spikes while preserving true event boundaries.
2. **Calibrated Continuous Fusion (Fitted on `val_tune` ONLY):**
   $$S_{\text{final}}(t) = w_1 \cdot \tilde{S}_{\text{temp}}(t) + w_2 \cdot \tilde{S}_{\text{rag}}(t) + w_3 \cdot \tilde{S}_{\text{vlm}}(t)$$
   - For frames outside VLM-evaluated candidate windows, $\tilde{S}_{\text{vlm}}(t)$ smoothly decays to a prior rather than hard-zeroing Tier-1 scores (fixing the `-5.10` A6 bug!).
   - Also test **full-video sparse VLM scoring** (e.g., 1 VLM call every 8–10 seconds on `val_tune` / `test` on GB10 — 290 test videos ≈ ~4,000 clips, takes ~2–3 hours on GB10!) to measure the upper bound when VLM sees every part of the video.

---

### Phase 5: Creative Enhancements & "Nice-to-Have" Upgrades That Fit the Goal

1. **Two-Pass Coarse-to-Fine Event Zoom (High Impact for Small Actions like `Shoplifting` / `Shooting`):**
   - On candidate windows, run a lightweight person/motion crop (frame-difference bounding box or YOLO-nano) to feed **both the full CCTV frame AND a zoomed crop of the active region** to SigLIP 2 / Qwen3-VL. In UCF-Crime, many crimes occupy <10% of the frame area!
2. **Dynamic Memory Update (Online Feedback Loop — "Learning from Past Events"):**
   - Add a dashboard button: **"Confirm & Archive to Past Events"**. When a human operator verifies a new incident and its handling outcome, its SigLIP 2 snippet embedding + caption + SOP outcome is appended to the FAISS `Embedding Store` and linked into `GraphRAG`. This makes *"Event nào trong quá khứ"* truly live and growing!
3. **Real-Time Stream Mode (`IMAGE / Stream video`):**
   - Implement `vad/io/stream.py` with a sliding ring buffer (RTSP / webcam / uploaded image or video file), online running-median scene debiasing, and sub-second SigLIP 2 + FAISS retrieval, triggering VLM + GraphRAG only when $S_{\text{temp}} + S_{\text{rag}} > \tau_{\text{trigger}}$.
4. **Upgrade Streamlit Dashboard (`app/streamlit_app.py`):**
   - Keep `RunResult` `schema_version = 1` compatibility (put new fields in `metadata` and `verify` extras).
   - Add a dedicated **"Past Event Precedents & GraphRAG SOP"** panel showing:
     - Top-3 matched historical clips (thumbnails/captions/similarity scores),
     - Interactive GraphRAG subgraph visualization (Event → Visual Cues → Escalations → SOP),
     - Step-by-step Vietnamese/English handling checklist.

---

### Phase 6 (Expansion Improvement): S-TEC NAVI E-S-O-A-C Knowledge Base & `Data_stec` Domain Adaptation

After locking the UCF-Crime >0.80 AUC benchmark (Tracks 1 & 2), expand the system from an academic crime benchmark into a **real-world commercial physical-security deployment** using the **S-TEC NAVI E-S-O-A-C dataset** (translated to English) paired with the **`Data_stec`** visual dataset:

#### 6.1 Real-World GraphRAG Knowledge Base (E-S-O-A-C + 100-Point Risk Score)
- **Ingest Real Historical Precedents:** Load the translated S-TEC NAVI prevention records (`STEC-2011-*` through `STEC-2025-*`) as real `PastEvent` nodes in `vad/graph/graphrag.py`, replacing hand-crafted placeholder precedents with ~470+ documented field-agent cases across hospitals, factories, apartments, hotels, and commercial buildings.
- **Upgrade Alert Policy (`configs/policy.yaml` & `vad/graph/policy.py`) with S-TEC's 100-Point Risk Score Rubric:**
  - **Environment `[E]` (20 pts):** Time of day (`Day`/`Night`/`Late Night`, 10 pts) + Weather/Lighting (`Indoor`/`Outdoor`/`Low-light`/`Rain`, 10 pts).
  - **Space `[S]` (20 pts):** Physical zone (parking lot, entrance, manufacturing floor, mechanical room, lobby, 10 pts) + Security tier (restricted area, pedestrian zone, vehicle zone, public/uncontrolled, 10 pts).
  - **Object `[O]` (30 pts):** Primary object type (person, vehicle, internal/external facility, object, drone, 15 pts) + State/possessions (15 pts).
  - **Action `[A]` (30 pts):** Temporal trajectory escalation stage (`10 → 20 → 25 → 30 pts`) + physical interaction.
  - **Context `[C]` & Automated SOP Tiers:** Map total Risk Score + predicted intent directly to S-TEC's `Yellow Alert`, `Orange Alert`, and `Red Alert` escalation workflows.

#### 6.2 Extended Tier-2 VLM Output Schema (E-S-O-A-C Grounded)
- Extend the Phase 4.2 structured JSON output with an optional `esoac` block (`environment`, `space`, `object`, `action_trajectory`, `predicted_risk`, `risk_score_100`, `sop_tier`) so Qwen3-VL-8B produces operator-ready security reports aligned with real S-TEC SOPs.

#### 6.3 Cross-Domain Transfer & Evaluation on `Data_stec` (Track 3)
- **Taxonomy Mapping:** Map the 21 `Data_stec` folders cleanly to S-TEC incident categories (deduplicating bilingual/overlapping folder names):
  - **Theft / Trespassing / Violence:** `Ăn trộm` + `TRỘM CẮP` → `Theft/Burglary`; `Đánh nhau` → `Assault/Fighting`; `Unauthorized_person`, `Masked_people` → `Unauthorized Access`.
  - **Fire / Safety / Medical / Suicide Prevention:** `Fire_and_Smoke` → `Fire/Facility Hazard`; `Fallen_person` + `NGÃ` → `Medical Emergency / Fall`; `NHẢY` → `Suicide Prevention / Jump`; `Person_Approaching_a_Hazardous_Area`, `Crowd`, `Luggage`, `Car_parking` → `Zone/Safety Hazard`.
  - **Workplace & Guard Compliance (`Rule Violation`):** `No-PPE`, `PPE`, `NGỦ`, `Security_guard_smoking`, `Security_guard_using_phone`, `Security_guard_sitting_in_motorbike`, `Security_guard_unprofessional_posture`.
- **Zero-Shot + RAG Transfer Check:** Evaluate the Phase 1–4 pipeline (with S-TEC E-S-O-A-C prompts & GraphRAG SOPs) on `Data_stec` as **Track 3 (Commercial Security Domain Transfer)**, keeping it strictly separate from the locked UCF-Crime 290-video benchmark.

---

## 4. Disciplined Ablation Roadmap (Proving Every Gain)

Every row is evaluated on the exact same frozen **UCF-Crime 290 test videos** with **micro frame-level AUC + video-level 95% bootstrap CI**, **FA/hour**, **Incident Recall**, and **Past-Event Top-3 Accuracy**:

| ID | Description | Trained on Train Split? | Expected AUC |
|---|---|---|---|
| **Baseline A4c** | Submitted Tier-1 (SigLIP 2-Base, 1 fps, 4+4 centroid, EMA) | No (frozen baseline) | **73.00** (measured) |
| **Baseline A6** | Submitted Tier-2 (Qwen2.5-VL-3B binary hard gate) | No (frozen baseline) | **67.90** (measured) |
| **B1** | Upgrade to `SigLIP 2-SO400M` (2 fps) + LogSumExp multi-cue prompts | No (Training-Free) | ~76 – 78 |
| **B2** | B1 + Scene-Debiased Temporal Snippets + Temporal Graph Denoising | No (Training-Free) | ~78 – 80 |
| **B3 (Track 1)** | B2 + Contrastive Multimodal RAG (clean mined KB) + GraphRAG Soft VLM Fusion | Retrieval-only (Training-Free) | **80 – 83** |
| **C1** | `SigLIP 2-SO400M` (2 fps) + Lightweight Temporal MIL + Text-Align Head | Yes (video-level labels, 1,360 train) | **84 – 87** |
| **C2** | C1 + Clean Anomaly-Mined Multimodal RAG (`S_temp + S_rag`) | Yes | **85 – 88** |
| **C3 (Track 2 — Headline)** | C2 + GraphRAG 2-Hop Cues + Qwen3-VL-8B Continuous Soft Fusion + SOP Output | Yes | **86 – 89+** |
| **D1 (Track 3 — Expansion)** | C3 adapted to `Data_stec` + S-TEC NAVI E-S-O-A-C GraphRAG & 100-pt Risk Score SOP | Domain Transfer (`Data_stec`) | Evaluated separately (Recall / SOP Accuracy) |

---

## 5. Recommended Execution Schedule (2-Week Sprint)

| Week / Days | Milestone | Owner / Compute | Exit Gate |
|---|---|---|---|
| **Day 1** | Freeze splits (`train_kb`, `val_tune`, `test`), write `check_leakage.py`, verify GB10 idle gate (`notes/gb10-gate.md`). | CPU | Zero overlap verified |
| **Days 2–3** | Extract & cache `SigLIP 2-SO400M` 2 fps embeddings for all 1,610 train + 290 test videos. Implement scene-debiased snippets & LogSumExp scorer. | GB10 (~2–3h) | Run **B1 & B2** on `val_tune` |
| **Days 4–6** | Train lightweight Temporal MIL + Text-Align head on `train_kb` (10 min/run, iterate on `val_tune`). Mine clean anomaly key-snippets + hard-normal prototypes; caption mined clips with Qwen3-VL-8B; build FAISS RAG index. | GB10 (~1h total) | **C1 & C2** beat 0.82 on `val_tune` |
| **Days 7–8** | Build `vad/graph/graphrag.py` + rich Vietnamese/English SOP & VisualCue knowledge graph (`configs/graphrag_sop.yaml`). Wire 2-hop retrieval. | CPU | Unit tests + 100% SOP trace |
| **Days 9–11** | Implement Qwen3-VL-8B continuous soft-logit verifier + GraphRAG prompt + calibrated fusion $(w_1, w_2, w_3)$ tuned on `val_tune`. | GB10 (~2–3h) | Soft fusion ΔAUC ≥ 0 on `val_tune` |
| **Days 12–13** | **Single locked evaluation** on the 290 UCF-Crime test videos for B1–B3 & C1–C3. Compute bootstrap CIs, FA/hour, Incident Recall, Retrieval@K. | GB10 + CPU | **Headline AUC > 0.80** (target 0.85+) |
| **Day 14** | Upgrade Streamlit Dashboard (Past Events + GraphRAG SOP + Image/Stream demo mode) & write Vietnamese report chapter. | CPU | End-to-end live demo ready |

---

## 6. Key Risks & Mitigations

| Risk | Mitigation |
|---|---|
| **Overfitting MIL head to `train_kb`** | Use strong dropout (0.5–0.7), weight decay, frozen SigLIP 2 backbone, and early stopping strictly on `val_tune` AUC. |
| **GB10 shared GPU busy** | Respect the `notes/gb10-gate.md` protocol (check idle before launch). Once `SigLIP 2-SO400M` embeddings are cached, **all Phase 2 MIL training & FAISS retrieval runs in minutes even on an RTX 3050 / Colab T4!** |
| **VLM latency on live streams** | Run SigLIP 2 + Temporal Scorer + FAISS RAG at real-time speed (~20 ms/snippet on GPU). Only invoke Qwen3-VL-8B asynchronously when $S_{\text{temp}} + S_{\text{rag}}$ crosses a low-latency trigger threshold $\tau_{\text{trigger}}$. |
| **Label-leakage criticism at defense** | Keep **Track 1 (Training-Free)** and **Track 2 (Weakly-Supervised RAG)** cleanly separated in the results table, with automated leak checks proving 0/290 test videos ever touched training, indexing, or tuning. |
