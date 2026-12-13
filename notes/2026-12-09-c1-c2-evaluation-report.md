# Locked Evaluation Report: C1 (Temporal MIL) & C2 (Temporal MIL + Contrastive RAG)

**Date:** 2026-12-09  
**Benchmark:** UCF-Crime Test (`manifests/ucf_test.csv`, 290 videos: 140 anomalous / 150 normal, `1,111,808` frames, `84,331` anomalous frames, `156` GT incidents)  
**Protocol:** Micro-pooled frame-level ROC-AUC (LAVAD protocol), 95% confidence interval via 1,000 video-level bootstrap resamples (`seed=42`); inclusive GT segments `[start, end]` mapped to `[start/30, (end+1)/30)`.  
**Source Artifacts:**
- [`results/eval_C1_temporal_mil.json`](../results/eval_C1_temporal_mil.json) (`2026-12-09T13:26:41Z`)
- [`results/eval_C2_rag.json`](../results/eval_C2_rag.json) (`2026-12-09T13:27:24Z`)
- Baselines: [`results/ablation_A0.json`](../results/ablation_A0.json), [`results/ablation_A4c.json`](../results/ablation_A4c.json), [`results/ablation_A6.json`](../results/ablation_A6.json)
- Prior Milestone: [`notes/2026-12-09-phase0-2-training-report.md`](2026-12-09-phase0-2-training-report.md)

---

## 1. Executive Summary

We completed the first locked 290-video UCF-Crime test evaluations for **Track 2 (`C1` and `C2`)**:

1. **`C1` (`SigLIP 2-SO400M` 2 fps + `TemporalMILModel`) achieves `87.00%` micro frame-level AUC (`95% CI [81.73, 91.20]`)**, decisively surpassing the **> 80%** research target, the **≥ 82%** `C1` exit gate, our previous best training-free baseline `A4c` (**+14.00 pts**, non-overlapping 95% CI), and published zero-shot LAVAD (`80.3%`). At the `0.5` operating point, `C1` cuts false alarms by **7.75×** vs `A4c` (`20.64 → 2.66 FA/hour`) while raising incident recall from `51.92%` to **`86.54%`** (`135 / 156` incidents) and window precision from `28.01%` to **`63.11%`**.
2. **`C2` (`C1` + visual-only Contrastive FAISS RAG) achieves `83.74%` micro frame-level AUC (`95% CI [77.70, 88.53]`)**, which remains **+10.74 pts** above `A4c` and above the 80% headline target, **but drops `-3.26 pts` relative to `C1`** and therefore **misses the `C2` exit gate (`C2 > C1` and `≥ 85%`)**.
3. **Root Cause of the `C2` Drop:** The drop is **not** a failure of the RAG knowledge base at the operating threshold — `C1` and `C2` produce nearly identical alert windows (`206` vs `207` windows, identical `2.66 FA/hour`, identical `86.54%` incident recall). Instead, tuning `(alpha, w1, w2)` strictly on `val_tune` **video-level** AUC selected `alpha = 0.5, w1 = 0.9, w2 = 0.1`. Because cosine similarities are positive, `abn_sim - 0.5 * norm_sim` stays positive on normal frames and saturates `sigmoid(sr / 0.1)` near `1.0`, adding a ~`0.1` noise floor to the `S_temp ≈ 0` normal-frame tail and degrading global frame-level ranking across all `1.11M` frames.

---

## 2. Headline Benchmark Comparison (UCF-Crime Test, 290 Videos)

| System | Supervision / Method | Micro AUC (%) | 95% Video Bootstrap CI | Macro Per-Video AUC (%) | FA / hour | Incident Recall | Window Precision | Windows (Videos) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **A0** (CLIP-B/32, naive) | Training-free | 48.77 | [38.30, 59.40] | 49.57 | — | — | — | — |
| **A4c** (SigLIP2-Base, Tier 1) | Training-free (`τ=1.1686`) | 73.00 | [64.45, 81.15] | 63.35 | 20.64 | 51.92% (81/156) | 28.01% (86/307) | 307 (114) |
| **A6** (A4c + Qwen2.5-VL-3B hard gate) | Training-free (Tier 2) | 67.90 | [58.39, 77.49] | — | **0.17** | 39.74% (62/156) | 49.61% (64/129) | 129 (—) |
| **C1 (Temporal MIL)** | Weakly-supervised (`train_kb` video labels) | **87.00** | **[81.73, 91.20]** | **71.54** | 2.66 | **86.54% (135/156)** | **63.11% (130/206)** | 206 (132) |
| **C2 (Temporal MIL + Visual RAG)** | Weakly-supervised + FAISS (`α=0.5, w₂=0.1`) | 83.74 | [77.70, 88.53] | — *(not logged)* | 2.66 | 86.54% (135/156) | 62.80% (130/207) | 207 (132) |

*Reference literature on the same 290-video UCF-Crime test protocol (LAVAD, CVPR 2024): ZS-CLIP `53.2%`, LLaVA-1.5 `72.8%`, LAVAD `80.3%`. Note that `C1`/`C2` are **weakly-supervised** (Track 2, trained on `1,361` video-level labels from `train_kb`), not zero-shot.*

### Key Takeaways from the Comparison
- **Statistically significant jump (`C1` vs `A4c`):** `+14.00` micro AUC points (`87.00%` vs `73.00%`), with completely non-overlapping 95% video-level bootstrap intervals (`[81.73, 91.20]` vs `[64.45, 81.15]`).
- **Operational quality (`C1` at `threshold = 0.5`):** Only `16` false-alarm windows across `21,630.17 s` (`6.01 hours`) of normal footage (`2.6629 FA/hour`), while recalling `135 / 156` (`86.54%`) ground-truth incidents and maintaining `63.11%` window precision (`130 / 206` TP windows).
- **Speed:** Full 290-video inference from cached `SigLIP 2-SO400M` 2 fps embeddings took **`7.05 s`** total (`1.79 s` scoring) for `C1` and **`12.98 s`** total for `C2`.

---

## 3. Detailed `C1` Analysis

### 3.1 Configuration (`checkpoints/temporal_mil_so400m.pt`)
- **Backbone:** Frozen `google/siglip2-so400m-patch14-384` at `2.0 fps` (`1152`-dim, scene-debiased with `debias_beta=0.5`).
- **Temporal Head:** `TemporalMILModel` (`in_dim=1152`, `hidden_dim=512`, `dropout=0.5`, `top_k_frac=0.125`, `8.54M` params).
- **Inference Settings:** Sliding window `window_len=256`, `stride=128`, **no post-hoc temporal smoothing** (`ema_alpha=1.0`, `median_kernel=1`, `topk_window=1`, `topk_k=1`). This confirms the raw `87.00%` AUC comes directly from the learned temporal encoder rather than hand-tuned smoothing.

### 3.2 Per-Class Macro AUC Breakdown (`C1` vs `A4c`, 140 Anomalous Videos)

| Anomaly Class | # Videos | `A4c` Mean AUC (%) | `C1` Mean AUC (%) | Δ (`C1 - A4c`) | `C1` Min – Max (%) |
|---|---:|---:|---:|---:|---|
| **Robbery** | 5 | 87.92 | **94.36** | +6.44 | 89.88 – 99.55 |
| **Stealing** | 5 | 82.76 | **88.69** | +5.93 | 79.67 – 97.72 |
| **Arrest** | 5 | 81.92 | **88.25** | +6.33 | 81.23 – 99.11 |
| **Burglary** | 13 | 71.04 | **80.64** | +9.60 | 25.48 – 99.98 |
| **Shooting** | 23 | 67.19 | **78.39** | +11.20 | 24.83 – 99.38 |
| **Vandalism** | 5 | 68.51 | **76.35** | +7.84 | 59.19 – 98.13 |
| **Assault** | 3 | 70.08 | **71.82** | +1.73 | 70.13 – 72.82 |
| **Fighting** | 5 | 61.85 | **67.14** | +5.29 | 50.49 – 87.95 |
| **Shoplifting** | 21 | 68.07 | 66.84 | -1.23 | 16.97 – 99.91 |
| **Arson** | 9 | 66.87 | 66.05 | -0.82 | 35.72 – 98.56 |
| **RoadAccidents** | 23 | 47.66 | **63.13** | **+15.46** | 29.20 – 95.46 |
| **Explosion** | 21 | 49.64 | **62.17** | **+12.53** | 6.98 – 99.84 |
| **Abuse** | 2 | 52.59 | **59.23** | +6.64 | 39.06 – 79.41 |
| **Overall Macro (140 vids)** | **140** | **63.35** | **71.54** | **+8.19** | **6.98 – 99.98** |

- `C1` improves over `A4c` on **11 of 13 classes**, with the largest gains on motion/transient events where single-frame prompting struggled (`RoadAccidents` **+15.46**, `Explosion` **+12.53**, `Shooting` **+11.20**, `Burglary` **+9.60**).
- **Hardest failure cases (lowest per-video AUC):**
  - `Explosion007_x264` (`6.98%`, `691 / 16,289` anomalous frames — very long video with a brief event)
  - `Explosion027_x264` (`11.88%`, `76 / 776` anomalous frames)
  - `Shoplifting031_x264` (`16.97%`, `211 / 447` anomalous frames — subtle interaction)
  - `Shooting018_x264` (`24.83%`, `166 / 1,799` anomalous frames)
  - `Burglary076_x264` (`25.48%`, `2,711 / 12,923` anomalous frames)
- **Best cases (near-perfect localization):** `Burglary024_x264` (`99.98%`), `Shoplifting017_x264` (`99.91%`), `Explosion033_x264` (`99.84%`), `Burglary079_x264` (`99.82%`), `Robbery050_x264` (`99.55%`).

---

## 4. Detailed `C2` Analysis & Root-Cause Diagnosis

### 4.1 Observed Results
- **`val_tune` grid search (`247` videos, video-level AUC):**
  - `C1` baseline on `val_tune`: `0.9896`
  - `C2` best on `val_tune`: `0.9916` (`+0.0020`) at **`alpha = 0.5`, `w1 = 0.9`, `w2 = 0.1`**, `rag_k = 5`, `txt_weight = 0.0`.
- **Locked `ucf_test` (`290` videos, frame-level micro AUC):**
  - `auc_micro = 83.74%` `[77.70, 88.53]` (**`-3.26 pts`** vs `C1`'s `87.00%`).
  - Operating point (`threshold = 0.5`): `207` windows (+1 FP window vs `C1`'s `206`), `132` videos with windows, `16` FA (`2.6629 FA/hour`), `135/156` incidents recalled (`86.54%`), `130` TP windows (`62.80%` precision).

### 4.2 Why `C2` Dropped `-3.26 pts` on Micro Frame-Level AUC Despite Winning on `val_tune`

Inspecting [`scripts/eval_c2_rag.py`](../scripts/eval_c2_rag.py) and [`vad/rag/store.py`](../vad/rag/store.py) reveals three compounding causes:

1. **Positive Bias & Sigmoid Saturation in `fuse_temp_rag` when `alpha = 0.5`:**
   - Contrastive RAG computes $S_{\text{rag}}(t) = \text{TopKMean}_5(\text{sim}(q_t, \mathcal{D}_{\text{abn}})) - \alpha \cdot \text{TopKMean}_5(\text{sim}(q_t, \mathcal{D}_{\text{norm}}))$.
   - Because cosine similarities of L2-normalized `SigLIP 2` embeddings are positive (typically `0.4–0.9` for both abnormal and normal neighbors), setting $\alpha = 0.5$ leaves $S_{\text{rag}}(t) > 0$ even on completely normal frames.
   - `fuse_temp_rag` maps $S_{\text{rag}}$ through $\sigma(S_{\text{rag}} / 0.1)$ (`rag_temp = 0.1`). For any $S_{\text{rag}} > 0.3$, $\sigma(S_{\text{rag}}/0.1) \in (0.95, 1.0)$. Blending `0.1 * sr_prob` into `0.9 * s_temp` adds a ~`0.09–0.10` background floor/jitter to normal frames where `s_temp` was `1e-4` to `1e-2`.
   - That small floor rarely crosses `threshold = 0.5` (hence only +1 FP window at the operating point), **but it scrambles the global ranking of `1,027,477` normal frames against low-confidence anomalous frames**, directly penalizing micro-pooled frame-level ROC-AUC.
2. **Tuning Metric Mismatch (`val_tune` video-level vs `ucf_test` frame-level):**
   - `val_tune` has only video-level labels, so `tune_c2_on_val_tune` evaluates the top-12.5% peak mean per video. A `0.09` floor on low-scoring normal frames barely affects top-12.5% video-level ranking (which is already saturated at `0.99`), allowing `alpha = 0.5` to win by `+0.0020` on `val_tune` while harming frame-level ranking on `ucf_test`.
3. **Visual-Only Retrieval & Untrained `A-Branch`:**
   - This `C2` run used **`txt_weight = 0.0`** (the `Qwen3-VL-8B` semantic captions / `abnormal_txt.faiss` were not active).
   - Because `A-Branch` in `checkpoints/temporal_mil_so400m.pt` was not yet trained with contrastive text-alignment loss (`a_gate` initialized at `0.1`), `aligned` features are still dominated by raw visual scene appearance rather than anomaly semantics, so visual k-NN retrieves visually similar cameras/lighting rather than true anomaly matches.

---

## 5. Honest Caveats & Hygiene Items

1. **Weakly-supervised vs Zero-shot framing:** `C1` (`87.00%`) and `C2` (`83.74%`) belong to **Track 2 (Weakly-Supervised)** trained on `1,361` video-level labels from `manifests/ucf_train_kb.csv` (0 overlap with `ucf_test.csv`). Never report `C1`/`C2` as zero-shot; keep them strictly separated from Track 1 (`A0–A6`).
2. **Metadata gaps in JSON outputs:**
   - Both `eval_C1_temporal_mil.json` and `eval_C2_rag.json` recorded `"commit": "unknown"` (likely due to running on GB10 without git metadata or `safe.directory`).
   - `eval_C2_rag.json` does not currently save `per_video` or `auc_macro_mean_per_video`, preventing a direct paired per-video delta (`C2 - C1`) without re-running or extending `eval_c2_rag.py`.
3. **Operating point threshold:** `threshold = 0.5` is the default sigmoid midpoint, not a `calib_normal`-calibrated threshold. Calibrating `τ` on `val_tune` normal videos (e.g., targeting `< 1.0 FA/hour`) should be done before final deployment.

---

## 6. Recommended Next Actions

1. **Fix `C2` Score Calibration (do not pollute the `S_temp ≈ 0` normal tail):**
   - Center/normalize `S_rag` using `val_tune` normal-frame statistics (median/MAD or z-score) and restrict `alpha >= 1.0` (e.g. `alphas = (1.0, 1.25, 1.5)`), **or** apply **gated fusion** (only fuse `S_rag` where `S_temp >= τ_gate`, e.g. `0.1`, so quiet normal frames remain untouched).
   - Activate `abnormal_txt.faiss` (`txt_weight > 0`) once `scripts/caption_rag_kb.py` finishes generating `Qwen3-VL-8B` captions for the mined KB.
   - Add `per_video` and `auc_macro_mean_per_video` to `scripts/eval_c2_rag.py` so paired `C2 - C1` bootstrap CIs can be computed.
2. **Proceed to `C3` (GraphRAG + Continuous Soft `Qwen3-VL-8B`) on top of `C1` (`87.00%`):**
   - Even if `S_rag` is kept purely as a **precedent retriever** (`w2 = 0` for frame scoring, retrieving Top-5 `PastEvent` nodes to feed 2-hop GraphRAG + `Qwen3-VL-8B`), `C1` already provides an **`87.00%`** base with `206` clean candidate windows (`63.11%` precision, `86.54%` recall) — far fewer and much cleaner than `A4c`'s `307` windows (`28.01%` precision).
   - Continuous soft VLM fusion on those `206` windows is positioned to reduce `2.66 FA/hour` toward `< 0.5 FA/hour` while preserving or improving upon `87.00%` AUC.
