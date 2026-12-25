# Weak Per-Label Classes v5 — Research-Backed Pipeline Upgrade Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Break through the remaining per-label performance ceilings on UCF-Crime (`Arson` `65.2%`, `Shoplifting` `66.6%` / `6.4%` PoolAP, `Burglary` `67.8%` under VLM vs `81.4%` Tier-1, `RoadAccidents` `73.8%` / `14.1%` PoolAP), XD-Violence (`RoadAccidents` `71.6%`), and `Data_stec` (`Unauthorized_Access` `0.125`, `Fallen_Person` `0.600`, `Stealing` nighttime domain-shortcut collapse `0.826 → 0.621`), while **strictly staying inside our core research pipeline**:

> **Frozen SigLIP 2-SO400M → Weakly-Supervised Temporal MIL (`TemporalMILModel`) → Multimodal RAG & 2-Hop GraphRAG → Continuous Soft Qwen3-VL-8B Verification → S-TEC Policy / Multiclass Head**

---

## 1. Research Synthesis & Structural Root-Cause Map

Post-v4 experiments (`notes/2026-12-16-weak-labels-v4-results.md`) proved that post-hoc score gating (`high_conf_floor`, `contrast_gate_margin`) and generic prompt tweaks are saturated. Four 2024–2026 SOTA WS-VAD / VLM-VAD findings map 1-to-1 onto our exact bottlenecks:

| Research Paper / Paradigm | Bottleneck in Our Current Pipeline | Architectural Upgrade Inside Our Pipeline | Primary Weak Targets |
|---|---|---|---|
| **GS-MoE (2025, `91.58%` UCF AUC)** + **PEL4VAD (IEEE TIP 2024/25)** + **VadCLIP (AAAI 2024)** | Single shared `c_head(h)` suffers from **magnitude/motion bias** (violent high-motion events dominate MIL gradients over subtle concealment/ignition). A-Branch (`--text-align-weight`) is currently **off (`0.0`)** and uses bare class names. | **Pillar 1:** Replace/augment `c_head` with a **4-Expert Mixture-of-Experts (`MoE`) head** + Switch load-balancing loss, and activate the **A-Branch (`--text-align-weight 0.2`)** anchored to rich **SOP behavioral visual cues** from `configs/graphrag_sop.yaml` (strictly during training on `train_kb`). | UCF `Shoplifting`, `Arson`, `Burglary`, `RoadAccidents`; XD `RoadAccidents` |
| **TFPLG (2025)** + **Holmes-VAD (2024)** | Tier-1 MIL only sees **video-level** binary labels (`y ∈ {0, 1}` for a 3–5 min video). For subtle 5–15 s `Shoplifting` / `Arson` events, MIL fires on static store aisles or dark alleys instead of the action moment (`Shoplifting` PoolAP `6–9%`). | **Pillar 2:** **Closed-Loop VLM-to-MIL Temporal Pseudo-Label Distillation** strictly on `train_kb` weak-class videos (zero test leakage!): Qwen3-VL-8B scores sliding 10 s windows on `ucf_train_kb.csv` (`Shoplifting`, `Arson`, `Burglary`, `RoadAccidents`) to emit soft temporal pseudo-labels `y_vlm(t)`, supervising `TemporalMILModel` with `MIL_BCE + λ * Masked_Pseudo_BCE`. | UCF `Shoplifting` (PoolAP), `Arson`, `RoadAccidents`, `Burglary` |
| **VERA (CVPR 2025)** + **DR-VAD (2025/26)** | Tier-2 Qwen3-VL-8B is asked **one monolithic Yes/No question** (*"Is a real security anomaly occurring?"*), causing `"No"` bias on dark/subtle clips (`Burglary` drops `81.4% → 66%`). Our 2-Hop GraphRAG retrieves `visual_cues` + `CONFUSED_WITH` differentiators, but only passes them as passive context. | **Pillar 3:** **VERA-Style Decomposed Guiding Questions Conditioned on 2-Hop GraphRAG**: decompose verification into 5 focused binary visual checks + dynamic GraphRAG-routed `visual_cues` checklist, scoring the top-K routed questions with soft `P_q("Yes")` logits and aggregating via `max` / noisy-OR. | UCF `Burglary` (`-11%` VLM gap), `Arson`, `Shoplifting`, `RoadAccidents` |
| **VIDE (2026)** (Visual Intrinsic Distribution Estimation) | In `Data_stec`, pooling raw SigLIP 2 embeddings encodes **camera/lighting domain** (nighttime Ring doorbell) more strongly than action, causing nighttime `Stealing` and nighttime `Unauthorized_Access` to collide (`Stealing` dropped `0.826 → 0.621`). Uniform 12-frame sampling across 60 s clips also missed brief 2 s actions (`NHẢY`). | **Pillar 4:** (a) **Video-background-subtracted embeddings (`e_t - β·mean(e)`)** before pooling in `DataStecMultiClassHead` to cancel static camera/porch/night background; (b) **Peak-motion / peak-MIL 8 s temporal zoom** (`--peak-zoom`) + VERA-style binary guiding checks in `scripts/classify_datastec_vlm.py`. | `Data_stec` `Unauthorized_Access`, `Stealing`, `Fallen_Person`, `Sleeping_On_Duty` |

---

## 2. Baseline Reference (Main `eec67ca`, 2026-12-22)

- **UCF-Crime Max-AUC:** `C3_v3b_ens_max` (`results/eval_C3_v3b_ens_max_ucf.json`) — **89.72%** Micro AUC `[85.14, 93.07]`, **41.97%** AP, **77.59%** mean-class VidAUC, `7.49 FA/hr`, `67.86%` prec (`Arson 63.86%`, `Shoplifting 65.34% / 6.00% AP`, `Burglary 67.79%`, `RoadAccidents 73.81% / 14.10% AP`).
- **UCF-Crime Low-FA / High-Prec:** `C1_v4_joint` (`87.62%` Tier-1 AUC, `3.50 FA/hr`, `81.10%` prec, `Burglary 81.38%`) → `C3_v4_ens3_max` (`89.00%` AUC, `3.50 FA/hr`, `80.61%` prec).
- **XD-Violence Max-AUC:** `C3_v3b_asym` (`results/eval_C3_v3b_asym_xd.json`) — **93.62%** Micro AUC, **75.68%** AP, **81.44%** mean-class VidAUC (`RoadAccidents 71.58%`).
- **`Data_stec`:** `D1_v3_motion` (141 labelled: `0.629` Macro F1, `Fighting 0.735`, `Stealing 0.826`, `Unauthorized_Access 0.000`) & `D1_v4_curated` (167 labelled: `0.583` Macro F1, `Unauthorized_Access 0.125`, `Fallen_Person 0.600`, `Stealing 0.621`).

---

## 3. Global Constraints & Scientific Integrity Rules

- **Python 3.10+ compatible:** `from __future__ import annotations`; no `StrEnum`.
- **Encoding & I/O:** Read CSV/JSON/YAML with `encoding="utf-8-sig"`; atomic `.tmp` + `os.replace` writes (`allow_nan=False`).
- **Zero Test Leakage (Hard Gate):**
  - `scripts/generate_train_pseudo_labels.py` MUST load `manifests/ucf_test.csv` (and `manifests/xd_test.csv`) and raise `RuntimeError` if ANY `video_id` in the pseudo-labeling manifest overlaps with any test split.
  - SOP behavioral prompts (`--sop-text-prompts`) are used **ONLY** in the A-Branch training loss on `train_kb` (just like existing `multilabel_mil_align_text_loss`), NEVER as Tier-1 detection prompts at inference.
  - Run `python3 scripts/check_leakage.py --check-all` before every training/evaluation phase.
- **Zero Test-Set Hyperparameter Tuning:**
  - All Tier-1 v5 hyperparameters (`num_experts`, `moe_balance_weight`, `text_align_weight`, `pseudo_weight`, `pseudo_conf_margin`) are chosen strictly on `manifests/ucf_val_tune.csv` + `manifests/xd_val_tune.csv`.
  - VERA guiding-question aggregation (`max` vs `noisy_or`, `top_k_questions=3`) is pre-registered structurally (no test grid search).
  - Inside `Data_stec` 5-fold CV, all scalers and class weights are fit strictly on `tr_idx`.
- **100% Backward Compatibility:**
  - `TemporalMILModel(..., num_experts=1)` must produce byte-identical architectures and load all legacy `v2`/`v3`/`v3b`/`v4` checkpoints without error.
  - Existing `Qwen3SoftVerifier(prompt_domain="cctv" | "cctv_subtle" | "cctv_subtle_v2" | "general")` and `eval_datastec.py` defaults must remain unchanged unless opt-in flags are passed.
- **Offline CPU Unit Tests:** Every new test in `tests/vad_suite/` must run offline on CPU with zero model downloads and zero GPU.
- **GB10 GPU Gate:** Check `nvidia-smi` + `free -h` and log in `notes/gb10-gate.md` before every GPU launch; never kill foreign compute PIDs.

---

## 4. Detailed Task Breakdown (TDD, Task-by-Task)

### Task 1 (Pillar 1): 4-Expert Mixture-of-Experts (`MoE`) Temporal Head + SOP-Cue A-Branch

**Research Basis:** GS-MoE (2025) eliminates magnitude bias from a single shared MIL head; PEL4VAD (IEEE TIP 2024/25) & VadCLIP (AAAI 2024) anchor weak subtle classes via behavior-expanded text prototypes.

**Files:**
- Modify: `vad/models/temporal_mil.py` (`TemporalMILModel`, `moe_load_balance_loss`)
- Modify: `scripts/train_temporal_mil.py` (`--num-experts`, `--moe-balance-weight`, `--sop-text-prompts`, `build_sop_class_prompts`)
- Modify: `scripts/eval_temporal_mil.py` (`load_mil_checkpoint` reading `num_experts` with default `1`)
- Test: `tests/vad_suite/test_temporal_mil.py`

**Exact Architecture & Math:**
1. In `TemporalMILModel.__init__(..., num_experts: int = 1)`:
   - Validate `num_experts >= 1`.
   - When `num_experts == 1`: keep exact existing `self.c_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 1))`, `self.moe_router = None`, `self.moe_experts = None`.
   - When `num_experts > 1` (e.g. `4`):
     - `self.moe_router = nn.Linear(hidden_dim, num_experts)`
     - `self.moe_experts = nn.ModuleList([nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)) for _ in range(num_experts)])`
     - `self.c_head = None`
   - In `forward(x, mask=None, domain_ids=None)`:
     - When `num_experts > 1`:
       - Compute router probabilities `gates = F.softmax(self.moe_router(h_cls), dim=-1)` of shape `(B, T, E)`.
       - Compute expert logits `exp_logits = torch.cat([exp(h_cls) for exp in self.moe_experts], dim=-1)` of shape `(B, T, E)`.
       - Weighted sum: `logits = (gates * exp_logits).sum(dim=-1)` of shape `(B, T)`.
       - Store `self._last_moe_gates = gates` (detached/attached tensor for auxiliary load-balance loss during training, without breaking the `(logits, aligned)` 2-tuple return signature used across all scripts/tests!).
2. Switch-style Load-Balancing Loss (`moe_load_balance_loss(gates, mask=None) -> torch.Tensor`):
   - Over valid tokens (`mask == True`):
     - `P_i = mean(gates[..., i])` (mean router probability per expert)
     - `f_i = mean(one_hot(argmax(gates, dim=-1))[..., i])` (fraction of tokens routed to expert `i`)
     - `L_bal = E * sum_i(f_i * P_i)` (minimum `1.0` at uniform routing; prevents expert collapse!).
3. SOP-Cue Text Prototypes (`build_sop_class_prompts(classes, sop_yaml_path) -> list[str]` in `scripts/train_temporal_mil.py`):
   - Reads `configs/graphrag_sop.yaml` (`encoding="utf-8-sig"`).
   - For each class `c` in `UNIFIED_CLASSES`:
     - If `c == "Normal"`: `"a normal everyday surveillance scene with routine walking, traffic, or shopping and no criminal or dangerous incident"`.
     - If `c` exists in `sop["events"]`: join its `visual_cues` (underscores → spaces) + first `confused_with[].differentiator` into a rich descriptive prompt (e.g., for `Shoplifting`: `"surveillance footage of shoplifting: concealing merchandise inside coat bag or pocket, frequent furtive glances at staff or cameras, bypassing checkout counter with unpaid items"`).
     - Fallback for classes not in `sop["events"]` (e.g., `Riot`): descriptive multi-phrase fallback.
   - Wired via `--sop-text-prompts` alongside `--text-align-weight 0.2`.

**Checklist:**
- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_temporal_mil.py`**
  - Verify `TemporalMILModel(num_experts=4)` returns `(logits, aligned)` with exact shapes `(B, T)` and `(B, T, D)`, sets `_last_moe_gates` summing to `1.0`, and flows gradients to router + all 4 experts.
  - Verify `moe_load_balance_loss` equals `~1.0` for uniform gates and `~E` for collapsed 1-expert gates, and ignores padded (`mask=False`) tokens.
  - Verify `load_mil_checkpoint` loads legacy (`num_experts` missing → `1`) and v5 MoE (`num_experts=4`) checkpoints cleanly.
  - Verify `build_sop_class_prompts` produces rich behavioral descriptions for `Shoplifting`, `Arson`, `Burglary`, `RoadAccidents` from `configs/graphrag_sop.yaml`.
- [ ] **Step 2: Run pytest to verify RED**
  - `python3 -m pytest tests/vad_suite/test_temporal_mil.py -k "moe or sop_prompts" -v`
- [ ] **Step 3: Implement MoE head, `moe_load_balance_loss`, and `--sop-text-prompts` across `vad/models/temporal_mil.py`, `scripts/train_temporal_mil.py`, and `scripts/eval_temporal_mil.py`**
- [ ] **Step 4: Run pytest to verify GREEN and commit**
  - `python3 -m pytest tests/vad_suite/test_temporal_mil.py -v`
  - Commit: `feat(mil): add 4-expert MoE head with load balancing and SOP-cue A-branch prompts`

---

### Task 2 (Pillar 2a): Resumable `train_kb` VLM Pseudo-Label Generator (Zero Test Leakage)

**Research Basis:** TFPLG (2025) & Holmes-VAD (2024) — replacing noisy video-level-only supervision with VLM-localized snippet-level soft pseudo-labels on the **training split**.

**Files:**
- Create: `scripts/generate_train_pseudo_labels.py`
- Test: `tests/vad_suite/test_generate_train_pseudo_labels.py`

**Exact Interfaces & Safety Guards:**
- CLI: `scripts/generate_train_pseudo_labels.py`
  - `--train-manifest manifests/ucf_train_kb.csv`
  - `--forbidden-manifests manifests/ucf_test.csv,manifests/xd_test.csv` (**hard leakage guard**: aborts with `RuntimeError` if any `video_id` in `--train-manifest` appears in any forbidden manifest!)
  - `--classes Shoplifting,Arson,Burglary,RoadAccidents` (default targets the 4 weakest UCF classes; `"ALL"` scores all abnormal train videos)
  - `--cache-dir cache/embeddings` (reads cached embedding length `T` so pseudo-label array matches exact snippet length `T` at `sample_fps=2.0`)
  - `--out-dir cache/pseudo_labels` (writes `<video_id>.npy` float16 array of shape `(T,)` in `[0, 1]`, plus resumable `--verdict-log cache/pseudo_labels/train_verdicts.jsonl`)
  - `--prompt-domain cctv_subtle_v2` (or `vera_decomposed` once Task 4 lands!), `--window-s 10.0`, `--stride-s 6.0`, `--n-frames 10`, `--max-side 512`, `--device cuda:0`
- Projection onto snippet timeline `(T,)`:
  - Uses `project_vlm_scores_with_decay(n_samples=T, sample_fps=sample_fps, verdicts=clip_verdicts, prior=0.5, decay_tau_s=3.0)` (snippets not covered stay at `0.5` = uncertain, so the confidence-margin mask in Task 3 ignores them!).
  - Atomic `.npy` write (`tmp` + `os.replace`) and finite `[0, 1]` validation.

**Checklist:**
- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_generate_train_pseudo_labels.py`**
  - Verify leakage guard raises `RuntimeError` if any `video_id` overlaps `--forbidden-manifests`.
  - Verify class filter selects only requested weak classes (`Shoplifting`, `Arson`) and skips `Normal`.
  - Verify resumable JSONL log skips already-scored clips and writes exact `(T,)` finite `[0, 1]` `.npy` arrays.
- [ ] **Step 2: Run pytest to verify RED**
  - `python3 -m pytest tests/vad_suite/test_generate_train_pseudo_labels.py -v`
- [ ] **Step 3: Implement `scripts/generate_train_pseudo_labels.py`**
- [ ] **Step 4: Run pytest to verify GREEN and commit**
  - `python3 -m pytest tests/vad_suite/test_generate_train_pseudo_labels.py -v`
  - Commit: `feat(train): add leakage-guarded Qwen3-VL train_kb pseudo-label generator`

---

### Task 3 (Pillar 2b): Confidence-Masked VLM Pseudo-Label Distillation Loss in `TemporalMILModel` Training

**Files:**
- Modify: `vad/models/temporal_mil.py` (`pseudo_label_distill_loss`)
- Modify: `scripts/train_temporal_mil.py` (`CachedMILDataset`, `collate_padded`, `--pseudo-label-dir`, `--pseudo-weight`, `--pseudo-conf-margin`)
- Test: `tests/vad_suite/test_temporal_mil.py`

**Exact Math & Interfaces:**
- `pseudo_label_distill_loss(logits, pseudo_targets, pseudo_mask, conf_margin=0.2) -> torch.Tensor`:
  - `logits`: `(B, T)`, `pseudo_targets`: `(B, T)` in `[0, 1]`, `pseudo_mask`: `(B, T)` bool (`True` where valid pseudo-label exists).
  - Confidence mask: `active = pseudo_mask & ((pseudo_targets - 0.5).abs() >= conf_margin)` (only trains on confident VLM positive `>= 0.7` and confident VLM negative `<= 0.3` snippets; uncertain `0.5` snippets are masked out so VLM uncertainty never corrupts gradients!).
  - If `active.any()` is False: return `logits.sum() * 0.0`.
  - Otherwise: `F.binary_cross_entropy_with_logits(logits[active], pseudo_targets[active])`.
- In `CachedMILDataset`:
  - Accepts optional `pseudo_label_dir: Path | None = None`.
  - If `<pseudo_label_dir>/<video_id>.npy` exists, loads it, applies the exact same temporal subsampling indices as the video's embeddings (`max_len=256`), and returns `(pseudo_arr, has_pseudo=True)`; otherwise returns zeros with `has_pseudo=False`.
- Total training loss in `scripts/train_temporal_mil.py`:
  ```python
  loss = mil_loss
  if args.num_experts > 1 and args.moe_balance_weight > 0.0:
      loss = loss + args.moe_balance_weight * moe_load_balance_loss(model._last_moe_gates, mask=mask)
  if text_embs is not None and args.text_align_weight > 0.0:
      loss = loss + args.text_align_weight * multilabel_mil_align_text_loss(...)
  if args.pseudo_label_dir and args.pseudo_weight > 0.0:
      loss = loss + args.pseudo_weight * pseudo_label_distill_loss(logits, pseudo_y, pseudo_mask, conf_margin=args.pseudo_conf_margin)
  ```

**Checklist:**
- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_temporal_mil.py`**
  - Verify `pseudo_label_distill_loss` ignores `pseudo_mask=False` videos and uncertain `0.5` snippets, returns `0.0` with grad when no active snippets exist, and lowers loss on confident `0.95` / `0.05` targets.
  - Verify invalid `conf_margin` (`< 0` or `>= 0.5`) raises `ValueError`.
- [ ] **Step 2: Run pytest to verify RED**
  - `python3 -m pytest tests/vad_suite/test_temporal_mil.py -k "pseudo_label_distill" -v`
- [ ] **Step 3: Implement `pseudo_label_distill_loss` and wire `--pseudo-label-dir` / `--pseudo-weight` / `--pseudo-conf-margin` in `scripts/train_temporal_mil.py`**
- [ ] **Step 4: Run pytest to verify GREEN and commit**
  - `python3 -m pytest tests/vad_suite/test_temporal_mil.py -v`
  - Commit: `feat(train): add confidence-masked VLM pseudo-label distillation loss to MIL training`

---

### Task 4 (Pillar 3): VERA-Style GraphRAG-Conditioned Decomposed Guiding Questions

**Research Basis:** VERA (CVPR 2025) + DR-VAD (2025/26) — replacing a single monolithic `"Yes/No"` question with focused guiding questions conditioned on retrieved GraphRAG visual cues so Qwen3-VL stops defaulting to `"No"` on dark `Burglary` and subtle `Arson`/`Shoplifting` clips.

**Files:**
- Modify: `vad/verify/qwen3_soft.py` (`PROMPT_DOMAINS`, `VERA_BASE_QUESTIONS`, `build_graphrag_guiding_questions`, `Qwen3SoftVerifier.score_clip_decomposed`)
- Modify: `scripts/eval_c3_soft_vlm.py` (`--prompt-domain vera_decomposed`, `--vera-top-k-questions`, `--vera-agg {max,noisy_or}`)
- Test: `tests/vad_suite/test_prompt_domain.py`, `tests/vad_suite/test_qwen3_soft.py`

**Exact Architecture:**
1. Add `"vera_decomposed"` to `PROMPT_DOMAINS = ("cctv", "cctv_subtle", "cctv_subtle_v2", "vera_decomposed", "general")`.
2. Define 5 domain-grounded `VERA_BASE_QUESTIONS` (mapping canonical anomaly regimes to crisp binary visual questions):
   - `property_stealth`: *"Is a person concealing merchandise into clothing/bags, bypassing checkout, or stealthily taking property without permission?"*
   - `intrusion_night`: *"Is a person forcing a door/window/lock, climbing a fence/barrier, sweeping a flashlight in a dark closed space, or rummaging after hours?"*
   - `fire_explosion`: *"Are visible flames, deliberate ignition, an explosion flash, or a rising smoke plume occurring (not static streetlights or headlights)?"*
   - `traffic_impact`: *"Is a sudden vehicle collision, sharp swerve/rollover, or pedestrian/rider being struck or knocked down occurring?"*
   - `violence_weapon`: *"Is physical fighting, violent striking/assault, armed threat/robbery, or someone shooting a firearm occurring?"*
3. `build_graphrag_guiding_questions(context_packet: GraphRAGContextPacket | None, top_k: int = 3) -> list[str]`:
   - Inspects the retrieved `context_packet` (if present):
     - Maps the top retrieved precedent event types (e.g., `Burglary` → `intrusion_night`, `Arson` → `fire_explosion`, `Shoplifting` → `property_stealth`, `RoadAccidents` → `traffic_impact`, `Fighting`/`Shooting`/`Robbery` → `violence_weapon`) to prioritize the most relevant guiding questions FIRST!
     - Also synthesizes 1 **precedent-specific visual cue question** directly from the top retrieved event's `visual_cues` + `CONFUSED_WITH` differentiator in `context_packet` (turning 2-Hop GraphRAG from passive text into active hypothesis testing!).
     - Truncates to `top_k` unique questions (default `top_k = 3`, keeping VLM cost bounded to 3 fast single-token forward passes per clip ≈ 3.5 s/clip).
4. `Qwen3SoftVerifier.score_clip_decomposed(frames, context_packet=None, top_k=3, agg="max") -> float`:
   - Runs the single-token `Yes/No` logit check for each of the `top_k` routed guiding questions.
   - Aggregates `{p_1, ..., p_k}` via:
     - `"max"` (default): `max(p_1, ..., p_k)` — if ANY specific check (e.g. dark burglary flashlight/prying) fires strongly, it isn't drowned out by `"No"` on violence/fire!
     - `"noisy_or"`: `1.0 - prod(1.0 - p_i)` (smooth probabilistic OR).
   - `score_clip(...)` automatically dispatches to `score_clip_decomposed(...)` when `self.prompt_domain == "vera_decomposed"`.

**Checklist:**
- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_prompt_domain.py` and `tests/vad_suite/test_qwen3_soft.py`**
  - Verify `build_graphrag_guiding_questions` prioritizes `intrusion_night` + `Burglary` visual cues when `context_packet` retrieves a `Burglary` precedent, and `fire_explosion` when it retrieves `Arson`.
  - Verify `score_clip_decomposed(..., agg="max")` returns `> 0.90` when 1 of 3 guiding questions answers `Yes` (`+3.0, -1.0`) and 2 answer `No` (`-3.0, +3.0`).
  - Verify `agg="noisy_or"` and invalid `agg` / `top_k <= 0` validation.
- [ ] **Step 2: Run pytest to verify RED**
  - `python3 -m pytest tests/vad_suite/test_prompt_domain.py tests/vad_suite/test_qwen3_soft.py -k "vera" -v`
- [ ] **Step 3: Implement in `vad/verify/qwen3_soft.py` and wire `--vera-top-k-questions` / `--vera-agg` in `scripts/eval_c3_soft_vlm.py`**
- [ ] **Step 4: Run pytest to verify GREEN and commit**
  - `python3 -m pytest tests/vad_suite/test_prompt_domain.py tests/vad_suite/test_qwen3_soft.py -v`
  - Commit: `feat(vlm): add VERA-style GraphRAG-conditioned decomposed guiding questions`

---

### Task 5 (Pillar 4a): `Data_stec` Video-Background Embedding Debiasing (CPU-Only, Breaks Camera-Domain Shortcut)

**Research Basis:** VIDE (2026) per-video intrinsic debiasing + our Dec 22 `D1_v4_curated` finding that raw pooled embeddings memorize the `SmartHome Bench LLM` nighttime camera domain instead of the action.

**Files:**
- Modify: `scripts/eval_datastec.py` (`debias_video_embeddings`, `--debias-video-bg`, `--debias-video-bg-beta`)
- Test: `tests/vad_suite/test_eval_datastec.py`

**Exact Math & Interfaces:**
- `debias_video_embeddings(embs: np.ndarray, beta: float = 0.7) -> np.ndarray`:
  - Given `(T, D)` snippet embeddings of one video:
    1. L2-normalize `u = embs / max(||embs||, 1e-8)`.
    2. Compute video background prototype `bg = mean(u, axis=0, keepdims=True)`.
    3. Subtract static camera/lighting background: `d = u - beta * bg`, then L2-renormalize row-wise.
    4. Edge case `T <= 1`: return `u` unchanged (never zero-divides).
    5. Validate `beta` finite in `[0, 1]`.
- Wire `--debias-video-bg` (`action="store_true"`) and `--debias-video-bg-beta` (`float, default=0.7`) into `evaluate_datastec(...)`:
  - When enabled, compute `embs_head = debias_video_embeddings(embs, beta=debias_video_bg_beta)` and pass `embs_head` into `attention_pool_video_embedding(embs_head, probs)` (leaving MIL zero-shot scoring `probs` untouched so `zero_shot_video_auc = 0.9295` is preserved!).
  - This strips out the static Ring-doorbell / porch / nighttime camera bias so the multiclass head focuses strictly on **what changed** (climbing a fence vs breaking into a car vs falling to the floor)!

**Checklist:**
- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_eval_datastec.py`**
  - Verify `debias_video_embeddings` removes a shared static camera-background vector `c_bg` across two videos with identical action deltas `a_t` so their debiased embeddings become nearly identical despite opposite backgrounds!
  - Verify `T == 1` edge case and invalid `beta` (`< 0`, `> 1`, `NaN`) handling.
- [ ] **Step 2: Run pytest to verify RED**
  - `python3 -m pytest tests/vad_suite/test_eval_datastec.py -k "debias_video" -v`
- [ ] **Step 3: Implement `debias_video_embeddings` and wire `--debias-video-bg` in `scripts/eval_datastec.py`**
- [ ] **Step 4: Run pytest to verify GREEN and commit**
  - `python3 -m pytest tests/vad_suite/test_eval_datastec.py -v`
  - Commit: `feat(datastec): add per-video background embedding debiasing to break camera-domain shortcuts`

---

### Task 6 (Pillar 4b): Peak-Motion Temporal Zoom for `Data_stec` Qwen3-VL Classification

**Research Basis:** Uniform 12-frame sampling over 60 s clips missed 2 s fence-jumping actions in `NHẢY` (`3/3` predicted `Normal`). Zooming onto the peak-motion 8-second window puts 12 dense frames directly on the action.

**Files:**
- Modify: `scripts/classify_datastec_vlm.py` (`find_peak_motion_window_s`, `_peak_zoom_frame_loader`, `--peak-zoom`, `--zoom-window-s`, `--cache-dir`, `--embed-model`, `--embed-fps`)
- Test: `tests/vad_suite/test_classify_datastec_vlm.py`

**Exact Interfaces:**
- `find_peak_motion_window_s(embs: np.ndarray, sample_fps: float, window_s: float = 8.0) -> tuple[float, float]`:
  - Computes consecutive L2 embedding velocity `v_t = ||u_{t+1} - u_t||` (and background deviation `||u_t - mean(u)||`), finds `t_peak = argmax(v_t + 0.5 * bg_dev)`, and returns `[max(0, t_peak - window_s/2), min(dur, t_peak + window_s/2)]`.
- When `--peak-zoom` is enabled in `classify_datastec_vlm.py`:
  - Loads cached SigLIP 2 embeddings for `video_id` (if present in `--cache-dir`), computes `[start_s, end_s]`, and samples `n_frames=12` evenly inside `[start_s, end_s]` (with `max_side=640`). Falls back cleanly to uniform sampling if video duration `<= window_s` or cache missing.

**Checklist:**
- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_classify_datastec_vlm.py`**
  - Verify `find_peak_motion_window_s` localizes a 2 s motion burst at `t = 40 s` inside a 60 s clip to `[36.0, 44.0]` (within `±1.5 s`).
  - Verify short video (`dur <= window_s`) returns `(0.0, dur)`.
- [ ] **Step 2: Run pytest to verify RED**
  - `python3 -m pytest tests/vad_suite/test_classify_datastec_vlm.py -k "peak_motion" -v`
- [ ] **Step 3: Implement `find_peak_motion_window_s` and `--peak-zoom` in `scripts/classify_datastec_vlm.py`**
- [ ] **Step 4: Run pytest to verify GREEN and commit**
  - `python3 -m pytest tests/vad_suite/test_classify_datastec_vlm.py -v`
  - Commit: `feat(datastec): add peak-motion 8s temporal zoom for Qwen3-VL clip classification`

---

### Task 7: Phased GB10 Execution Runbook & Exit Criteria

All GB10 GPU runs require a same-day `go` (or user-approved `override-go`) logged in `notes/gb10-gate.md`. Run `python3 scripts/check_leakage.py --check-all` before Phase 1/3.

#### Phase 0 — Zero-GPU CPU Verification (~2 min, Run Immediately After Task 5)
- [ ] **Step 0A:** Evaluate `Data_stec --debias-video-bg` on **141 labelled** (`results/eval_D1_v5_debias_141_datastec.json`) and **167 curated** (`results/eval_D1_v5_debias_167_datastec.json`) on GB10 CPU (`CUDA_VISIBLE_DEVICES=""`):
  ```bash
  CUDA_VISIBLE_DEVICES="" ~/vlm-lora-venv/bin/python scripts/eval_datastec.py \
    --manifest manifests/datastec_videos.csv \
    --checkpoint checkpoints/temporal_mil_so400m_v2.pt \
    --external-labels results/datastec_external_labels_curated.csv \
    --use-text-prototypes --use-motion-features --debias-video-bg --debias-video-bg-beta 0.7 \
    --train-head --exclude-unknown --cv-folds 5 \
    --out results/eval_D1_v5_debias_167_datastec.json --device cpu
  ```

#### Phase 1 — Pillar 1: Tier-1 `v5` MoE + SOP-Cue A-Branch (~20 min GPU)
- [ ] **Step 1A:** Train `TemporalMILModel` v5 Stage-1 Joint (`--num-experts 4 --moe-balance-weight 0.05 --sop-text-prompts --text-align-weight 0.2 --use-motion-delta --use-bg-delta --domain-film --multiscale --top-k-fracs 0.01,0.03,0.0625,0.125,0.25 --balance-datasets --balance-classes --class-balance-power 0.5`) → `checkpoints/temporal_mil_v5_moe_joint_so400m.pt`.
  *(Note: revert `class_balance_power` from `0.75` back to `0.5` so XD `RoadAccidents` and XD Micro AUC stay at `93.6%+` while MoE + SOP A-branch handle subtle classes!)*
- [ ] **Step 1B:** Evaluate `C1_v5_moe_joint` on UCF (`results/eval_C1_v5_moe_joint_ucf.json`) and XD (`results/eval_C1_v5_moe_joint_xd.json`).

#### Phase 2 — Pillar 3: VERA-Style GraphRAG-Conditioned Guiding Questions (~35–45 min GPU)
- [ ] **Step 2A:** Score UCF test clips with `--prompt-domain vera_decomposed --vera-top-k-questions 3 --vera-agg max --adaptive-clip-zoom --adaptive-decay` into `results/c3_soft_verdicts_v5_vera.jsonl` → `results/eval_C3_v5_vera_ucf.json`.
- [ ] **Step 2B:** Evaluate standalone `C3_v5_vera` AND `max` ensemble with `cctv` + `cctv_subtle` (`results/eval_C3_v5_ens_vera_ucf.json`) on CPU.

#### Phase 3 — Pillar 2: Closed-Loop VLM-to-MIL Pseudo-Label Distillation (~60–90 min GPU, Resumable)
- [ ] **Step 3A:** Generate snippet-level soft pseudo-labels strictly on `ucf_train_kb.csv` weak classes (`Shoplifting,Arson,Burglary,RoadAccidents` — ~250 training videos, zero test overlap verified!):
  ```bash
  ~/vlm-lora-venv/bin/python scripts/generate_train_pseudo_labels.py \
    --train-manifest manifests/ucf_train_kb.csv \
    --forbidden-manifests manifests/ucf_test.csv,manifests/xd_test.csv \
    --classes Shoplifting,Arson,Burglary,RoadAccidents \
    --prompt-domain vera_decomposed --window-s 10.0 --stride-s 6.0 \
    --out-dir cache/pseudo_labels --device cuda:0
  ```
- [ ] **Step 3B:** Train `TemporalMILModel` **v5b** (`--num-experts 4 --sop-text-prompts --text-align-weight 0.2 --pseudo-label-dir cache/pseudo_labels --pseudo-weight 0.5 --pseudo-conf-margin 0.2`) → `checkpoints/temporal_mil_v5b_distill_so400m.pt`.
- [ ] **Step 3C:** Evaluate `C1_v5b_distill` on UCF & XD and `C3_v5b_distill` with cached `vera` + `cctv_subtle` verdicts.

#### Phase 4 — Pillar 4b: `Data_stec` Peak-Zoom VLM Re-Check (~8 min GPU)
- [ ] **Step 4A:** Run `scripts/classify_datastec_vlm.py --only-labelled --peak-zoom --zoom-window-s 8.0 --out results/datastec_vlm_preds_peakzoom.jsonl` on the 141 labelled clips (checking specifically whether peak-zoom catches the brief actions in `NHẢY`, `Fallen_Person`, and `Stealing`).

---

## 5. Exit Criteria Scorecard (v5 vs `eec67ca` Baseline)

| Metric | Baseline (`eec67ca`) | v5 Target |
|---|---:|---:|
| UCF `C1` Tier-1 Micro AUC (`FA/hr`) | `87.62%` (`3.50`) | **`>= 88.5%`** (`<= 4.5 FA/hr`) |
| UCF `C3` Headline Micro AUC / AP | `89.72%` / `41.97%` | **`>= 90.5%`** / **`>= 44.0%`** |
| UCF `C3` Mean-Class VidAUC | `77.59%` | **`>= 80.5%`** |
| UCF `Burglary` C3 VidAUC (VLM gap vs C1) | `67.79%` (`-11.5%`) | **`>= 77.0%`** (`>= -4.0%`) |
| UCF `Shoplifting` VidAUC / PoolAP | `66.63%` / `6.42%` | **`>= 72.0%`** / **`>= 12.0%`** |
| UCF `Arson` VidAUC | `65.18%` | **`>= 73.0%`** |
| UCF `RoadAccidents` VidAUC / PoolAP | `73.81%` / `14.10%` | **`>= 78.0%`** / **`>= 22.0%`** |
| XD `RoadAccidents` VidAUC (overall AUC / AP) | `71.58%` (`93.62%` / `75.68%`) | **`>= 75.0%`** (`>= 93.5%` / `>= 75.5%`) |
| `Data_stec` 167-curated `Stealing` / `Unauthorized_Access` F1 | `0.621` / `0.125` | **`>= 0.78`** / **`>= 0.50`** |
| `Data_stec` 6-Class OOF Macro F1 (167 curated) | `0.583` | **`>= 0.72`** |
| Offline CPU test suite (`python3 -m pytest -q`) | `941 passed` | **100% passing, 0 skipped** |

- [ ] **Final Step:** Log all Phase 0–4 numbers (including any negative findings honestly) in `notes/2026-12-22-v5-research-results.md`, update `report/04c-v3b-and-datastec.md`, regenerate figures, and run `scripts/audit_report_numbers.py`.
