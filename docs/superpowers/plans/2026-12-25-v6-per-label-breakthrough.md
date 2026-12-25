# v6 Per-Label Breakthrough & Vision-RAG Revival — Implementation Plan & Roadway

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Systematically lift every weak and mid-tier label across UCF-Crime (13 classes, targeting `Shoplifting`, `Arson`, `Assault`, `Explosion`, `Burglary`, `RoadAccidents`, `Vandalism`, `Fighting`, `Abuse`), XD-Violence (6 classes, targeting `RoadAccidents`, `Shooting`, `Riot`, `Abuse`), and `Data_stec` (6 S-TEC classes, targeting `Unauthorized_Access`, `Fallen_Person`, `Sleeping_On_Duty`, and restoring `Stealing` on the 167-curated set) while preserving low FA/hr (`<= 3.0`) and activating every pillar of our Vision-RAG + GraphRAG ontology pipeline.

**Architecture:** Stay strictly inside the thesis pipeline: `Frozen SigLIP 2-SO400M → TemporalMILModel (C1) → Vision-RAG FAISS (C2) → 2-Hop GraphRAG + Qwen3SoftVerifier (C3) → Alert Policy Graph / S-TEC Multiclass Head (D1)`. Fix five systemic root causes diagnosed from `v5c` per-video logs and 2024–2026 WS-VAD/VLM-VAD literature: (1) replace majority-anomaly-inverting unweighted video debiasing with **UR-DMU Normal-Anchored Memory + 2nd-order acceleration `Δ²e_t` + Semantic 4-Regime MoE + native-2fps sliding crops**; (2) upgrade `train_kb` VLM distillation to **Class-Conditioned `graphrag_sop.yaml` Temporal Grounding** (UCF + XD `B6`); (3) rebuild **`C2` Vision-RAG FAISS KB** from VLM-verified `v6` A-Branch snippets and activate `w2_rag > 0` in `C3`; (4) add **Motion-ROI 2× Zoom + Low-Light CLAHE + Same-Camera Baseline Frame** and **`val_tune` Prior-Calibrated VERA** to `C3`; (5) upgrade `Data_stec` `D1` with **Dual-Stream Raw+Debiased + Tri-Phase `[Pre, Peak, Post]` + 6-D Pose Physics + UCF Vision-RAG Bridge + MIL-Guided Pairwise VLM Disambiguation**.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, FAISS (`faiss-cpu`), OpenCV, Pillow, NetworkX, PyYAML, `transformers` (`Qwen/Qwen3-VL-8B-Instruct`, `google/siglip2-so400m-patch14-384`), optional lightweight `ultralytics` (`yolo11n-pose` for offline pose-physics caching), `pytest`.

**Baseline Reference (`main` @ `226a041`, 2026-12-25):**
- **UCF-Crime Max-AUC:** `C3_v3b_ens_max` (`89.72%` AUC, `41.97%` AP, `77.59%` MeanCls VidAUC, `7.49 FA/hr`)
- **UCF-Crime Best Balance (`v5c`):** `C3_v5c_replay_sym` (`89.20%` AUC, `41.49%` AP, **`78.31%`** MeanCls VidAUC, **`2.33 FA/hr`**, `962` clips) — `Shoplifting 59.6%/6.6%AP`, `Arson 61.6%/37.6%AP`, `Assault 76.3%`, `Explosion 77.0%`, `Burglary 77.5%`, `RoadAccidents 78.1%/18.8%AP`, `Vandalism 79.2%`, `Abuse 81.2%/0.6%AP`, `Arrest 81.7%`, `Fighting 82.7%`, `Shooting 83.7%`, `Robbery 89.0%`, `Stealing 90.4%`.
- **XD-Violence Record (`v5c` Tier-1 ONLY):** `C1_v5c_distill_all_xd` (**`94.89%`** AUC, **`82.41%`** AP, `81.66%` MeanCls VidAUC, `2.49 FA/hr`) — `RoadAccidents 71.8%/55.2%AP`, `Abuse 79.0%`, `Shooting 80.7%`, `Riot 83.8%`, `Explosion 86.4%`, `Fighting 88.2%`.
- **`Data_stec` (`D1`):** `D1_v3_motion` (141-set: `0.629` Macro F1, `Unauthorized_Access 0.000`, `Fallen 0.571`, `Sleeping 0.667`, `Fighting 0.735`, `Stealing 0.826`, `Normal 0.977`) & `D1_v4_curated` (167-set: `0.583` Macro F1, `Unauthorized_Access 0.125`, `Fallen 0.600`, `Stealing 0.621`).

---

## Global Constraints

- Python 3.10+ compatible: `from __future__ import annotations`; no `StrEnum`.
- Read all CSV/JSON/YAML files with `encoding="utf-8-sig"`; write JSON/NPY artifacts atomically (`.tmp` + `os.replace`, `allow_nan=False`).
- **Zero Test Leakage (Hard Gate):** Run `python3 scripts/check_leakage.py --check-all` before every training/mining/evaluation phase. Class-conditioned VLM pseudo-labeling, semantic MoE routing targets, and SOP text prompts are strictly restricted to `train_kb` — `TemporalMILModel` and `Qwen3SoftVerifier` remain 100% class-blind at test time.
- **Zero Test-Set Hyperparameter Tuning:** Calibrate VERA priors (`configs/vera_priors.json`), C2/C3 fusion weights `(w1, w2, w3)`, and Tier-1 hyperparameters strictly on `ucf_val_tune.csv` / `xd_val_tune.csv` / `ucf_calib_normal.csv`. Inside `Data_stec` 5-fold CV, fit all scalers, PCA/prototype norms, and class weights strictly on `tr_idx`.
- **100% Backward Compatibility:** `TemporalMILModel` defaults (`use_accel_delta=False`, `num_normal_memory=0`, `num_experts=1`), `Qwen3SoftVerifier` defaults, and `eval_datastec.py` defaults must load every legacy `v2`/`v3`/`v3b`/`v4`/`v5`/`v5c` checkpoint and preserve existing CLI behavior when new opt-in flags are unset.
- **Offline CPU Unit Tests:** Every test in `tests/vad_suite/` must pass offline on CPU (`python3 -m pytest -q`) with zero model downloads and zero GPU.
- **GB10 GPU Gate:** Check `nvidia-smi` + `free -h` and log a same-day `go` (or user-approved `override-go`) in `notes/gb10-gate.md` before every GPU launch; never kill foreign compute PIDs.

---

## Review Focus

1. **100%-anomalous or `T <= 2` videos under Normal-Anchored Memory & 2nd-order acceleration `Δ²e_t`:** Subtracting a video's own mean/median inverts `Assault006` (85%), `Arson007` (55%), `Shoplifting031` (47%), and XD `Riot` (100%). The Normal-Anchored Memory Bank (`num_normal_memory > 0`) and `normal_anchored_debias` must never divide by zero, emit NaN/Inf, or invert scores when all frames are anomalous or `T <= 2` (pinned in Tasks 1 & 2).
2. **Class-conditioned pseudo-label leakage & hostile inputs:** `--class-conditioned` in `scripts/generate_train_pseudo_labels.py` must still abort on any overlap with `--forbidden-manifests`, refuse `Normal` rows cleanly, support multi-label XD-Violence (`B6`, `B2`, etc.), and never produce out-of-range `[0, 1]` or NaN targets after relative contrast normalization (pinned in Task 3).
3. **Visual prompting edge cases (static frames, tiny/grayscale frames, 1-frame clips):** `vad/verify/visual_prompt.py` must fall back cleanly to the full/center frame when pixel frame difference is identically zero, handle grayscale/RGBA/small PIL images without crashing CLAHE or resize, and never reorder the prepended baseline frame relative to chronological clip frames (pinned in Task 5).
4. **VERA logit prior calibration edge cases:** `p = 0.0` / `1.0` must clamp safely before `logit(p)` (no `±inf` / `ValueError`), unknown question keys must default to neutral prior `0.0` without crashing, and `scripts/calibrate_vera_priors.py` must enforce a hard forbidden-manifest gate rejecting `ucf_test.csv` / `xd_test.csv` (pinned in Task 6).
5. **`Data_stec` pose-physics & dual-stream missing-dependency / 0-person fallback:** `vad/features/pose_physics.py` must work offline in tests without `ultralytics` installed, return deterministic finite 6-D vectors on 0-person or 1-frame clips, and never leak validation fold statistics during 5-fold OOF CV in `scripts/eval_datastec.py` (pinned in Tasks 7 & 8).

---

## File Structure Map

| Action | File Path | Single Responsibility |
|---|---|---|
| Modify | `vad/models/temporal_mil.py` | Add `use_accel_delta`, UR-DMU `num_normal_memory`, `semantic_moe_routing_loss`, `class_balanced_pseudo_distill_loss` |
| Modify | `scripts/train_temporal_mil.py` | Wire new model flags, native-2fps `pseudo_peak` cropping, semantic MoE routing loss, class-balanced pseudo-loss |
| Modify | `scripts/eval_temporal_mil.py` | Backward-compatible checkpoint loading for `use_accel_delta` & `num_normal_memory`; add `normal_anchored_debias` |
| Modify | `scripts/generate_train_pseudo_labels.py` | Add `--class-conditioned` (`graphrag_sop.yaml` cues, UCF + XD support) & `--relative-norm` |
| Modify | `scripts/mine_rag_kb.py` | Add `--pseudo-label-dir` + `--min-pseudo-score` to mine VLM-verified clean `v6` A-Branch abnormal snippets into FAISS KB |
| Create | `vad/verify/visual_prompt.py` | Motion-ROI 2× dual-view zoom crop, conditional low-light CLAHE, same-camera baseline normal frame prepending |
| Create | `scripts/calibrate_vera_priors.py` | Leakage-guarded `val_tune`/`calib_normal` calibration of per-question VERA normal logit priors -> `configs/vera_priors.json` |
| Modify | `vad/verify/qwen3_soft.py` | Add `vera_priors` logit-debiasing in `score_clip_decomposed` & `baseline_frame_attached` notice in VLM prompts |
| Modify | `scripts/eval_c3_soft_vlm.py` | Wire `--motion-roi-zoom`, `--low-light-clahe`, `--baseline-normal-frame`, `--vera-priors`, and `--adaptive-burst-s` |
| Create | `vad/features/pose_physics.py` | Lightweight 6-D person/skeleton physics feature computation from keypoint tracks + `.npy` atomic cache + optional YOLO11n-Pose runner |
| Modify | `scripts/eval_datastec.py` | Add Dual-Stream Raw+Debiased + Tri-Phase `[Pre, Peak, Post]` pooling, `--pose-physics-dir`, `--rag-bridge-dir`, pairwise VLM override |
| Modify | `scripts/classify_datastec_vlm.py` | Add `--mil-checkpoint` (MIL-guided peak zoom replacing noisy L2 velocity) & `--pairwise-disambiguate` (`Stealing vs Unauthorized_Access`, `Fallen vs Sleeping`) |

---

## Detailed Tasks (TDD, Bite-Sized, Independent Gates)

### Task 1 (Track C1a): Normal-Anchored Memory Bank, 2nd-Order Acceleration `Δ²e_t`, Semantic 4-Regime MoE & Class-Balanced Distillation Losses

**Research Basis:** UR-DMU (AAAI, dual normal/abnormal memory eliminates majority-anomaly inversion), STND-VAD (2025, short-term kinematic jerk `Δ²e_t` for `RoadAccidents`/`Explosion`), GS-MoE (2025, semantic regime specialization fixes `Shoplifting` dilution).

**Files:**
- Modify: `vad/models/temporal_mil.py:51-235,396-421`
- Modify: `scripts/eval_temporal_mil.py:74-95`
- Test: `tests/vad_suite/test_temporal_mil.py`

**Interfaces:**
- Consumes: `vad.datasets.xd_violence.UNIFIED_CLASSES` (for regime mapping indices).
- Produces:
  - `TemporalMILModel(..., use_accel_delta: bool = False, num_normal_memory: int = 0)`
  - `model.normal_memory_loss(x: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor`
  - `SEMANTIC_REGIME_MAP: dict[str, int]` (4 regimes: `0=violent_motion`, `1=covert_property`, `2=hazard_flash`, `3=kinematic_prolonged`)
  - `semantic_moe_routing_loss(gates: torch.Tensor, class_multihot: torch.Tensor, class_names: Sequence[str], mask: torch.Tensor | None = None, logits: torch.Tensor | None = None, top_k_frac: float = 0.25) -> torch.Tensor`
  - `class_balanced_pseudo_distill_loss(logits: torch.Tensor, pseudo_targets: torch.Tensor, pseudo_mask: torch.Tensor, sample_weights: torch.Tensor | None = None, conf_margin: float = 0.2) -> torch.Tensor`
  - Updated `load_mil_checkpoint` in `scripts/eval_temporal_mil.py` reading `use_accel_delta` (default `False`) and `num_normal_memory` (default `0`).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_temporal_mil.py`**

```python
def test_accel_delta_and_normal_memory_shapes_and_short_edge_cases():
    model = TemporalMILModel(
        in_dim=32, hidden_dim=16, num_layers=1, num_heads=2,
        use_motion_delta=True, use_accel_delta=True, num_normal_memory=8, num_experts=4,
    )
    for t_len in (1, 2, 12):
        x = F.normalize(torch.randn(2, t_len, 32), p=2, dim=-1)
        mask = torch.ones(2, t_len, dtype=torch.bool)
        logits, aligned = model(x, mask=mask)
        assert logits.shape == (2, t_len)
        assert aligned.shape == (2, t_len, 32)
        assert torch.isfinite(logits).all() and torch.isfinite(aligned).all()
        mem_loss = model.normal_memory_loss(x, torch.tensor([0.0, 1.0]), mask=mask)
        assert torch.isfinite(mem_loss) and mem_loss.ndim == 0

def test_normal_memory_does_not_invert_all_anomalous_video():
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, num_normal_memory=4)
    # Normal memory prototypes near +e0; video is 100% anomalous near -e0
    with torch.no_grad():
        model.normal_memory.zero_()
        model.normal_memory[:, 0] = 1.0
    x_abn = torch.zeros(1, 10, 16)
    x_abn[:, :, 0] = -1.0
    x_norm = torch.zeros(1, 10, 16)
    x_norm[:, :, 0] = 1.0
    dev_abn = model.compute_normal_memory_deviation(x_abn)
    dev_norm = model.compute_normal_memory_deviation(x_norm)
    assert dev_abn.norm(dim=-1).mean() > dev_norm.norm(dim=-1).mean() + 0.5

def test_semantic_moe_routing_loss_and_class_balanced_pseudo_loss():
    gates = torch.tensor([[[0.9, 0.05, 0.03, 0.02]] * 6, [[0.02, 0.9, 0.05, 0.03]] * 6], requires_grad=True)
    names = ["Normal", "Fighting", "Shoplifting", "Arson", "RoadAccidents"]
    mh = torch.tensor([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=torch.float32)
    loss_good = semantic_moe_routing_loss(gates, mh, names)
    loss_bad = semantic_moe_routing_loss(gates.flip(0), mh, names)
    assert loss_good < loss_bad
    loss_good.backward()
    assert gates.grad is not None and torch.isfinite(gates.grad).all()

    logits = torch.zeros(2, 4, requires_grad=True)
    pseudo = torch.tensor([[0.95, 0.5, 0.05, 0.5], [0.95, 0.5, 0.05, 0.5]])
    pmask = torch.ones(2, 4, dtype=torch.bool)
    sw = torch.tensor([1.0, 4.0])
    l_bal = class_balanced_pseudo_distill_loss(logits, pseudo, pmask, sample_weights=sw, conf_margin=0.2)
    assert torch.isfinite(l_bal) and l_bal > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_temporal_mil.py -k "accel_delta or normal_memory or semantic_moe" -v`  
Expected: FAIL (`TypeError: unexpected keyword argument 'use_accel_delta'` / `ImportError`).

- [ ] **Step 3: Implement in `vad/models/temporal_mil.py` and `scripts/eval_temporal_mil.py`**

  - In `TemporalMILModel.__init__`:
    - Add `use_accel_delta: bool = False`: creates `self.accel_proj` (`Linear(in_dim, hidden_dim) + LayerNorm + GELU + Dropout`) + `self.accel_gate = nn.Parameter(torch.tensor(0.15))`. In `forward`, compute `accel = zeros_like(x)`; for `T > 2`, `accel[:, 1:-1] = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]`, and fuse `h = h + self.accel_gate * self.accel_proj(accel)`.
    - Add `num_normal_memory: int = 0` (`>= 0`): creates `self.normal_memory = nn.Parameter(F.normalize(torch.randn(num_normal_memory, in_dim), p=2, dim=-1))`, `self.mem_proj` (`Linear(in_dim, hidden_dim) + LayerNorm + GELU + Dropout`), `self.mem_gate = nn.Parameter(torch.tensor(0.2))`.
    - Helper `compute_normal_memory_deviation(x)` computes `m = F.normalize(self.normal_memory, p=2, dim=-1)`, `attn = F.softmax((x @ m.T) / 0.1, dim=-1)`, `recon = attn @ m`, and returns `x - recon` (zero for normal frames matching prototypes, large even when 100% of video is anomalous!).
    - Helper `normal_memory_loss(x, labels, mask=None)`: on normal videos (`labels < 0.5`) pull `recon` close to `x` (`mean(1 - cos(x, recon))`) + prototype diversity penalty `mean((m @ m.T - I)^2)` so slots don't collapse; on abnormal videos push top-10% anomalous frames away from `normal_memory` (`relu(cos(x, recon) - 0.3)` margin loss).
  - Add `SEMANTIC_REGIME_MAP`:
    - Regime `0` (violent/motion): `Fighting`, `Assault`, `Abuse`, `Riot`, `Shooting`, `Robbery`
    - Regime `1` (covert/property): `Shoplifting`, `Stealing`, `Burglary`, `Vandalism`
    - Regime `2` (hazard/flash): `Arson`, `Explosion`
    - Regime `3` (kinematic/prolonged): `RoadAccidents`, `Arrest`
  - Implement `semantic_moe_routing_loss(...)`: on abnormal videos with valid regime target, pool router `gates` over top-`top_k_frac` scoring snippets (if `logits` given, else mean over valid tokens) and compute cross-entropy against the video's regime distribution (multi-label safe). Requires `gates.shape[-1] == 4` or skips cleanly with `0.0`.
  - Implement `class_balanced_pseudo_distill_loss(...)`: per-sample confidence-masked BCE weighted by `sample_weights` (defaults to uniform `1.0`, so `sample_weights=None` reduces identically to `pseudo_label_distill_loss`).
  - Update `load_mil_checkpoint` in `scripts/eval_temporal_mil.py` to read `use_accel_delta` and `num_normal_memory` from `cfg` with defaults `False` and `0`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `python3 -m pytest tests/vad_suite/test_temporal_mil.py tests/vad_suite/test_eval_temporal_mil.py -v`  
Expected: PASS (all existing + new tests green, backward-compatible with legacy checkpoints).

- [ ] **Step 5: Commit**

```bash
git add vad/models/temporal_mil.py scripts/eval_temporal_mil.py tests/vad_suite/test_temporal_mil.py
git commit -m "feat(mil): add normal-anchored memory, 2nd-order accel delta, semantic MoE, and class-balanced pseudo loss"
```

---

### Task 2 (Track C1b): Native-2fps Peak-Centered Sliding Crops & Non-Inverting Normal-Anchored Inference Debiasing

**Research Basis:** Prevents `max_len=256` from compressing 543 s videos down to `0.47 fps` (which erases 1–3 s `RoadAccidents`, `Abuse`, `Explosion`, `Shoplifting` bursts) and adds `normal_anchored_debias` so long-duration anomalies (`Arson007` 55%, `Assault006` 85%, XD `Riot` 100%) are never inverted.

**Files:**
- Modify: `scripts/train_temporal_mil.py:270-363,399-420,460-719`
- Modify: `scripts/eval_temporal_mil.py:63-165`
- Test: `tests/vad_suite/test_joint_temporal_mil.py`, `tests/vad_suite/test_eval_temporal_mil.py`

**Interfaces:**
- Consumes: Task 1's `TemporalMILModel(..., use_accel_delta, num_normal_memory)`, `normal_memory_loss`, `semantic_moe_routing_loss`, `class_balanced_pseudo_distill_loss`.
- Produces:
  - `CachedVideoDataset(..., crop_mode: str = "uniform")` (`"uniform"` | `"pseudo_peak"`)
  - CLI flags in `scripts/train_temporal_mil.py`: `--use-accel-delta`, `--num-normal-memory`, `--normal-memory-weight`, `--semantic-moe-weight`, `--crop-mode`, `--pseudo-class-balance`
  - `normal_anchored_debias(embs: np.ndarray, normal_anchor: np.ndarray | None, beta: float = 0.5, video_normal_frac: float = 0.3) -> np.ndarray` in `scripts/eval_temporal_mil.py` (when `normal_anchor` prototypes `(M, D)` are provided, estimates background from the `video_normal_frac` frames closest to `normal_anchor`, falling back to nearest `normal_anchor` prototype if all frames are distant!).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_joint_temporal_mil.py` and `tests/vad_suite/test_eval_temporal_mil.py`**

```python
def test_pseudo_peak_crop_preserves_native_2fps_burst_in_long_video(tmp_path):
    # 600-token video (300s @ 2fps) with a 4-token (2s) burst at indices 410..413
    # crop_mode="pseudo_peak" with max_len=256 must return a contiguous 256-token slice containing 410..413
    ...

def test_normal_anchored_debias_prevents_majority_anomaly_inversion():
    normal_proto = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    # 80% anomalous video (vectors near [0, 1, 0, 0]) + 20% normal ([1, 0, 0, 0])
    embs = np.vstack([np.tile([0.0, 1.0, 0.0, 0.0], (80, 1)), np.tile([1.0, 0.0, 0.0, 0.0], (20, 1))]).astype(np.float32)
    out = normal_anchored_debias(embs, normal_anchor=normal_proto, beta=0.5, video_normal_frac=0.3)
    # Anomalous frames must stay far from normal_proto (dot < 0.2), NOT get subtracted away!
    assert float((out[:80] @ normal_proto.T).mean()) < 0.2
    assert np.isfinite(out).all()
```

- [ ] **Step 2: Run tests to verify RED**

Run: `python3 -m pytest tests/vad_suite/test_joint_temporal_mil.py tests/vad_suite/test_eval_temporal_mil.py -k "pseudo_peak or normal_anchored_debias" -v`  
Expected: FAIL.

- [ ] **Step 3: Implement in `scripts/train_temporal_mil.py` and `scripts/eval_temporal_mil.py`**

  - In `CachedVideoDataset.__getitem__`: when `crop_mode == "pseudo_peak"` and `self.training` and `n > self.max_len`:
    - If `has_pseudo` and `(pseudo_arr >= 0.7).any()`: with prob `0.75`, center a **contiguous native-resolution slice** `[s, s + max_len]` around a random confident peak index (jittered by `±max_len // 4`); with prob `0.25`, take a random contiguous slice (hard negative context).
    - Otherwise (normal videos or no confident pseudo peak): take a random contiguous slice of length `max_len` (50%) or uniform binned subsample (50%) so global context is also preserved.
  - Add `"accel_proj."`, `"accel_gate"`, `"normal_memory"`, `"mem_proj."`, `"mem_gate"` to `_OPTIONAL_WARMSTART_PREFIXES`.
  - In training loop: compute per-sample inverse-frequency `pseudo_sample_weights` when `--pseudo-class-balance` is set, add `normal_memory_weight * model.normal_memory_loss(...)` when `num_normal_memory > 0`, and add `semantic_moe_weight * semantic_moe_routing_loss(...)` when `num_experts == 4` and `semantic_moe_weight > 0`. Save `use_accel_delta` and `num_normal_memory` into `ckpt["config"]`.
  - In `scripts/eval_temporal_mil.py`: implement `normal_anchored_debias(...)` and allow `score_embeddings_mil` to use `model.normal_memory` automatically when `debias_beta == 0.0` (since the model handles normal-anchored deviation internally) or via `--normal-anchor-debias` for legacy checkpoints.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `python3 -m pytest tests/vad_suite/test_joint_temporal_mil.py tests/vad_suite/test_eval_temporal_mil.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/train_temporal_mil.py scripts/eval_temporal_mil.py tests/vad_suite/test_joint_temporal_mil.py tests/vad_suite/test_eval_temporal_mil.py
git commit -m "feat(train): add native-2fps pseudo_peak crops, normal-anchored debiasing, and v6 MIL training flags"
```

---

### Task 3 (Track P2): Class-Conditioned `graphrag_sop.yaml` Teacher & Within-Video Relative Calibration for `train_kb` Pseudo-Labels

**Research Basis:** TPWNG (CVPR 2024), Ex-VAD (ICML 2025), and Holmes-VAU (CVPR 2025) — using the **known training-video class label** + SOP behavioral differentiators strictly during `train_kb` pseudo-label generation eliminates `"No"` bias on `Shoplifting`, `Arson`, `Burglary`, and XD `RoadAccidents` (`B6`) while keeping inference 100% class-blind.

**Files:**
- Modify: `scripts/generate_train_pseudo_labels.py:85-352`
- Test: `tests/vad_suite/test_generate_train_pseudo_labels.py`

**Interfaces:**
- Consumes: `configs/graphrag_sop.yaml`, `vad.datasets.xd_violence.parse_xd_filename_labels`, `vad.verify.qwen3_soft.Qwen3SoftVerifier`.
- Produces:
  - `build_class_conditioned_prompt(class_names: Sequence[str], sop_yaml_path: Path) -> tuple[str, str]` returning `(system_prompt, user_prompt)` tailored to the known training class(es) with `visual_cues` + `confused_with` differentiators.
  - `calibrate_within_video_pseudo_scores(raw_scores: np.ndarray, baseline_q: float = 0.25, gain: float = 2.0) -> np.ndarray`: computes logit contrast against the video's own `baseline_q` quantile clip (only when `len(raw_scores) >= 3` and `max(raw_scores) >= 0.20` so genuinely dead videos aren't hallucinated) and maps cleanly back into `[0, 1]`.
  - CLI flags: `--class-conditioned`, `--sop-yaml`, `--relative-norm`, plus full `xd_violence` manifest support (`--classes RoadAccidents,Shooting,Abuse` matches XD `B6`, `B2`, `B5` via `parse_xd_filename_labels`).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_generate_train_pseudo_labels.py`**

```python
def test_class_conditioned_prompt_injects_sop_cues_and_rejects_normal():
    sys_p, usr_p = build_class_conditioned_prompt(["Shoplifting"], DEFAULT_SOP_YAML)
    assert "Shoplifting" in usr_p and "concealing merchandise" in usr_p.lower()
    assert "Normal_Shopping" in usr_p or "normal shopping" in usr_p.lower()
    with pytest.raises(ValueError):
        build_class_conditioned_prompt(["Normal"], DEFAULT_SOP_YAML)

def test_filter_rows_supports_xd_violence_multilabel_classes():
    rows = [
        {"video_id": "v=abc__label_B6-0-0", "dataset": "xd_violence", "labels": "RoadAccidents"},
        {"video_id": "v=def__label_A", "dataset": "xd_violence", "labels": "Normal"},
        {"video_id": "v=ghi__label_B1-B2-0", "dataset": "xd_violence", "labels": "Fighting|Shooting"},
    ]
    sel = filter_rows_by_classes(rows, "RoadAccidents,Shooting")
    assert [r["video_id"] for r in sel] == ["v=abc__label_B6-0-0", "v=ghi__label_B1-B2-0"]

def test_within_video_relative_calibration_sharpens_subtle_peaks_safely():
    raw = np.array([0.08, 0.10, 0.09, 0.35, 0.42, 0.11], dtype=np.float32)
    cal = calibrate_within_video_pseudo_scores(raw, baseline_q=0.25, gain=1.5)
    assert cal.shape == raw.shape and np.isfinite(cal).all()
    assert 0.0 <= float(cal.min()) and float(cal.max()) <= 1.0
    assert float(cal[4]) > 0.70 and float(cal[0]) < 0.35
    # Dead/flat low video stays low
    flat = np.array([0.05, 0.06, 0.05, 0.06], dtype=np.float32)
    assert float(calibrate_within_video_pseudo_scores(flat).max()) < 0.5
```

- [ ] **Step 2: Run tests to verify RED**

Run: `python3 -m pytest tests/vad_suite/test_generate_train_pseudo_labels.py -k "class_conditioned or xd_violence or relative_calibration" -v`  
Expected: FAIL.

- [ ] **Step 3: Implement in `scripts/generate_train_pseudo_labels.py`**

  - Add `infer_video_classes(row) -> list[str]` handling both UCF prefixes and XD `labels` column / `parse_xd_filename_labels`. Update `filter_rows_by_classes` to match if ANY active class is in `wanted` (skipping pure `Normal`).
  - Implement `build_class_conditioned_prompt` reading `configs/graphrag_sop.yaml` (`utf-8-sig`) and building a focused temporal-localization Yes/No prompt telling Qwen3-VL the known training-video event type(s), visual cues, and normal-activity differentiator.
  - Implement `calibrate_within_video_pseudo_scores` in logit space (`logit(p) - quantile(logit(p), baseline_q)` scaled by `gain` with safe clamping to `[1e-4, 1 - 1e-4]`).
  - Ensure `assert_no_manifest_overlap` STILL runs unconditionally before any scoring when `--class-conditioned` is enabled, and log `"mode": "class_conditioned"` in the resumable verdict JSONL so old blind caches never mix silently with class-conditioned caches!

- [ ] **Step 4: Run tests to verify GREEN**

Run: `python3 -m pytest tests/vad_suite/test_generate_train_pseudo_labels.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/generate_train_pseudo_labels.py tests/vad_suite/test_generate_train_pseudo_labels.py
git commit -m "feat(train): add class-conditioned SOP teacher and relative calibration for UCF+XD pseudo-labels"
```

---

### Task 4 (Track C2): VLM-Verified Vision-RAG FAISS KB Mining (`w2_rag > 0` Activation)

**Research Basis:** MissionGNN (AAAI 2025) + UR-DMU — clean abnormal prototypes mined from VLM-verified `train_kb` timestamps (using `v6` A-Branch SOP-aligned embeddings) replace noisy MIL-only peak mining, enabling genuine `w2_rag > 0` fusion in `C2`/`C3` and accurate 2-Hop GraphRAG context routing.

**Files:**
- Modify: `scripts/mine_rag_kb.py:75-269`
- Test: `tests/vad_suite/test_rag_store.py` (or `tests/vad_suite/test_c2_c3_scripts.py`)

**Interfaces:**
- Consumes: `cache/pseudo_labels_v6_cc/<video_id>.npy` (from Task 3) and `v6` `TemporalMILModel` A-Branch embeddings (from Tasks 1–2).
- Produces:
  - `mine_rag_knowledge_base(..., pseudo_label_dir: str | Path | None = None, min_pseudo_score: float = 0.75, pseudo_blend: float = 0.7)`
  - CLI flags in `scripts/mine_rag_kb.py`: `--pseudo-label-dir`, `--min-pseudo-score`, `--pseudo-blend`.

- [ ] **Step 1: Write failing test in `tests/vad_suite/test_c2_c3_scripts.py`**

```python
def test_mine_rag_kb_uses_vlm_pseudo_labels_to_localize_clean_anomaly_peaks(tmp_path):
    # Video where MIL peak is at t=5s (spurious) but VLM pseudo-label peak is at t=40s (0.95)
    # Mining with pseudo_label_dir + pseudo_blend=0.8 must select the t=40s window!
    ...
```

- [ ] **Step 2: Run test to verify RED**

Run: `python3 -m pytest tests/vad_suite/test_c2_c3_scripts.py -k "vlm_pseudo_labels" -v`  
Expected: FAIL.

- [ ] **Step 3: Implement in `scripts/mine_rag_kb.py`**

  - When `pseudo_label_dir` is provided and `<vid>.npy` exists with matching length `T` and finite `[0, 1]` values: blend `mine_scores = (1.0 - pseudo_blend) * probs + pseudo_blend * pseudo_arr` before calling `mine_peak_windows(mine_scores, ...)` and pooling `feat[s_idx:e_idx]` weighted by `mine_scores`.
  - Also pass `domain_id` cleanly (`0` for `ucf_crime`, `1` for `xd_violence` if `num_domains > 0`) and `debias_beta=0.0` when checkpoint has `num_normal_memory > 0`.
  - Keep strict `forbidden` test-manifest overlap check intact.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `python3 -m pytest tests/vad_suite/test_c2_c3_scripts.py tests/vad_suite/test_rag_store.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/mine_rag_kb.py tests/vad_suite/test_c2_c3_scripts.py
git commit -m "feat(rag): mine VLM-verified pseudo-labeled A-branch key-snippets for Vision-RAG FAISS KB"
```

---

### Task 5 (Track C3a): Visual Prompting — Motion-ROI 2× Dual-View Zoom, Low-Light CLAHE & Same-Camera Baseline Normal Frame

**Research Basis:** Motion-as-Prompt (2026), MoG-VLM (2026), GridVAD / O-VAD (ECCV 2026), STPrompt (ACM MM 2024), AnomalyRuler (2024) — makes tiny `Shoplifting` hands, distant `Arson` flames, small `Shooting` handguns, dark `Burglary` interiors, and brief `RoadAccidents` legible to Qwen3-VL-8B with `< 2 ms` CPU preprocessing per clip.

**Files:**
- Create: `vad/verify/visual_prompt.py`
- Modify: `vad/verify/qwen3_soft.py:526-722`
- Modify: `scripts/eval_c3_soft_vlm.py:74-93,157-503`
- Test: `tests/vad_suite/test_visual_prompt.py` (new), `tests/vad_suite/test_qwen3_soft.py`

**Interfaces:**
- Consumes: Decoded `PIL.Image` clip frames and video Tier-1 scores `s_temp`.
- Produces:
  - `find_motion_roi_box(frames: Sequence[Image.Image], pad_frac: float = 0.25, min_side_frac: float = 0.30) -> tuple[int, int, int, int]` (returns `(x0, y0, x1, y1)` pixel box over active frame-difference saliency; falls back to centered 50% crop when motion is identically zero or `len(frames) < 2`).
  - `enhance_low_light_clahe(frame: Image.Image, luma_thresh: float = 45.0, clip_limit: float = 2.5) -> Image.Image` (applies LAB-L channel CLAHE *only* when mean luminance `< luma_thresh`; returns RGB unchanged on bright frames).
  - `make_dual_view_motion_frame(frame: Image.Image, roi_box: tuple[int, int, int, int], max_side: int = 640) -> Image.Image` (composites full frame with thin red ROI outline on left + 2× zoomed ROI crop on right).
  - `pick_baseline_normal_timestamp(snippet_scores: np.ndarray, sample_fps: float, clip_start_s: float, clip_end_s: float) -> float | None` (returns timestamp of lowest-scoring snippet outside `[clip_start_s - 2, clip_end_s + 2]`, or `None` if clip covers entire video).
  - `Qwen3SoftVerifier.score_clip(..., has_baseline_frame: bool = False)` and CLI flags `--motion-roi-zoom`, `--low-light-clahe`, `--baseline-normal-frame` in `scripts/eval_c3_soft_vlm.py`.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_visual_prompt.py`**

```python
def test_find_motion_roi_box_localizes_small_moving_patch_and_handles_static():
    # 200x200 black frames with a 20x20 moving white square at (150, 140)
    frames = []
    for i in range(4):
        arr = np.zeros((200, 200, 3), dtype=np.uint8)
        arr[140:160, 140 + i * 5 : 160 + i * 5] = 255
        frames.append(Image.fromarray(arr))
    x0, y0, x1, y1 = find_motion_roi_box(frames)
    assert x0 <= 140 and x1 >= 175 and y0 <= 140 and y1 >= 160
    # Static identical frames must fall back safely without crash
    static = [Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))] * 3
    bx0, by0, bx1, by1 = find_motion_roi_box(static)
    assert bx1 > bx0 and by1 > by0

def test_low_light_clahe_brightens_dark_only_and_handles_grayscale():
    dark = Image.fromarray(np.full((64, 64, 3), 18, dtype=np.uint8))
    dark_arr = np.array(dark)
    dark_arr[20:40, 20:40] = 32
    out_dark = enhance_low_light_clahe(Image.fromarray(dark_arr), luma_thresh=45.0)
    assert np.array(out_dark).std() > dark_arr.std()
    bright = Image.fromarray(np.full((64, 64, 3), 180, dtype=np.uint8))
    assert np.array_equal(np.array(enhance_low_light_clahe(bright, luma_thresh=45.0)), np.array(bright))
    gray = Image.fromarray(np.full((32, 32), 20, dtype=np.uint8), mode="L")
    assert enhance_low_light_clahe(gray).mode == "RGB"

def test_make_dual_view_and_baseline_timestamp():
    img = Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8))
    comp = make_dual_view_motion_frame(img, (100, 80, 180, 160), max_side=512)
    assert comp.width > comp.height and max(comp.size) <= 512
    scores = np.array([0.05, 0.1, 0.9, 0.95, 0.8, 0.2, 0.02])
    ts = pick_baseline_normal_timestamp(scores, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0)
    assert ts == pytest.approx(0.5) or ts == pytest.approx(6.5)
```

- [ ] **Step 2: Run test to verify RED**

Run: `python3 -m pytest tests/vad_suite/test_visual_prompt.py -v`  
Expected: FAIL (`ModuleNotFoundError: No module named 'vad.verify.visual_prompt'`).

- [ ] **Step 3: Implement `vad/verify/visual_prompt.py` and wire into `vad/verify/qwen3_soft.py` + `scripts/eval_c3_soft_vlm.py`**

  - Implement the 4 pure functions in `vad/verify/visual_prompt.py` using OpenCV/PIL/NumPy. Convert non-RGB frames via `.convert("RGB")`.
  - In `Qwen3SoftVerifier`: accept optional `has_baseline_frame: bool = False` in `score_clip` / `score_clip_decomposed` — when `True`, prepend a single line to the user prompt: `"Note: Image 1 is the normal baseline view of this same camera; Images 2..N are the chronological candidate event (with full context + zoomed motion ROI if side-by-side). Judge whether a real anomalous change occurs relative to Image 1."`
  - In `scripts/eval_c3_soft_vlm.py`: add opt-in CLI flags `--motion-roi-zoom`, `--low-light-clahe`, `--baseline-normal-frame` (all default `False` for 100% backward compatibility). Apply CLAHE → Motion-ROI Dual-View → optional baseline prepend right before calling `verifier.score_clip(...)`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `python3 -m pytest tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_qwen3_soft.py tests/vad_suite/test_c2_c3_scripts.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add vad/verify/visual_prompt.py vad/verify/qwen3_soft.py scripts/eval_c3_soft_vlm.py tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_qwen3_soft.py
git commit -m "feat(vlm): add motion-ROI 2x dual-view zoom, low-light CLAHE, and same-camera baseline prompting"
```

---

### Task 6 (Track C3b): `val_tune`-Calibrated VERA Question Priors (Eliminates Multi-Question FP Inflation)

**Research Basis:** VERA (CVPR 2025) — subtracting each guiding question's measured normal-scene logit prior `μ_normal(q)` (calibrated strictly on `ucf_val_tune.csv` normal videos, zero test leakage!) prevents `max_q` from accumulating false-positive `"Yes"` bias on dark `Burglary` / `Shoplifting` scenes while keeping VERA's `+8%` lift on `Fighting` and `+4%` lift on `Arson`.

**Files:**
- Create: `scripts/calibrate_vera_priors.py`
- Modify: `vad/verify/qwen3_soft.py:571-686`
- Modify: `scripts/eval_c3_soft_vlm.py:157-503`
- Test: `tests/vad_suite/test_prompt_domain.py`, `tests/vad_suite/test_qwen3_soft.py`

**Interfaces:**
- Consumes: `VERA_BASE_QUESTIONS`, `Qwen3SoftVerifier`, `manifests/ucf_val_tune.csv` (normal videos only) + forbidden test manifests.
- Produces:
  - `load_vera_priors(path: str | Path) -> dict[str, float]` (question key -> normal-scene median logit offset).
  - `Qwen3SoftVerifier(..., vera_priors: dict[str, float] | None = None)`: inside `score_clip_decomposed`, adjusts each question's logit difference `(ly - ln) - prior_offset(q)` before sigmoid & `max`/`noisy_or` aggregation (unknown keys default to `0.0`).
  - `scripts/calibrate_vera_priors.py --val-manifest manifests/ucf_val_tune.csv --forbidden-manifests manifests/ucf_test.csv,manifests/xd_test.csv --out configs/vera_priors.json`.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_qwen3_soft.py` and `tests/vad_suite/test_prompt_domain.py`**

```python
def test_vera_prior_subtraction_suppresses_biased_question_safely():
    # Question 1 has positive bias (+2.0 logit even on normal frames), calibrated prior=+2.0 -> neutral 0.5
    # Question 2 has no bias (prior=0.0) and strong signal (+3.0) -> 0.95
    priors = {"intrusion_night": 2.0, "fire_explosion": 0.0}
    ...
    # Unknown question key falls back to 0.0; extreme logits clamp cleanly without NaN/Inf

def test_calibrate_vera_priors_blocks_test_manifest_leakage(tmp_path):
    # Running calibrate_vera_priors with a video_id overlapping ucf_test.csv raises RuntimeError
    ...
```

- [ ] **Step 2: Run tests to verify RED**

Run: `python3 -m pytest tests/vad_suite/test_qwen3_soft.py tests/vad_suite/test_prompt_domain.py -k "vera_prior" -v`  
Expected: FAIL.

- [ ] **Step 3: Implement `scripts/calibrate_vera_priors.py` and wire `vera_priors` into `vad/verify/qwen3_soft.py` + `scripts/eval_c3_soft_vlm.py`**

  - In `vad/verify/qwen3_soft.py`: return `(key, question)` pairs from an internal helper `_build_graphrag_guiding_items(...)` (keeping `build_graphrag_guiding_questions` signature unchanged!). Subtract `float(self.vera_priors.get(key, 0.0))` from `(ly - ln)` before `yes_no_probability`.
  - In `scripts/calibrate_vera_priors.py`: enforce `assert_no_manifest_overlap` against `ucf_test.csv,xd_test.csv`, sample `N` normal clips (default `40`) from `--val-manifest` normal videos, record `median(ly - ln)` per `VERA_BASE_QUESTIONS` key, and write `configs/vera_priors.json` atomically.
  - Wire `--vera-priors` in `scripts/eval_c3_soft_vlm.py`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `python3 -m pytest tests/vad_suite/test_qwen3_soft.py tests/vad_suite/test_prompt_domain.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/calibrate_vera_priors.py vad/verify/qwen3_soft.py scripts/eval_c3_soft_vlm.py tests/vad_suite/test_qwen3_soft.py tests/vad_suite/test_prompt_domain.py
git commit -m "feat(vlm): add leakage-guarded val_tune VERA logit prior calibration"
```

---

### Task 7 (Track D1a): `Data_stec` Dual-Stream Raw+Debiased, Tri-Phase `[Pre, Peak, Post]`, 6-D Pose Physics & UCF Vision-RAG Prototype Bridge

**Research Basis:** Directly resolves the `v4`/`v5` `Data_stec` paradox: static-posture classes (`Sleeping_On_Duty`, `Normal`) need raw embeddings while nighttime domain-confounded classes (`Stealing` vs `Unauthorized_Access`) need background-debiased + cross-dataset `UCF Burglary` RAG prototypes, and `Fallen_Person` vs `Sleeping_On_Duty` is mathematically separated by Tri-Phase state transition + 6-D skeleton physics (2025 CCTV fall-detection SOTA).

**Files:**
- Create: `vad/features/pose_physics.py` (and `vad/features/__init__.py`)
- Modify: `scripts/eval_datastec.py:175-315,500-1052`
- Test: `tests/vad_suite/test_pose_physics.py` (new), `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Consumes: Cached SigLIP 2 embeddings `(T, D)`, `v6` MIL scores `probs`, optional `cache/pose_physics/<video_id>.npy`, optional `index/rag_so400m_v6` FAISS KB (`MultimodalRAGStore`).
- Produces:
  - `compute_pose_physics_from_tracks(tracks: Sequence[dict], fps: float) -> np.ndarray` returning finite 6-D float32 `[max_torso_tilt_rad, max_downward_hip_vel, aspect_drop_ratio, post_drop_still_frac, head_slump_still_frac, multiperson_prox_vel]`.
  - `triphase_pool_video_embedding(embs: np.ndarray, mil_probs: np.ndarray) -> np.ndarray` returning `(4*D,)` `[e_pre, e_peak, e_post, e_post - e_pre]` around `argmax(mil_probs)`.
  - `compute_rag_bridge_features(embs: np.ndarray, mil_probs: np.ndarray, rag_store: MultimodalRAGStore, bridge_classes: Sequence[str] = ("Burglary", "Stealing", "Fighting", "Assault")) -> np.ndarray` returning `(len(bridge_classes),)` mean top-5 cosine similarity against UCF Vision-RAG KB class prototypes.
  - CLI flags in `scripts/eval_datastec.py`: `--dual-stream-bg` (keeps raw mean + debiased peak/triphase!), `--triphase-pool`, `--pose-physics-dir`, `--rag-bridge-dir`.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_pose_physics.py` and `tests/vad_suite/test_eval_datastec.py`**

```python
def test_pose_physics_separates_fall_from_sleeping_and_handles_empty():
    # Track A (Fall): upright -> rapid hip drop -> horizontal motionless
    # Track B (Sleeping): seated slumped motionless throughout
    f_fall = compute_pose_physics_from_tracks(fall_tracks, fps=2.0)
    f_sleep = compute_pose_physics_from_tracks(sleep_tracks, fps=2.0)
    assert f_fall.shape == (6,) and f_sleep.shape == (6,)
    assert f_fall[1] > f_sleep[1] + 0.2  # max downward hip velocity
    assert f_fall[2] > f_sleep[2] + 0.2  # aspect-ratio drop
    assert f_sleep[4] > f_fall[4]        # sustained head-slump stillness
    # Empty 0-person tracks -> deterministic finite zeros
    f_empty = compute_pose_physics_from_tracks([], fps=2.0)
    assert f_empty.shape == (6,) and np.isfinite(f_empty).all()

def test_triphase_pool_captures_pre_to_post_state_change():
    # Standing (t=0..4) -> Fall (t=5..6) -> Lying (t=7..11) vs Static (all identical)
    ...
    assert np.linalg.norm(tri_fall[3 * d :]) > np.linalg.norm(tri_static[3 * d :]) + 0.5
```

- [ ] **Step 2: Run tests to verify RED**

Run: `python3 -m pytest tests/vad_suite/test_pose_physics.py tests/vad_suite/test_eval_datastec.py -k "pose_physics or triphase or rag_bridge" -v`  
Expected: FAIL.

- [ ] **Step 3: Implement `vad/features/pose_physics.py` and wire into `scripts/eval_datastec.py`**

  - In `vad/features/pose_physics.py`: implement pure-NumPy `compute_pose_physics_from_tracks` (no GPU/ultralytics required for unit tests), atomic `.npy` cache helpers (`load_pose_physics` / `save_pose_physics`), and an optional lazy `extract_pose_physics_yolo(video_path, sample_fps=2.0)` that uses `yolo11n-pose.pt` if `ultralytics` is installed (and raises a clear `RuntimeError` if called without `ultralytics`, never fabricates!).
  - In `scripts/eval_datastec.py`:
    - Implement `triphase_pool_video_embedding` (splits video around peak `p_idx = argmax(mil_probs)` into `[0:p_idx]`, `[p_idx-2:p_idx+3]`, `[p_idx+1:]`, with safe `T <= 2` fallbacks).
    - When `--dual-stream-bg` is set: concatenate raw mean embedding (`mean(raw_embs)`) with debiased attention-pooled embedding (`attention_pool(debias(embs, beta), probs)`) so `Sleeping_On_Duty` retains static scene/posture while `Stealing`/`Unauthorized_Access` get camera-debiased action descriptors.
    - Standardize `pose_physics` and `rag_bridge` features strictly inside each CV training fold (`tr_idx` mean/std only!).

- [ ] **Step 4: Run tests to verify GREEN**

Run: `python3 -m pytest tests/vad_suite/test_pose_physics.py tests/vad_suite/test_eval_datastec.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add vad/features/__init__.py vad/features/pose_physics.py scripts/eval_datastec.py tests/vad_suite/test_pose_physics.py tests/vad_suite/test_eval_datastec.py
git commit -m "feat(datastec): add dual-stream raw+debiased, tri-phase pooling, 6-D pose physics, and UCF RAG bridge"
```

---

### Task 8 (Track D1b): `Data_stec` MIL-Guided Peak Zoom & GraphRAG Pairwise Contrastive VLM Disambiguation

**Research Basis:** In `v5`, unsupervised L2 velocity peak-zoom fired on headlights (`Stealing` VLM acc `10.3%`), whereas zooming onto the true action lifted `Fallen_Person` `+18.7%`. Centering the 8 s zoom on **`TemporalMILModel` peak** + invoking Qwen3-VL ONLY as a **GraphRAG pairwise disambiguator** for confused pairs (`Stealing vs Unauthorized_Access`, `Fallen_Person vs Sleeping_On_Duty`) turns VLM into a surgical precision booster.

**Files:**
- Modify: `scripts/classify_datastec_vlm.py:67-373`
- Modify: `scripts/eval_datastec.py:316-336,600-1052`
- Test: `tests/vad_suite/test_classify_datastec_vlm.py`, `tests/vad_suite/test_eval_datastec.py`

**Interfaces:**
- Consumes: `load_mil_checkpoint`, `score_embeddings_mil`, `configs/graphrag_sop.yaml`, `vad/verify/visual_prompt.py` (`enhance_low_light_clahe`).
- Produces:
  - `find_mil_peak_window_s(mil_probs: np.ndarray, sample_fps: float, window_s: float = 8.0) -> tuple[float, float]`
  - `PAIRWISE_DISAMBIG_PROMPTS: dict[tuple[str, str], tuple[str, str]]` for `("Stealing", "Unauthorized_Access")` and `("Fallen_Person", "Sleeping_On_Duty")` (derived from `configs/graphrag_sop.yaml` differentiators).
  - `disambiguate_pair_vlm(verifier, frames, class_a, class_b) -> tuple[str, float]` returning `(chosen_class, p_a)` via single-token `A/B` (or `Yes/No` for `class_a`) soft logit!
  - CLI flags: `--mil-checkpoint` in `scripts/classify_datastec_vlm.py`; `--pairwise-vlm-cache` + `--pairwise-margin 0.25` in `scripts/eval_datastec.py` (triggers pairwise tie-break ONLY when MLP top-2 classes form a registered confused pair AND `p_top1 - p_top2 < margin`, inside OOF evaluation with zero label leakage!).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_classify_datastec_vlm.py` and `tests/vad_suite/test_eval_datastec.py`**

```python
def test_find_mil_peak_window_ignores_early_headlight_noise():
    probs = np.full(120, 0.05, dtype=np.float32)  # 60s @ 2fps
    probs[80:86] = 0.92                           # peak at 41.5s
    s, e = find_mil_peak_window_s(probs, sample_fps=2.0, window_s=8.0)
    assert 36.5 <= s <= 38.5 and 44.5 <= e <= 46.5

def test_pairwise_vlm_tiebreak_only_fires_on_ambiguous_confused_pairs():
    # Confident MLP prediction (margin 0.60) is untouched; ambiguous Stealing vs Unauthorized_Access (margin 0.10) uses pairwise VLM cache
    ...
```

- [ ] **Step 2: Run tests to verify RED**

Run: `python3 -m pytest tests/vad_suite/test_classify_datastec_vlm.py tests/vad_suite/test_eval_datastec.py -k "mil_peak_window or pairwise_vlm" -v`  
Expected: FAIL.

- [ ] **Step 3: Implement in `scripts/classify_datastec_vlm.py` and `scripts/eval_datastec.py`**

  - Implement `find_mil_peak_window_s` (using smoothed 3-frame MIL peak so isolated 1-frame glitches don't hijack the zoom) and wire `--mil-checkpoint` + `--low-light-clahe` into `classify_datastec_vlm.py`.
  - Implement `--mode pairwise` in `classify_datastec_vlm.py` writing resumable JSONL `{video_id, pair, chosen, p_first}` for `("Stealing", "Unauthorized_Access")` and `("Fallen_Person", "Sleeping_On_Duty")`, and wire `--pairwise-vlm-cache` / `--pairwise-margin` into `eval_datastec.py` OOF prediction.

- [ ] **Step 4: Run full offline CPU test suite to verify GREEN**

Run: `python3 -m pytest -q`  
Expected: **100% passing (970+ passed), 0 skipped, 0 GPU/model downloads**.

- [ ] **Step 5: Commit**

```bash
git add scripts/classify_datastec_vlm.py scripts/eval_datastec.py tests/vad_suite/test_classify_datastec_vlm.py tests/vad_suite/test_eval_datastec.py
git commit -m "feat(datastec): add MIL-guided peak zoom and GraphRAG pairwise VLM disambiguation"
```

---

## Phased Execution Roadway on GB10 (With Go/No-Go Gates)

Before every GPU phase:
1. Run `python3 scripts/check_leakage.py --check-all` → must print `OK: 0 leakage`.
2. Check GB10 GPU status (`nvidia-smi` + `free -h`) and append a same-day reading to `notes/gb10-gate.md`.

### Phase 0 — Zero-GPU Diagnostic & CPU Quick Wins (~5 min, Run Immediately After Tasks 1–2)
- [ ] **Step 0A (Verify Majority-Anomaly Inversion Hypothesis):** Re-evaluate existing `v5c` checkpoints (`checkpoints/temporal_mil_v5c_replay_so400m.pt` & `v5c_distill_all`) on CPU with `--debias-beta 0.0` vs `0.5` vs `--normal-anchor-debias` (using normal KB prototypes) and inspect `Arson007`, `Assault006`, `Shoplifting031`, `Vandalism007`, and XD `Riot` (`B4-0-0`) to confirm the exact gain before launching GPU training.
- [ ] **Step 0B (`Data_stec` CPU Dual-Stream + Tri-Phase Eval):** Run `eval_datastec.py` on CPU (`CUDA_VISIBLE_DEVICES=""`) with `--dual-stream-bg --triphase-pool --use-text-prototypes --use-motion-features` on both 141-labelled and 167-curated sets (`results/eval_D1_v6_dual_141_datastec.json`, `results/eval_D1_v6_dual_167_datastec.json`), using `v5c` checkpoint for sharper MIL attention weights.

### Phase 1 — Class-Conditioned `train_kb` Teacher Pseudo-Labeling (~75–90 min GPU, Resumable)
- [ ] **Step 1A (UCF Weak + Key Classes):** Run `scripts/generate_train_pseudo_labels.py --class-conditioned --relative-norm` strictly on `manifests/ucf_train_kb.csv` (`--classes Shoplifting,Arson,Burglary,RoadAccidents,Explosion,Assault,Fighting,Vandalism,Abuse` — ~315 train videos, hard-blocked against `ucf_test.csv,xd_test.csv`) into `cache/pseudo_labels_v6_cc/` (copy/fallback existing `v5c` labels for already-strong `Robbery`/`Stealing`/`Arrest`/`Shooting`).
- [ ] **Step 1B (XD-Violence Weak Classes — First-Ever XD Distillation!):** Run `scripts/generate_train_pseudo_labels.py --class-conditioned --relative-norm` on `manifests/xd_train_kb.csv` targeting **`--classes RoadAccidents,Abuse`** (and `Shooting` subset if time permits) into `cache/pseudo_labels_v6_cc/` (hard-blocked against `xd_test.csv,ucf_test.csv`).
- **Gate 1:** Verify `0` test overlap, `0` NaN/Inf `.npy` files, and inspect mean positive-snippet fraction per class (`Shoplifting` must have `>= 10%` confident positive snippets `>= 0.7`, confirming `"No"` bias is broken!).

### Phase 2 — Tier-1 `v6` Training (`Normal-Memory` + `Δ²e_t` + `Semantic 4-Expert MoE` + `2fps Peak Crops` + `v6 CC Pseudo-Labels`, ~30 min GPU)
- [ ] **Step 2A (Stage-1 Joint `C1_v6_joint`):**
  ```bash
  ~/vlm-lora-venv/bin/python scripts/train_temporal_mil.py \
    --train-manifest manifests/ucf_train_kb.csv,manifests/xd_train_kb.csv \
    --val-manifest manifests/ucf_val_tune.csv --extra-val-manifest manifests/xd_val_tune.csv \
    --num-experts 4 --moe-balance-weight 0.05 --semantic-moe-weight 0.15 \
    --use-motion-delta --use-accel-delta --num-normal-memory 64 --normal-memory-weight 0.1 \
    --debias-beta 0.0 --xd-debias-beta 0.0 --domain-film \
    --multiscale --top-k-fracs 0.01,0.03,0.0625,0.125,0.25 \
    --sop-text-prompts --text-align-weight 0.2 \
    --pseudo-label-dir cache/pseudo_labels_v6_cc --pseudo-weight 0.5 --pseudo-class-balance \
    --crop-mode pseudo_peak --balance-datasets --balance-classes --class-balance-power 0.5 \
    --out checkpoints/temporal_mil_v6_joint_so400m.pt
  ```
- [ ] **Step 2B (Stage-2 UCF 80/20 Replay `C1_v6_replay`):** Warm-start from `C1_v6_joint` (`--dataset-weights ucf_crime=0.8,xd_violence=0.2 --epochs 12 --lr 3e-5`).
- [ ] **Step 2C:** Evaluate `C1_v6_joint` and `C1_v6_replay` on UCF (`results/eval_C1_v6_*_ucf.json`) and XD (`results/eval_C1_v6_*_xd.json`).
- **Gate 2:** Confirm UCF Tier-1 AUC `>= 89.2%`, `Shoplifting` `>= 68%`, `Arson` `>= 72%`, `RoadAccidents` XD `>= 75%`, and `FA/hr <= 3.0` before proceeding to Phase 3.

### Phase 3 — Vision-RAG (`C2`) Revival & `val_tune` Weight Calibration (~15 min GPU/CPU)
- [ ] **Step 3A (Rebuild FAISS KB with VLM-Verified `v6` A-Branch Snippets):**
  ```bash
  ~/vlm-lora-venv/bin/python scripts/mine_rag_kb.py \
    --checkpoint checkpoints/temporal_mil_v6_replay_so400m.pt \
    --train-kb manifests/ucf_train_kb.csv,manifests/xd_train_kb.csv \
    --test-manifest manifests/ucf_test.csv,manifests/xd_test.csv \
    --pseudo-label-dir cache/pseudo_labels_v6_cc --min-pseudo-score 0.75 --pseudo-blend 0.7 \
    --out-dir index/rag_so400m_v6
  ```
- [ ] **Step 3B:** Run `scripts/eval_c2_rag.py` tuning `(alpha, w1, w2)` strictly on `ucf_val_tune.csv` & `xd_val_tune.csv` → `results/eval_C2_v6_rag_ucf.json`, `results/eval_C2_v6_rag_xd.json`. Confirm `w2 > 0` lifts `val_tune` and test AUC/AP!

### Phase 4 — Tier-2 `C3_v6` Visual Prompting + Prior-Calibrated VERA + 3-Way Fusion (~40 min GPU)
- [ ] **Step 4A (Calibrate VERA Priors Strictly on `val_tune` Normal Clips, ~3 min GPU):**
  ```bash
  ~/vlm-lora-venv/bin/python scripts/calibrate_vera_priors.py \
    --val-manifest manifests/ucf_val_tune.csv \
    --forbidden-manifests manifests/ucf_test.csv,manifests/xd_test.csv \
    --motion-roi-zoom --low-light-clahe \
    --out configs/vera_priors.json
  ```
- [ ] **Step 4B (Score UCF Candidate Clips with Visual Prompting, ~25–35 min GPU):**
  - Run `C3_v6_visual_subtle2` (`--prompt-domain cctv_subtle_v2 --motion-roi-zoom --low-light-clahe --baseline-normal-frame --adaptive-clip-zoom --adaptive-decay`) into `results/c3_v6_visual_subtle2.jsonl`.
  - Run `C3_v6_visual_vera` (`--prompt-domain vera_decomposed --vera-priors configs/vera_priors.json --motion-roi-zoom --low-light-clahe --baseline-normal-frame --adaptive-clip-zoom --adaptive-decay`) into `results/c3_v6_visual_vera.jsonl`.
- [ ] **Step 4C (CPU Fusion & Ensemble):** Evaluate standalone `C3_v6_visual_subtle2`, `C3_v6_visual_vera`, and 2-cache `max`/`mean` ensemble with `val_tune`-calibrated `(w1, w2_rag, w3)` → `results/eval_C3_v6_ens_ucf.json` (plus optional XD boost-only `w_down=0.0` check on `B5/B6`).

### Phase 5 — `Data_stec` (`D1_v6`) Pose Physics + MIL-Guided Pairwise VLM (~12 min GPU)
- [ ] **Step 5A:** Cache 6-D pose physics for the 167 curated `Data_stec` videos (`cache/pose_physics/*.npy`, ~2 min on GB10 GPU with `yolo11n-pose.pt`).
- [ ] **Step 5B:** Run `scripts/classify_datastec_vlm.py --only-labelled --mil-checkpoint checkpoints/temporal_mil_v6_replay_so400m.pt --peak-zoom --low-light-clahe --mode pairwise` (~8 min GPU) -> `results/datastec_v6_pairwise_vlm.jsonl`.
- [ ] **Step 5C:** Evaluate `D1_v6` (Dual-Stream + Tri-Phase + Pose Physics + UCF RAG Bridge + Pairwise VLM tie-break) on 141-labelled (`results/eval_D1_v6_141_datastec.json`) and 167-curated (`results/eval_D1_v6_167_datastec.json`), plus optionally audit & add 30 nighttime `Normal` clips from the 296 SmartHome normals (`results/eval_D1_v6_197_datastec.json`).

---

## Per-Label Exit Criteria Scorecard (`v6` vs `v5c` / `226a041` Baseline)

### 1. UCF-Crime (290 Test Videos, 1,111,808 Frames)
| Metric / Label | `v5c` Baseline (`C3_v5c_replay_sym`) | `v6` Target | Primary Mechanism |
|---|---:|---:|---|
| **Headline Micro AUC / AP** | `89.20%` / `41.49%` (`89.72%` `v3b`) | **`>= 91.0%`** / **`>= 46.0%`** | All phases |
| **Mean-Class VidAUC / FA/hr** | `78.31%` / `2.33` | **`>= 82.0%`** / **`<= 2.50`** | All phases |
| `Shoplifting` (VidAUC / PoolAP) | `59.6%` / `6.6%` | **`>= 72.0%`** / **`>= 14.0%`** | CC teacher + Semantic MoE + Motion-ROI Zoom + Baseline Frame |
| `Arson` (VidAUC / PoolAP) | `61.6%` / `37.6%` | **`>= 75.0%`** / **`>= 42.0%`** | Normal-Memory (fixes `007`/`018`) + Motion-ROI Zoom + Calibrated VERA |
| `Assault` (VidAUC) | `76.3%` | **`>= 86.0%`** | Normal-Memory (fixes `006` 85% inversion) + Calibrated VERA |
| `Explosion` (VidAUC / PoolAP) | `77.0%` / `47.7%` | **`>= 82.0%`** / **`>= 55.0%`** | Native-2fps crops + `Δ²e_t` + tight burst zoom |
| `Burglary` (VidAUC / PoolAP) | `77.5%` / `52.5%` | **`>= 82.0%`** / **`>= 56.0%`** | Low-Light CLAHE + Calibrated VERA + `C2` RAG |
| `RoadAccidents` (VidAUC / PoolAP) | `78.1%` / `18.8%` | **`>= 82.0%`** / **`>= 25.0%`** | `Δ²e_t` + native-2fps crops + tight burst zoom + Motion-ROI |
| `Vandalism` / `Abuse` / `Arrest` | `79.2%` / `81.2%` / `81.7%` | **`>= 83%`** / **`>= 88%`** / **`>= 84%`** | Normal-Memory + Baseline Frame + Calibrated VERA |
| `Fighting` / `Shooting` | `82.7%` / `83.7%` | **`>= 90.0%`** / **`>= 86.0%`** | Calibrated VERA ensemble + Motion-ROI + XD transfer |
| `Robbery` / `Stealing` (protect!) | `89.0%` / `90.4%` | **`>= 91.0%`** / **`>= 90.0%`** | Normal-Memory (fixes `Robbery050`/`137`) + guard against regression |

### 2. XD-Violence (799 Test Videos, 2,332,416 Frames)
| Metric / Label | `v5c` Baseline (`C1_v5c_distill_all`) | `v6` Target (Tier-1 ONLY) | Primary Mechanism |
|---|---:|---:|---|
| **Micro AUC / Micro AP / FA/hr** | `94.89%` / `82.41%` / `2.49` | **`>= 95.3%`** / **`>= 84.5%`** / **`<= 2.50`** | XD CC teacher + Normal-Memory + `Δ²e_t` |
| `RoadAccidents` (`B6`) VidAUC / AP | `71.8%` / `55.2%` | **`>= 76.5%`** / **`>= 61.0%`** | XD `B6` CC pseudo-labels + `Δ²e_t` + native-2fps crops |
| `Riot` (`B4`) / `Shooting` (`B2`) VidAUC | `83.8%` / `80.7%` | **`>= 88.5%`** / **`>= 84.5%`** | Normal-Memory (fixes 99–100%-anomaly inversion!) |
| `Abuse` / `Explosion` / `Fighting` | `79.0%` / `86.4%` / `88.2%` | **`>= 86%`** / **`>= 87.5%`** / **`>= 89.5%`** | XD `B5` CC pseudo-labels + Normal-Memory |

### 3. `Data_stec` Commercial CCTV (5-Fold Stratified OOF CV)
| Label / Metric | `v3`/`v4` Baseline (141 / 167) | `v6` Target (167 curated) | Primary Mechanism |
|---|---:|---:|---|
| **Zero-Shot Video AUC** | `0.9295` | **`>= 0.935`** | `v6` MIL checkpoint |
| **6-Class OOF Macro F1** | `0.629` (141) / `0.583` (167) | **`>= 0.75`** (167) | Dual-Stream + Tri-Phase + Pose + RAG Bridge + Pairwise VLM |
| `Unauthorized_Access` F1 | `0.000` (141) / `0.125` (167) | **`>= 0.55`** | UCF `Burglary` RAG Bridge + Pairwise VLM (`Stealing vs Unauth`) |
| `Fallen_Person` F1 | `0.571` (141) / `0.600` (167) | **`>= 0.75`** | Tri-Phase diff + 6-D Pose Physics + MIL-Peak Zoom Pairwise VLM |
| `Sleeping_On_Duty` F1 | `0.667` (141) | **`>= 0.78`** | Dual-Stream Raw preservation + Head-Slump Stillness + Pairwise VLM |
| `Stealing` / `Fighting` / `Normal` F1 | `0.621` / `0.667` / `0.894` (167) | **`>= 0.80`** / **`>= 0.76`** / **`>= 0.95`** | Dual-Stream + Pairwise VLM + balanced nighttime Normals |

- [ ] **Final Documentation & Audit Step:** Record all Phase 0–5 results (including any honest negative findings) in `notes/2026-12-25-v6-per-label-results.md`, update `report/04c-v3b-and-datastec.md` and `README.md`, regenerate figures, and run `python3 scripts/audit_report_numbers.py` + `python3 -m pytest -q`.
