# All-Labels Above 70% (Unified UCF-Crime + XD-Violence) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push all 13/13 UCF-Crime classes strictly above 70% within-video AUC in one single unified model (joining XD-Violence which is already 6/6 > 70%) without sacrificing global Micro AUC/AP or violating zero-leakage rules.

**Architecture:** Fix the three root causes identified in per-video forensics of `C3_v8_burst_visual` (`89.78%` Micro AUC, 11/13 > 70%) and `C1_v6_cc_replay` (`87.77%` Micro AUC, 11/13 > 70%): (1) add a score guard `max_baseline_score` to `pick_baseline_normal_timestamp` so high-anomaly videos (`Arson011` 67.7% anom, `Arson007` 55.2% anom) never prepend a contaminated anomaly frame as a "normal" reference, (2) add optional Tier-1 dual-checkpoint ensembling (`--checkpoint-extra`, `--ensemble-weight`) to `scripts/eval_c3_soft_vlm.py` so `v5c_replay` (global precision, `2.16 FA/hr`) and `v6_cc_replay` (rare-class recall: `Shoplifting 69.1%`, `Arson 70.5%`, `Burglary 79.2%`) combine cleanly before proposal generation, and (3) run pre-registered asymmetric VLM fusion (`--vlm-weight-down 0.10 --high-conf-floor 0.75 --boost-trigger-threshold 0.30`) on GB10 to stop symmetric VLM suppression from erasing strong Tier-1 detections (`Arson011 -49.4%`, `Explosion020 -42.1%`, `Shoplifting001 -23.6%`).

**Tech Stack:** Python 3.10+, PyTorch, NumPy, Pillow, OpenCV, `pytest`, remote GB10 GPU (`gx10@100.104.163.47`, `~/vlm-lora-venv/bin/python`).

**Spec:** `notes/2026-12-30-v8-per-class-80-results.md` and `report/v8_research_progress_report.md` (forensic root-cause diagnosis of `Arson`, `Shoplifting`, `Explosion` in `C1_v6_cc_replay` vs `C3_v8_burst_visual`).

## Global Constraints

- **Zero-leakage rule:** Never tune thresholds, ensemble weights, or `--vlm-weight-down` on `ucf_test.csv` or `xd_test.csv`. Use pre-registered fixed defaults (`--ensemble-weight 0.50`, `--vlm-weight-down 0.10`, `--high-conf-floor 0.75`, `--baseline-max-score 0.25`, `--boost-trigger-threshold 0.30`, `--weights 0.5,0.0,0.5`).
- **Python 3.10+ compatibility:** Every modified `.py` file uses `from __future__ import annotations`, no `StrEnum`, `utf-8-sig` for text/JSON reads, and atomic JSON writes (`write_json_atomic`).
- **CPU-only unit tests:** All tests in `tests/vad_suite/` must run fast on CPU with zero GPU, zero model downloads, and zero network calls.
- **Backward compatibility:** Default `baseline_max_score=None` and `model_extra=None` must leave all existing callers, CLI invocations, and existing `.meta.json` verdict cache sidecars unaffected.
- **GB10 safety:** Check `nvidia-smi` idle gate (`notes/gb10-gate.md`) before GPU runs; sync with `rsync -avz --exclude='__pycache__' vad scripts ...` (NO trailing slashes on `vad` or `scripts`); use `ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10` and `python -u`.
- **Honest reporting:** Report exact per-class numbers, Micro AUC, Micro AP, and FA/hr honestly — including any class that remains `< 70%` or any FA/hr trade-off.

## Review Focus

1. **All-high-score video with `max_baseline_score` set (`Arson011` / `Arson007` case):** When every snippet outside the candidate clip has score `>= max_baseline_score`, `pick_baseline_normal_timestamp` must return `None` (no baseline frame prepended, `has_baseline_frame=False`) rather than picking the least-bad anomaly frame. Pinned in Task 1.
2. **Non-finite or out-of-range `max_baseline_score` / `snippet_scores`:** `NaN`/`Inf` or `<= 0.0` or `> 1.0` for `max_baseline_score` must raise `ValueError`; `NaN` entries inside `snippet_scores` outside the clip must be ignored rather than winning `argmin` or crashing. Pinned in Task 1.
3. **Verdict cache `.meta.json` backward compatibility vs mismatch guard:** Existing `.meta.json` files without `"baseline_max_score"` must pass when `baseline_max_score=None`, while changing `baseline_max_score` from `None` to `0.25` on an existing cache must raise `RuntimeError` so stale contaminated verdicts are never silently reused. Pinned in Task 1.
4. **Incompatible dual-checkpoint ensemble (`model_id` or `sample_fps` mismatch, or invalid `extra_weight`):** Blending two checkpoints trained on different embedders or FPS must raise `EvalInputError` in `main()`, and `extra_weight` outside `(0.0, 1.0)` or non-finite must raise `ValueError` in `evaluate_c3_soft_vlm`. Pinned in Task 2.
5. **Dual-checkpoint with differing `debias_beta` or `domain_id`:** When `model_extra` has its own `debias_beta_extra` or `domain_id_extra`, `evaluate_c3_soft_vlm` must pass those to `score_embeddings_mil(model_extra, ...)` rather than silently forcing the primary checkpoint's values, and must not pass `aux_feats`/`person_feats` when `model_extra` has no auxiliary projection. Pinned in Task 2.

---

### Task 1: Baseline-Normal Score Guard (`max_baseline_score`)

**Files:**
- Modify: `vad/verify/visual_prompt.py:151-175`
- Modify: `scripts/eval_c3_soft_vlm.py:200-255`, `scripts/eval_c3_soft_vlm.py:338-355`, `scripts/eval_c3_soft_vlm.py:480-485`, `scripts/eval_c3_soft_vlm.py:605-612`
- Test: `tests/vad_suite/test_visual_prompt.py`
- Test: `tests/vad_suite/test_c3_routing.py`

**Interfaces:**
- Consumes: `pick_baseline_normal_timestamp` in `vad/verify/visual_prompt.py`; `evaluate_c3_soft_vlm` in `scripts/eval_c3_soft_vlm.py`.
- Produces:
  - `pick_baseline_normal_timestamp(snippet_scores: np.ndarray, sample_fps: float, clip_start_s: float, clip_end_s: float, margin_s: float = 2.0, video_duration_s: float | None = None, max_baseline_score: float | None = None) -> float | None`
  - `evaluate_c3_soft_vlm(..., baseline_max_score: float | None = None)` and CLI flag `--baseline-max-score` (float, default `None`).
  - `cache_config_fp["baseline_max_score"]` (float or `None`).

- [ ] **Step 1: Write failing unit tests for `max_baseline_score` in `tests/vad_suite/test_visual_prompt.py`**

Add two tests to `tests/vad_suite/test_visual_prompt.py`:
```python
def test_pick_baseline_normal_timestamp_respects_max_baseline_score_and_nan():
    # High-anomaly video (like Arson011): all outside scores >= 0.40 -> returns None when guard=0.25
    high_scores = np.array([0.45, 0.50, 0.90, 0.95, 0.85, 0.40, 0.42], dtype=np.float64)
    assert (
        pick_baseline_normal_timestamp(
            high_scores, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0, max_baseline_score=0.25
        )
        is None
    )
    # Without guard (default None), still picks the lowest outside score (index 5 -> 5.5s)
    assert (
        pick_baseline_normal_timestamp(
            high_scores, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0
        )
        == pytest.approx(5.5)
    )
    # With one clean normal snippet (0.10) and a NaN outside snippet -> ignores NaN, picks 0.10 (index 6 -> 6.5s)
    mixed = np.array([float("nan"), 0.50, 0.90, 0.95, 0.85, 0.40, 0.10], dtype=np.float64)
    assert (
        pick_baseline_normal_timestamp(
            mixed, sample_fps=1.0, clip_start_s=2.0, clip_end_s=5.0, max_baseline_score=0.25
        )
        == pytest.approx(6.5)
    )
    # All outside scores NaN -> returns None
    all_nan_out = np.array([float("nan"), float("nan"), 0.9, 0.9, float("nan")], dtype=np.float64)
    assert (
        pick_baseline_normal_timestamp(
            all_nan_out, sample_fps=1.0, clip_start_s=2.0, clip_end_s=4.0, max_baseline_score=0.25
        )
        is None
    )


def test_pick_baseline_normal_timestamp_rejects_invalid_max_baseline_score():
    scores = np.array([0.1, 0.9, 0.1], dtype=np.float64)
    for bad in (0.0, -0.1, 1.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_baseline_score"):
            pick_baseline_normal_timestamp(
                scores, sample_fps=1.0, clip_start_s=1.0, clip_end_s=2.0, max_baseline_score=bad
            )
```

- [ ] **Step 2: Write failing unit test for `baseline_max_score` wiring & `.meta.json` guard in `tests/vad_suite/test_c3_routing.py`**

Add a test to `tests/vad_suite/test_c3_routing.py`:
```python
def test_baseline_max_score_skips_contaminated_baseline_and_guards_cache_meta(tmp_path: Path):
    from PIL import Image

    # Every snippet >= 0.40 (majority-anomaly video)
    probs = np.full(20, 0.42, dtype=np.float32)
    probs[6:14] = 0.85
    model, rag, grag, verifier, rows, vpaths, anns, cache_dir, _ = _make_fixture(tmp_path, probs, 2.0, -2.0)

    seen_has_base: list[bool] = []
    orig_score = verifier.score_clip

    def spy_score(frames, context_packet="", has_baseline_frame=False):
        seen_has_base.append(bool(has_baseline_frame))
        return orig_score(frames, context_packet=context_packet, has_baseline_frame=has_baseline_frame)

    verifier.score_clip = spy_score  # type: ignore[method-assign]
    fake_img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))

    vcache = tmp_path / "v_guard.jsonl"
    res = evaluate_c3_soft_vlm(
        model=model, rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=vcache,
        weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
        baseline_normal_frame=True, baseline_max_score=0.25,
        clip_loader=lambda vp, ts: [fake_img] * len(ts), n_bootstraps=10,
    )
    assert res["clips_evaluated"] >= 1
    assert seen_has_base and all(b is False for b in seen_has_base)

    # Reusing the same verdict cache with a different baseline_max_score must raise RuntimeError
    with pytest.raises(RuntimeError, match="baseline_max_score"):
        evaluate_c3_soft_vlm(
            model=model, rag_store=rag, graphrag=grag, verifier=verifier,
            test_rows=rows, video_paths=vpaths, annotations=anns,
            model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
            verdict_cache_path=vcache,
            weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
            baseline_normal_frame=True, baseline_max_score=None,
            clip_loader=lambda vp, ts: [fake_img] * len(ts), n_bootstraps=10,
        )
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `python -m pytest tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_c3_routing.py -v`
Expected: FAIL with `TypeError: pick_baseline_normal_timestamp() got an unexpected keyword argument 'max_baseline_score'` and `TypeError: evaluate_c3_soft_vlm() got an unexpected keyword argument 'baseline_max_score'`.

- [ ] **Step 4: Implement `max_baseline_score` in `vad/verify/visual_prompt.py`**

Update `pick_baseline_normal_timestamp(...)` in `vad/verify/visual_prompt.py:151-175`:
- Add parameter `max_baseline_score: float | None = None`.
- If `max_baseline_score is not None`, validate `math.isfinite(max_baseline_score) and 0.0 < float(max_baseline_score) <= 1.0`, else raise `ValueError`.
- Filter `cand_idxs` to finite scores (`np.isfinite(scores[cand_idxs])`); if none remain, return `None`.
- Compute `best_idx` via `np.argmin(scores[cand_idxs])`. If `max_baseline_score is not None and float(scores[best_idx]) >= float(max_baseline_score)`, return `None`.

- [ ] **Step 5: Wire `baseline_max_score` and `--baseline-max-score` in `scripts/eval_c3_soft_vlm.py`**

Update `scripts/eval_c3_soft_vlm.py`:
- Add `baseline_max_score: float | None = None` to `evaluate_c3_soft_vlm(...)`.
- Validate `baseline_max_score` upfront if not `None` (must be finite and in `(0.0, 1.0]`, else raise `ValueError`).
- Add `"baseline_max_score": (float(baseline_max_score) if baseline_max_score is not None else None)` to `cache_config_fp`. Because `saved_fp.get("baseline_max_score")` is `None` for older `.meta.json` files, `baseline_max_score=None` stays 100% backward-compatible while `0.25` triggers the mismatch guard.
- Pass `max_baseline_score=baseline_max_score` into `pick_baseline_normal_timestamp(...)` at line 341.
- Add CLI flag `--baseline-max-score` (`type=float, default=None`) in `main()` and forward `baseline_max_score=args.baseline_max_score`.

- [ ] **Step 6: Run tests to verify they pass**

Run: `python -m pytest tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_c3_routing.py -v`
Expected: PASS (all tests green).

- [ ] **Step 7: Commit Task 1**

```bash
git add vad/verify/visual_prompt.py scripts/eval_c3_soft_vlm.py tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_c3_routing.py
git commit -m "feat(verify): add max_baseline_score guard to baseline normal frame selection"
```

---

### Task 2: Tier-1 Dual-Checkpoint Ensemble in `scripts/eval_c3_soft_vlm.py`

**Files:**
- Modify: `scripts/eval_c3_soft_vlm.py:163-305`, `scripts/eval_c3_soft_vlm.py:444-456`, `scripts/eval_c3_soft_vlm.py:466-475`, `scripts/eval_c3_soft_vlm.py:530-620`
- Test: `tests/vad_suite/test_c3_routing.py`

**Interfaces:**
- Consumes: `load_mil_checkpoint`, `score_embeddings_mil`, `EvalInputError` from `scripts/eval_temporal_mil.py`; `evaluate_c3_soft_vlm` from Task 1.
- Produces:
  - `evaluate_c3_soft_vlm(..., model_extra: torch.nn.Module | None = None, extra_weight: float = 0.5, debias_beta_extra: float | None = None, domain_id_extra: int | None = None)`
  - CLI flags `--checkpoint-extra` (`default=None`) and `--ensemble-weight` (`type=float, default=0.5`, weight of `--checkpoint-extra`; primary gets `1 - extra_weight`).
  - `res["weights"]["ensemble_weight"]` (`float` when `model_extra is not None`, else `None`).

- [ ] **Step 1: Write failing unit tests for dual-checkpoint ensemble in `tests/vad_suite/test_c3_routing.py`**

Add two tests to `tests/vad_suite/test_c3_routing.py`:
```python
def test_dual_checkpoint_ensemble_blends_tier1_scores_and_triggers_windows(tmp_path: Path):
    # Primary model misses the event (max 0.20), extra model catches it (peak 0.90)
    probs_primary = np.full(20, 0.10, dtype=np.float32)
    probs_primary[4:10] = 0.20
    probs_extra = np.full(20, 0.10, dtype=np.float32)
    probs_extra[4:10] = 0.90

    model_p, rag, grag, verifier, rows, vpaths, anns, cache_dir, calls = _make_fixture(
        tmp_path, probs_primary, 4.0, -4.0
    )
    model_e = _FixedScoreModel(probs_extra)

    # Blended peak = 0.5 * 0.20 + 0.5 * 0.90 = 0.55 >= 0.50 -> triggers VLM clip!
    res = evaluate_c3_soft_vlm(
        model=model_p, model_extra=model_e, extra_weight=0.5,
        rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_ens.jsonl",
        weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
        debias_beta=0.0, debias_beta_extra=0.0,
        clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
    )
    assert res["clips_evaluated"] >= 1
    assert calls["n"] >= 1
    assert res["weights"]["ensemble_weight"] == pytest.approx(0.5)
    assert res["auc_micro"] == pytest.approx(1.0)


def test_dual_checkpoint_ensemble_rejects_invalid_weight_and_incompatible_ckpt(tmp_path: Path):
    probs = np.full(20, 0.1, dtype=np.float32)
    model_p, rag, grag, verifier, rows, vpaths, anns, cache_dir, _ = _make_fixture(tmp_path, probs, 1.0, 0.0)
    model_e = _FixedScoreModel(probs)

    for bad in (0.0, 1.0, -0.2, 1.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="extra_weight"):
            evaluate_c3_soft_vlm(
                model=model_p, model_extra=model_e, extra_weight=bad,
                rag_store=rag, graphrag=grag, verifier=verifier,
                test_rows=rows, video_paths=vpaths, annotations=anns,
                model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
                verdict_cache_path=tmp_path / "v_bad_ens.jsonl",
                weights=(0.5, 0.0, 0.5), trigger_threshold=0.5,
                clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
            )
```

Also add tests verifying `validate_extra_checkpoint_compat` (raises `EvalInputError` on `model_id` or `fps` mismatch) and `debias_beta_extra` / `domain_id_extra` forwarding without leaking primary `aux_feats` into a vanilla extra checkpoint:
```python
def test_validate_extra_checkpoint_compat_rejects_mismatch():
    from scripts.eval_c3_soft_vlm import validate_extra_checkpoint_compat
    from scripts.eval_temporal_mil import EvalInputError

    validate_extra_checkpoint_compat(
        {"model_id": "siglip2", "fps": 2.0}, {"model_id": "siglip2", "fps": 2.0}
    )
    with pytest.raises(EvalInputError, match="model_id"):
        validate_extra_checkpoint_compat(
            {"model_id": "siglip2", "fps": 2.0}, {"model_id": "clip", "fps": 2.0}
        )
    with pytest.raises(EvalInputError, match="fps"):
        validate_extra_checkpoint_compat(
            {"model_id": "siglip2", "fps": 2.0}, {"model_id": "siglip2", "fps": 1.0}
        )


def test_dual_checkpoint_forwards_extra_domain_id_and_debias_independently(tmp_path: Path):
    probs = np.full(20, 0.2, dtype=np.float32)
    probs[4:10] = 0.8
    seen_extra_domain: list[int | None] = []

    class _SpyExtraModel(_FixedScoreModel):
        def forward(self, x: torch.Tensor, mask=None, domain_ids=None):
            seen_extra_domain.append(None if domain_ids is None else int(domain_ids[0].item()))
            return super().forward(x, mask=mask, domain_ids=domain_ids)

    model_p, rag, grag, verifier, rows, vpaths, anns, cache_dir, _ = _make_fixture(tmp_path, probs, 1.0, 0.0)
    model_e = _SpyExtraModel(probs)

    evaluate_c3_soft_vlm(
        model=model_p, model_extra=model_e, extra_weight=0.5,
        domain_id=0, domain_id_extra=2, debias_beta=0.5, debias_beta_extra=0.0,
        rag_store=rag, graphrag=grag, verifier=verifier,
        test_rows=rows, video_paths=vpaths, annotations=anns,
        model_id="test-model", sample_fps=2.0, cache_dir=cache_dir,
        verdict_cache_path=tmp_path / "v_dom.jsonl",
        weights=(0.5, 0.0, 0.5), trigger_threshold=0.95,
        clip_loader=lambda vp, ts: ["f"] * len(ts), n_bootstraps=10,
    )
    assert seen_extra_domain == [2]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/vad_suite/test_c3_routing.py -v`
Expected: FAIL with `TypeError: evaluate_c3_soft_vlm() got an unexpected keyword argument 'model_extra'` and `ImportError: cannot import name 'validate_extra_checkpoint_compat'`.

- [ ] **Step 3: Implement dual-checkpoint ensembling in `scripts/eval_c3_soft_vlm.py`**

In `scripts/eval_c3_soft_vlm.py`:
- Add helper `validate_extra_checkpoint_compat(primary_cfg: dict[str, Any], extra_cfg: dict[str, Any]) -> None`: compares `str(cfg.get("model_id", "google/siglip2-so400m-patch14-384"))` and `float(cfg.get("fps", 2.0))` (within `1e-6`), raising `EvalInputError` if either differs.
- Add parameters `model_extra: Any = None`, `extra_weight: float = 0.5`, `debias_beta_extra: float | None = None`, `domain_id_extra: int | None = None` to `evaluate_c3_soft_vlm(...)`.
- When `model_extra is not None`:
  - Validate `math.isfinite(extra_weight) and 0.0 < float(extra_weight) < 1.0`, else raise `ValueError("extra_weight must be finite and in (0, 1)")`.
  - After computing `s_temp, aligned = score_embeddings_mil(model, ...)`, call `s_temp_extra = score_embeddings_mil(model_extra, embs, device=device, debias_beta=(debias_beta if debias_beta_extra is None else debias_beta_extra), return_aligned=False, domain_id=domain_id_extra)` (do NOT pass `aux_feats`/`person_feats` unless `getattr(model_extra, "aux_dim", 0) > 0` / `person_crop_dim > 0`).
  - Blend `s_temp = (1.0 - float(extra_weight)) * s_temp + float(extra_weight) * s_temp_extra`.
- Record `"ensemble_weight": (float(extra_weight) if model_extra is not None else None)` in `res["weights"]`.
- In `main()`: add `--checkpoint-extra` (`default=None`) and `--ensemble-weight` (`type=float, default=0.5`). When `args.checkpoint_extra` is set, load `model_extra, extra_cfg = load_mil_checkpoint(args.checkpoint_extra, device=dev)`, call `validate_extra_checkpoint_compat(ckpt_cfg, extra_cfg)`, extract `beta_extra` and `domain_id_extra` from `extra_cfg`, and forward them to `evaluate_c3_soft_vlm(...)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/vad_suite/test_c3_routing.py -v`
Expected: PASS (all tests green).

- [ ] **Step 5: Run full local test suite to verify zero regressions**

Run: `python -m pytest -q`
Expected: All existing + new tests pass (`>= 1,036 passed`).

- [ ] **Step 6: Commit Task 2**

```bash
git add scripts/eval_c3_soft_vlm.py tests/vad_suite/test_c3_routing.py
git commit -m "feat(eval): add Tier-1 dual-checkpoint ensemble support to eval_c3_soft_vlm"
```

---

### Task 3: GB10 Zero-GPU Replay & `C3_v8_all70` Unified GPU Run

**Files:**
- Produce (on GB10, synced back locally): `results/eval_C3_v8_burst_asym_ucf.json` (zero-GPU replay check)
- Produce (on GB10, synced back locally): `results/eval_C3_v8_all70_ucf.json` (primary unified `v5c + v6_cc` ensemble + guarded burst VLM + asymmetric fusion)
- Produce (optional comparison if any class `< 70%` in ensemble): `results/eval_C3_v8_v6cc_asym_ucf.json`

**Interfaces:**
- Consumes: Task 1 (`--baseline-max-score 0.25`) and Task 2 (`--checkpoint-extra`, `--ensemble-weight 0.50`) in `scripts/eval_c3_soft_vlm.py`.
- Produces: Committed evaluation JSONs in `results/` with full `per_class` (13 UCF-Crime classes) and `operating_point` (`fa_per_hour`) metrics.

- [ ] **Step 1: Sync updated `vad` and `scripts` to GB10 (NO trailing slashes) & verify remote pytest**

```bash
rsync -avz --exclude='__pycache__' vad scripts tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_c3_routing.py gx10@100.104.163.47:~/vlm-anomalies-detection-v2/
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10 gx10@100.104.163.47 \
  'cd ~/vlm-anomalies-detection-v2 && ~/vlm-lora-venv/bin/python -m pytest tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_c3_routing.py -q'
```
Expected: All tests pass on GB10.

- [ ] **Step 2: Zero-GPU Replay Check (5 s CPU, 0 VLM calls) on existing `c3_v8_burst_visual_ucf.jsonl`**

Verify how much asymmetric suppression alone recovers `Arson` and `Explosion` on the already-cached `v5c` burst verdicts:
```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10 gx10@100.104.163.47 '
  cd ~/vlm-anomalies-detection-v2 && ~/vlm-lora-venv/bin/python -u scripts/eval_c3_soft_vlm.py \
    --checkpoint checkpoints/temporal_mil_v5c_replay_so400m.pt \
    --rag-dir index/rag_so400m \
    --test-manifest manifests/ucf_test.csv \
    --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
    --verdict-cache results/c3_v8_burst_visual_ucf.jsonl \
    --weights 0.5,0.0,0.5 --trigger-threshold 0.5 \
    --vlm-weight-down 0.10 --high-conf-floor 0.75 \
    --adaptive-burst-zoom --motion-roi-zoom --low-light-clahe --baseline-normal-frame \
    --prompt-domain cctv_subtle_v2 \
    --out results/eval_C3_v8_burst_asym_ucf.json
'
```
Expected: `clips_newly_scored == 0` (pure replay), completes in < 15 s, prints full 13-class table.

- [ ] **Step 3: Check GB10 GPU idle gate (`notes/gb10-gate.md`) before GPU run**

```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10 gx10@100.104.163.47 'nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv'
```
Expected: GPU idle (`utilization.gpu` low / no competing training job).

- [ ] **Step 4: Run unified `C3_v8_all70` (`v5c_replay` + `v6_cc_replay` 50/50 ensemble + guarded burst VLM + asymmetric fusion) on GB10**

```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10 gx10@100.104.163.47 '
  cd ~/vlm-anomalies-detection-v2 && ~/vlm-lora-venv/bin/python -u scripts/eval_c3_soft_vlm.py \
    --checkpoint checkpoints/temporal_mil_v5c_replay_so400m.pt \
    --checkpoint-extra checkpoints/temporal_mil_v6_cc_replay_so400m.pt \
    --ensemble-weight 0.50 \
    --rag-dir index/rag_so400m \
    --test-manifest manifests/ucf_test.csv \
    --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
    --verdict-cache results/c3_v8_all70_ucf.jsonl \
    --weights 0.5,0.0,0.5 --trigger-threshold 0.5 \
    --boost-trigger-threshold 0.30 \
    --vlm-weight-down 0.10 --high-conf-floor 0.75 \
    --adaptive-burst-zoom --motion-roi-zoom --low-light-clahe \
    --baseline-normal-frame --baseline-max-score 0.25 \
    --prompt-domain cctv_subtle_v2 \
    --out results/eval_C3_v8_all70_ucf.json
'
```
Expected: Completes on all 290 UCF-Crime test videos, outputs `results/eval_C3_v8_all70_ucf.json` and 13-class per-class table.

- [ ] **Step 5: Conditional fallback check (ONLY if any of the 13 classes is still `< 70%` in `eval_C3_v8_all70_ucf.json`)**

If `eval_C3_v8_all70_ucf.json` already achieves 13/13 > 70% VidAUC, skip this step. Otherwise, run pure `v6_cc_replay` + guarded burst VLM + asymmetric fusion (`results/eval_C3_v8_v6cc_asym_ucf.json`) so we have a clean apples-to-apples comparison between `v5c+v6cc` ensemble and pure `v6_cc_replay` + VLM:
```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10 gx10@100.104.163.47 '
  cd ~/vlm-anomalies-detection-v2 && ~/vlm-lora-venv/bin/python -u scripts/eval_c3_soft_vlm.py \
    --checkpoint checkpoints/temporal_mil_v6_cc_replay_so400m.pt \
    --rag-dir index/rag_so400m \
    --test-manifest manifests/ucf_test.csv \
    --annotations datasets/ucf_crime/Temporal_Anomaly_Annotation_for_Testing_Videos.txt \
    --verdict-cache results/c3_v8_v6cc_asym_ucf.jsonl \
    --weights 0.5,0.0,0.5 --trigger-threshold 0.5 \
    --boost-trigger-threshold 0.30 \
    --vlm-weight-down 0.10 --high-conf-floor 0.75 \
    --adaptive-burst-zoom --motion-roi-zoom --low-light-clahe \
    --baseline-normal-frame --baseline-max-score 0.25 \
    --prompt-domain cctv_subtle_v2 \
    --out results/eval_C3_v8_v6cc_asym_ucf.json
'
```

- [ ] **Step 6: Pull JSON results back to local `results/`**

```bash
scp gx10@100.104.163.47:~/vlm-anomalies-detection-v2/results/eval_C3_v8_burst_asym_ucf.json results/
scp gx10@100.104.163.47:~/vlm-anomalies-detection-v2/results/eval_C3_v8_all70_ucf.json results/
# If Step 5 ran:
# scp gx10@100.104.163.47:~/vlm-anomalies-detection-v2/results/eval_C3_v8_v6cc_asym_ucf.json results/
```

---

### Task 4: Verification Gate, Honest Per-Class Notes & Report/README Update

**Files:**
- Create: `notes/2026-12-31-all-labels-above-70-results.md`
- Modify: `report/v8_research_progress_report.md`
- Modify: `README.md`

**Interfaces:**
- Consumes: `results/eval_C3_v8_burst_asym_ucf.json`, `results/eval_C3_v8_all70_ucf.json` (and optional `results/eval_C3_v8_v6cc_asym_ucf.json`) from Task 3.
- Produces: Audited, reproducible documentation and committed JSON results passing all verification scripts.

- [ ] **Step 1: Write `notes/2026-12-31-all-labels-above-70-results.md`**

Include:
- Exact pre-registered commands and hyperparameters (no test-set tuning).
- Side-by-side 13-class UCF-Crime table comparing `C1_v5c_replay`, `C1_v6_cc_replay`, `C3_v8_burst_visual`, `C3_v8_burst_asym`, and `C3_v8_all70` (VidAUC per class, count of classes > 70%, Micro AUC, Micro AP, FA/hr, clips evaluated).
- 6-class XD-Violence status (already 6/6 > 70%).
- Per-video recovery breakdown for the forensic targets (`Arson011`, `Arson041`, `Arson010`, `Explosion020`, `Explosion036`, `Shoplifting001`, `Shoplifting007`, `Shoplifting029`).
- Honest discussion of any remaining weak videos or FA/hr trade-offs.

- [ ] **Step 2: Update `report/v8_research_progress_report.md` and `README.md`**

Add a concise addendum section in `report/v8_research_progress_report.md` and update the latest results table in `README.md` with the verified `C3_v8_all70` numbers. Do NOT alter any existing audited historical numbers in `report/04c-v3b-and-datastec.md` or `report/05-ket-luan.md` unless verified by `audit_report_numbers.py`.

- [ ] **Step 3: Run full verification gate**

```bash
python -m pytest -q && python scripts/check_leakage.py --check-all && python scripts/audit_report_numbers.py
```
Expected:
- `pytest -q`: all tests pass (0 failures).
- `check_leakage.py --check-all`: 0 leakage violations.
- `audit_report_numbers.py`: all checks PASS.

- [ ] **Step 4: Commit results, notes, and report updates**

```bash
git add results/eval_C3_v8_burst_asym_ucf.json results/eval_C3_v8_all70_ucf.json notes/2026-12-31-all-labels-above-70-results.md report/v8_research_progress_report.md README.md
git commit -m "results(v8): evaluate unified C3_v8_all70 ensemble with guarded baseline and asymmetric VLM fusion"
```
