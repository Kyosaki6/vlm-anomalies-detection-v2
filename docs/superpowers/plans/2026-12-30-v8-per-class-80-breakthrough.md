# v8 Per-Class 80%+ Breakthrough Implementation Plan (Selective High-FPS Kinematics, Person-Crop Spatial Zoom & Audio Fusion)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push the remaining sub-80% classes — UCF-Crime `Burglary` (79.7%), `RoadAccidents` (78.2%), `Explosion` (77.5%), `Arson` (69.0%), `Shoplifting` (65.3–68.2%), and XD-Violence `RoadAccidents` (71.8%) — toward and past **80% within-video AUC** without multiplying the Tier-1 SigLIP 2 embedding cache by 4×.

**Architecture:** Keep whole-frame SigLIP 2 embeddings at `2 fps`, and add three targeted, low-cost streams that directly break the temporal, spatial, and acoustic ceilings of whole-frame 2-fps embeddings:
1. **10-fps CPU OpenCV Kinematics & Fire/Flicker (`vad/features/fast_kinematics.py`)** aggregated onto the `2 fps` timeline `(T, 8)` for sub-second crash deceleration, explosion flash, and flame/smoke flicker.
2. **2-fps Person-Centric Tracklet Crops (`vad/features/person_crops.py`)** encoding cropped active persons (`(T, D)` + `(T, 4)` interaction kinematics) so hands/pockets fill the `384×384` patch grid for `Shoplifting`/`Burglary`.
3. **2-fps Audio Impulse & Spectral Cues (`vad/features/audio_cues.py`)** (`(T, 8)` via `ffmpeg` + NumPy STFT, cleanly zeroed with `has_audio=0` on silent CCTV) for XD-Violence `RoadAccidents`, `Explosion`, and `Shooting`.
Fuse them into `TemporalMILModel` via a zero-initialized gated residual branch (`aux_dim` + optional `person_crop_dim`) so warm-starting from `v5c`/`v6a` checkpoints is lossless, and add **adaptive high-FPS burst sampling** inside Tier-2 Qwen3-VL candidate windows (`vad/verify/visual_prompt.py` + `scripts/eval_c3_soft_vlm.py`).

**Tech Stack:** Python 3.10+, NumPy, OpenCV (`cv2`), PyTorch, `ffmpeg` (audio extraction), optional `ultralytics` YOLO on GB10 (with OpenCV fallback for CPU tests), existing `SigLIPEmbedder` and `Qwen3SoftVerifier`.

**Spec:** Per-class diagnostic gap analysis from `report/v6_research_progress_report.md` §4.2–4.3 and `notes/2026-12-25-v6-per-label-results.md`:
- UCF-Crime already ≥80% VidAUC on 8/13 classes (`Stealing 92.3%`, `Robbery 89.5%`, `Abuse 88.7%`, `Fighting 88.5%`, `Shooting 83.7%`, `Assault 82.0%`, `Arrest 81.7%`, `Vandalism 80.6%`); remaining 5 sub-80% classes: `Burglary 79.7%`, `RoadAccidents 78.2%`, `Explosion 77.5%`, `Arson 69.0%`, `Shoplifting 65.3–68.2%`.
- XD-Violence already ≥84% VidAUC on 5/6 classes (`Fighting 89.3%`, `Abuse 86.3%`, `Explosion 86.4%`, `Riot 85.0%`, `Shooting 84.5%`); remaining 1 sub-80% class: `RoadAccidents 71.8%` (and RGB-only AP `82.41%` vs Audio-Visual SOTA `86.34%`).

## Global Constraints
- Python 3.10+ compatible (`from __future__ import annotations`, no `StrEnum`).
- Read CSV/JSON/text with `encoding="utf-8-sig"`; write `.npy`/JSON atomically (`*.tmp` + `os.replace`) with `allow_nan=False`.
- All unit tests in `tests/vad_suite/` MUST run CPU-only with zero GPU, zero model downloads, and zero network calls.
- Strict zero-leakage: `aux_mean`/`aux_std` computed strictly on `train_kb`; never touch `ucf_test.csv` or `xd_test.csv` during training, normalization, or prior calibration; `scripts/check_leakage.py --check-all` must stay `0 leakage`.
- Reject hostile inputs: unsafe `video_id` (`..`, `/`, `\`), `NaN`/`Inf` feature arrays, `fps <= 0`, empty frames/audio.
- Backward-compatible checkpoints: existing `v3b`/`v5c`/`v6a` checkpoints (`aux_dim=0`, `use_person_crops=False`) must continue to load and evaluate identically with zero regressions.

## Review Focus
1. **Silent / audio-less videos (e.g., UCF-Crime CCTV or corrupt audio streams) in `audio_cues.py`:** must never crash or emit `NaN`/`Inf`; must return deterministic zeros with `has_audio_flag = 0.0` (channel 7) and exact `(T, 8)` alignment to the `2 fps` embedding length `T`.
2. **Temporal length mismatch between `2 fps` SigLIP embeddings (`T_emb`) and auxiliary `.npy` caches (`T_aux`):** video decoders occasionally differ by ±1–2 frames between `cv2` and `ffmpeg`. `align_aux_sequence(aux, target_len)` must cleanly interpolate/pad/truncate to exact `T_emb` and reject `NaN`/`Inf` before concatenation.
3. **Zero-init gated residual warm-start (`--init-checkpoint`):** loading a legacy `v5c`/`v6a` checkpoint (`aux_dim=0`) into a `v8` model (`aux_dim=16`) must load matching keys cleanly without crashing on missing `aux_proj`/`aux_gate` weights, and at step 0 produce outputs identical to the warm-start checkpoint (`gate = tanh(0) = 0`).
4. **Adaptive burst timestamps near video start/end (`0.0 s` or `duration_s`):** `adaptive_high_fps_timestamps` must clamp all timestamps into `[0.0, duration_s]`, preserve strict monotonic non-decreasing order, return exact `n_frames` timestamps even for ultra-short clips (`< 1.0 s`), and never divide by zero.
5. **Verdict cache isolation for `--adaptive-burst-zoom`:** enabling `--adaptive-burst-zoom` in `scripts/eval_c3_soft_vlm.py` MUST alter the `.meta.json` config fingerprint so stale uniform-sampling Qwen3-VL caches are rejected instead of silently reused.

---

## File Structure

- **Create:** `vad/features/fast_kinematics.py` — 10-fps CPU OpenCV motion-jerk, flash-luma, and flame/smoke flicker extractor aligned to `2 fps` `(T, 8)`.
- **Create:** `scripts/cache_fast_kinematics.py` — Sharded CLI to precompute `cache/fast_kinematics/<video_id>.npy`.
- **Create:** `tests/vad_suite/test_fast_kinematics.py` — Unit tests for synthetic crash jerk, flame flicker vs static orange sign, and hostile inputs.
- **Create:** `vad/features/person_crops.py` — Person-centric crop selector (YOLO optional + OpenCV fallback) + `(T, 4)` interaction kinematics + `(T, D)` person-crop embedding helper.
- **Create:** `scripts/cache_person_crops.py` — Sharded CLI to precompute `cache/person_crops/<video_id>.npy` & `_kin.npy`.
- **Create:** `tests/vad_suite/test_person_crops.py` — Unit tests for crop padding/bounds, empty-frame fallback, and interaction kinematics.
- **Create:** `vad/features/audio_cues.py` — `ffmpeg` PCM16 + NumPy STFT `2 fps`-aligned `(T, 8)` acoustic impulse/spectral extractor (with `has_audio_flag`).
- **Create:** `scripts/cache_audio_cues.py` — Sharded CLI to precompute `cache/audio_cues/<video_id>.npy`.
- **Create:** `tests/vad_suite/test_audio_cues.py` — Unit tests for impulse spike detection, silent-video fallback, and length alignment.
- **Modify:** `vad/models/temporal_mil.py`, `scripts/train_temporal_mil.py`, `scripts/eval_temporal_mil.py` — Gated residual `aux_dim` + optional `person_crop_dim` fusion, `align_aux_sequence`, `train_kb`-only standardization, and lossless warm-start from `v5c`/`v6a`.
- **Modify:** `tests/vad_suite/test_temporal_mil.py` — Unit tests for gated aux fusion, warm-start compatibility, length alignment, and hostile NaN rejection.
- **Modify:** `vad/verify/visual_prompt.py`, `scripts/eval_c3_soft_vlm.py` — `adaptive_high_fps_timestamps` + `--adaptive-burst-zoom` + `.meta.json` fingerprint update.
- **Modify:** `tests/vad_suite/test_visual_prompt.py`, `tests/vad_suite/test_eval_c3_soft_vlm.py` — Unit tests for burst timestamp clamping/monotonicity and cache fingerprint guard.

---

### Task 1: 10-FPS Fast Kinematics & Fire/Flicker Auxiliary Stream (`vad/features/fast_kinematics.py`)

**Files:**
- Create: `vad/features/fast_kinematics.py`
- Create: `scripts/cache_fast_kinematics.py`
- Test: `tests/vad_suite/test_fast_kinematics.py`

**Interfaces:**
- Consumes: `cv2`, `numpy`, `vad.embed.cache` atomic `.npy` pattern.
- Produces:
  - `FAST_KINEMATICS_DIM: int = 8`
  - `compute_fast_kinematics_from_frames(frames_rgb: Sequence[np.ndarray], *, sample_fps: float = 10.0, target_fps: float = 2.0) -> np.ndarray` returning finite `float32` `(T_target, 8)` with channels `[max_flow_mag, p95_flow_mag, max_flow_jerk, flash_luma_spike, fire_hsv_frac, fire_flicker_energy, smoke_low_sat_rise, edge_chaos_delta]`.
  - `extract_fast_kinematics_video(video_path: str | Path, *, sample_fps: float = 10.0, target_fps: float = 2.0, max_side: int = 320) -> np.ndarray`
  - `save_fast_kinematics(vec: np.ndarray, video_id: str, out_dir: str | Path) -> Path` & `load_fast_kinematics(video_id: str, out_dir: str | Path) -> np.ndarray | None`

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_fast_kinematics.py`**

```python
def test_fast_kinematics_detects_sudden_impact_jerk_and_flash():
    # 20 frames at 10 fps (= 2 s -> 4 bins at 2 fps): smooth motion, then abrupt stop + bright flash at frame 10-11
    ...
    out = compute_fast_kinematics_from_frames(frames, sample_fps=10.0, target_fps=2.0)
    assert out.shape == (4, 8)
    assert np.isfinite(out).all()
    assert out[2, 2] > out[0, 2]  # max_flow_jerk peaks at impact bin
    assert out[2, 3] > out[0, 3]  # flash_luma_spike peaks at flash bin

def test_fast_kinematics_distinguishes_flickering_flame_from_static_orange_sign():
    # Sequence A: static orange rectangle -> fire_hsv_frac > 0, fire_flicker_energy ~ 0
    # Sequence B: flickering orange/yellow blob -> fire_flicker_energy >> Sequence A
    ...
    assert seq_b[:, 5].max() > seq_a[:, 5].max() * 3.0

def test_fast_kinematics_rejects_hostile_inputs(tmp_path: Path):
    with pytest.raises(ValueError):
        compute_fast_kinematics_from_frames([], sample_fps=10.0, target_fps=2.0)
    with pytest.raises(ValueError):
        save_fast_kinematics(np.zeros((4, 8), dtype=np.float32), "../escape", tmp_path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_fast_kinematics.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vad.features.fast_kinematics'`

- [ ] **Step 3: Implement `vad/features/fast_kinematics.py` and `scripts/cache_fast_kinematics.py`**

Use downscaled `<= 320 px` grayscale frame-diff / Farneback or fast block-motion magnitude (`cv2.absdiff` + gradient magnitude for CPU speed at 10 fps), second-order motion jerk `|m_t - 2 m_{t-1} + m_{t-2}|`, positive luminance flash `max(0, mean_luma_t - mean_luma_{t-1})`, HSV flame mask (`H in [0, 32]`, `S >= 120`, `V >= 150`) + temporal std inside the flame mask for flicker rejection of static orange signs, low-saturation expanding smoke mask, and Sobel edge-density delta; pool each `int(round(sample_fps / target_fps))` bin (5 sub-frames at 10→2 fps) via max/std into `(T_target, 8)`. Save atomically as `float16` `.npy`. Wire sharded CLI `--manifest --out-dir cache/fast_kinematics --shard k/N --resume`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/vad_suite/test_fast_kinematics.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add vad/features/fast_kinematics.py scripts/cache_fast_kinematics.py tests/vad_suite/test_fast_kinematics.py
git commit -m "feat(features): add 10-fps OpenCV fast kinematics and fire-flicker auxiliary stream"
```

---

### Task 2: Person-Centric Tracklet Crops & Interaction Kinematics (`vad/features/person_crops.py`)

**Files:**
- Create: `vad/features/person_crops.py`
- Create: `scripts/cache_person_crops.py`
- Test: `tests/vad_suite/test_person_crops.py`

**Interfaces:**
- Consumes: `PIL.Image`, `numpy`, `cv2`, optional `ultralytics` YOLO on GB10, `vad.embed.siglip.SigLIPEmbedder` (CLI only).
- Produces:
  - `PERSON_KIN_DIM: int = 4` (`[n_persons_norm, max_person_motion, torso_hand_energy, dwell_score]`)
  - `select_active_person_boxes(frames_rgb: Sequence[np.ndarray], *, det_boxes_per_frame: Sequence[Sequence[tuple[int, int, int, int]]] | None = None, max_persons: int = 2, pad_frac: float = 0.20) -> list[list[tuple[int, int, int, int]]]`
  - `crop_person_patches(frame_rgb: np.ndarray, boxes: Sequence[tuple[int, int, int, int]]) -> list[Image.Image]`
  - `compute_person_interaction_kinematics(frames_rgb: Sequence[np.ndarray], boxes_per_frame: Sequence[Sequence[tuple[int, int, int, int]]]) -> np.ndarray` returning `(T, 4)` finite `float32`.

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_person_crops.py`**

```python
def test_select_active_person_boxes_clamps_padding_and_falls_back_cleanly():
    # Verifies 20% padding never exceeds frame bounds, ranks boxes by motion energy, returns [] on static blank frames
    ...
    assert len(boxes) == len(frames)
    for x0, y0, x1, y1 in boxes[2]:
        assert 0 <= x0 < x1 <= 128 and 0 <= y0 < y1 <= 128

def test_compute_person_interaction_kinematics_captures_torso_activity_and_dwell():
    # Stationary person with localized mid-torso/hand motion produces higher torso_hand_energy and dwell_score
    ...
    kin = compute_person_interaction_kinematics(frames, boxes)
    assert kin.shape == (len(frames), 4)
    assert np.isfinite(kin).all()
    assert kin[-1, 3] > kin[0, 3]  # dwell_score increases while person lingers
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_person_crops.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vad.features.person_crops'`

- [ ] **Step 3: Implement `vad/features/person_crops.py` and `scripts/cache_person_crops.py`**

- When `det_boxes_per_frame` is supplied (from YOLO on GB10), rank person boxes by local frame-diff energy inside each box and keep top `max_persons` with `pad_frac=0.20` clamped to `[0, W] x [0, H]`. When `det_boxes_per_frame` is `None` (CPU fallback), use OpenCV MOG2 foreground contour boxes with vertical aspect ratio filter.
- `compute_person_interaction_kinematics`: computes `n_persons / 5.0` clipped to `[0, 1]`, max local motion inside person boxes, mid-torso (`y in [30%, 75%]` of person bbox) motion energy (targets hand-to-pocket/bag motion in `Shoplifting`), and exponential dwell counter when person centroid moves `< 0.05` normalized width.
- `scripts/cache_person_crops.py`: runs `yolo11n.pt` (person class 0) + `SigLIPEmbedder` on cropped patches (averaging/max-pooling top-2 person crops per frame into `(T, D)` fp16 `.npy`, zero vector when no person detected) + saves `(T, 4)` kinematics `.npy`. Supports `--manifest --classes Shoplifting,Burglary,Stealing,Normal --shard k/N --resume`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/vad_suite/test_person_crops.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add vad/features/person_crops.py scripts/cache_person_crops.py tests/vad_suite/test_person_crops.py
git commit -m "feat(features): add person-centric tracklet crop selector and interaction kinematics"
```

---

### Task 3: Lightweight Audio Impulse & Spectral Cues for XD-Violence (`vad/features/audio_cues.py`)

**Files:**
- Create: `vad/features/audio_cues.py`
- Create: `scripts/cache_audio_cues.py`
- Test: `tests/vad_suite/test_audio_cues.py`

**Interfaces:**
- Consumes: `numpy`, `subprocess` (`ffmpeg` for video-to-PCM16 decoding).
- Produces:
  - `AUDIO_CUES_DIM: int = 8` (`[rms_energy, rms_onset_spike, spectral_flux, spectral_centroid, high_freq_ratio, low_freq_boom, zcr, has_audio_flag]`)
  - `compute_audio_cues_from_pcm(pcm: np.ndarray, *, sr: int = 16000, target_fps: float = 2.0, n_frames_hint: int | None = None) -> np.ndarray`
  - `extract_audio_cues_video(video_path: str | Path, *, sr: int = 16000, target_fps: float = 2.0, n_frames_hint: int | None = None) -> np.ndarray` (returns zeros with `has_audio_flag=0.0` cleanly on silent/audio-less videos — Review Focus #1).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_audio_cues.py`**

```python
def test_compute_audio_cues_detects_crash_impulse_and_low_freq_boom():
    sr = 16000
    pcm = np.zeros(sr * 2, dtype=np.float32)  # 2 s -> 4 bins at 2 fps
    # Inject loud broadband + 120 Hz boom impulse in bin 2 (1.0s - 1.5s)
    t = np.arange(sr // 4, dtype=np.float32) / sr
    pcm[sr : sr + sr // 4] = 0.8 * np.sin(2 * np.pi * 120.0 * t)
    out = compute_audio_cues_from_pcm(pcm, sr=sr, target_fps=2.0)
    assert out.shape == (4, 8)
    assert np.isfinite(out).all()
    assert out[2, 0] > out[0, 0]  # rms_energy
    assert out[2, 1] > out[0, 1]  # rms_onset_spike
    assert out[2, 5] > out[0, 5]  # low_freq_boom
    assert np.all(out[:, 7] == 1.0)  # has_audio_flag

def test_compute_audio_cues_silent_or_empty_returns_clean_zeros_with_flag_zero():
    # Review Focus #1: silent CCTV / missing audio stream
    out = compute_audio_cues_from_pcm(np.array([], dtype=np.float32), sr=16000, target_fps=2.0, n_frames_hint=6)
    assert out.shape == (6, 8)
    assert np.all(out == 0.0)
    assert np.all(out[:, 7] == 0.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/vad_suite/test_audio_cues.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vad.features.audio_cues'`

- [ ] **Step 3: Implement `vad/features/audio_cues.py` and `scripts/cache_audio_cues.py`**

Compute windowed FFT per `target_fps` bin (`hop = int(sr / target_fps)`): log1p RMS energy, positive RMS onset delta, L2 spectral flux, normalized spectral centroid, high-frequency ratio (`> 3 kHz`), low-frequency boom (`< 300 Hz`), zero-crossing rate, and `has_audio_flag = 1.0` (or `0.0` if empty/silent/no audio stream in `ffmpeg`). Wire sharded CLI `scripts/cache_audio_cues.py --manifest --out-dir cache/audio_cues --shard k/N --resume`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python3 -m pytest tests/vad_suite/test_audio_cues.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add vad/features/audio_cues.py scripts/cache_audio_cues.py tests/vad_suite/test_audio_cues.py
git commit -m "feat(features): add 2-fps audio impulse and spectral cues extractor for XD-Violence"
```

---

### Task 4: Gated Residual Multi-Stream Fusion in `TemporalMILModel`, Train & Eval CLIs

**Files:**
- Modify: `vad/models/temporal_mil.py` (`TemporalMILModel.__init__`, `forward`)
- Modify: `scripts/train_temporal_mil.py` (`align_aux_sequence`, `--aux-feature-dirs`, `--person-crop-dir`, `train_kb`-only standardization, lossless warm-start)
- Modify: `scripts/eval_temporal_mil.py` (`load_mil_checkpoint`, `score_embeddings_mil`, `--aux-feature-dirs`, `--person-crop-dir`)
- Test: `tests/vad_suite/test_temporal_mil.py`

**Interfaces:**
- Consumes: `cache/fast_kinematics`, `cache/audio_cues`, `cache/person_crops` `.npy` files (Tasks 1–3).
- Produces:
  - `align_aux_sequence(aux: np.ndarray, target_len: int) -> np.ndarray` (in `vad/models/temporal_mil.py`, handles ±1–2 frame decoder drift cleanly, rejects `NaN`/`Inf` — Review Focus #2).
  - `TemporalMILModel(..., aux_dim: int = 0, person_crop_dim: int = 0)`: adds zero-initialized `aux_gate` (`tanh(0) = 0`) + `aux_proj` and `person_gate` (`tanh(0) = 0`) + `person_proj` so warm-starting from legacy `v5c`/`v6a` checkpoints (`strict=False` for new gated branches only) produces **exact identical predictions at epoch 0** (Review Focus #3).
  - `forward(self, x, ..., aux_feats: torch.Tensor | None = None, person_feats: torch.Tensor | None = None)`
  - Checkpoint config stores `aux_dim`, `person_crop_dim`, `aux_mean`, `aux_std` (fit strictly on `train_kb`).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_temporal_mil.py`**

```python
def test_temporal_mil_gated_aux_and_person_warmstart_is_lossless():
    # Review Focus #3: legacy v6a checkpoint (aux_dim=0) warm-starts into v8 (aux_dim=16, person_crop_dim=32)
    # with identical step-0 output because aux_gate and person_gate initialize to 0.0
    m_old = TemporalMILModel(in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0)
    m_new = TemporalMILModel(in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0, aux_dim=16, person_crop_dim=32)
    missing, unexpected = m_new.load_state_dict(m_old.state_dict(), strict=False)
    assert unexpected == []
    assert all(k.startswith(("aux_", "person_")) for k in missing)
    x = torch.randn(2, 10, 32)
    aux = torch.randn(2, 10, 16)
    pc = torch.randn(2, 10, 32)
    m_old.eval(); m_new.eval()
    with torch.no_grad():
        s_old = m_old(x)
        s_new = m_new(x, aux_feats=aux, person_feats=pc)
    assert torch.allclose(s_old, s_new, atol=1e-6)

def test_align_aux_sequence_handles_length_drift_and_rejects_nan():
    # Review Focus #2
    arr = np.ones((12, 8), dtype=np.float32)
    assert align_aux_sequence(arr, 10).shape == (10, 8)
    assert align_aux_sequence(arr, 14).shape == (14, 8)
    bad = arr.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        align_aux_sequence(bad, 12)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/vad_suite/test_temporal_mil.py -k "gated_aux or align_aux_sequence" -v`
Expected: FAIL with `TypeError` / `ImportError`.

- [ ] **Step 3: Implement gated multi-stream fusion in `vad/models/temporal_mil.py`, `scripts/train_temporal_mil.py`, and `scripts/eval_temporal_mil.py`**

- In `TemporalMILModel`: add `aux_dim: int = 0` and `person_crop_dim: int = 0`, `aux_proj = nn.Sequential(nn.Linear(aux_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())`, `aux_gate = nn.Parameter(torch.zeros(1))` (same for `person_proj` / `person_gate`). Add `torch.tanh(self.aux_gate) * self.aux_proj(aux_feats)` to `h` right after `input_proj` (masked on padding positions).
- In `train_temporal_mil.py` & `eval_temporal_mil.py`: load optional `--aux-feature-dirs` and `--person-crop-dir`, align via `align_aux_sequence`, compute `aux_mean`/`aux_std` strictly on `train_kb` and persist in checkpoint `config`, and allow `strict=False` warm-start ONLY for newly enabled `aux_*`/`person_*` keys.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/vad_suite/test_temporal_mil.py -q`
Expected: All existing + new tests PASS.

- [ ] **Step 5: Commit**

```bash
git add vad/models/temporal_mil.py scripts/train_temporal_mil.py scripts/eval_temporal_mil.py tests/vad_suite/test_temporal_mil.py
git commit -m "feat(mil): add lossless zero-gated auxiliary and person-crop multi-stream fusion"
```

---

### Task 5: Adaptive High-FPS Burst Sampling Inside Tier-2 Candidate Windows

**Files:**
- Modify: `vad/verify/visual_prompt.py` (`adaptive_high_fps_timestamps`)
- Modify: `scripts/eval_c3_soft_vlm.py` (`--adaptive-burst-zoom`, `.meta.json` fingerprint)
- Test: `tests/vad_suite/test_visual_prompt.py`, `tests/vad_suite/test_eval_c3_soft_vlm.py`

**Interfaces:**
- Consumes: existing `visual_prompt.py` (CLAHE, Motion-ROI 2× zoom, baseline frame) and `eval_c3_soft_vlm.py` `.meta.json` cache guard.
- Produces:
  - `adaptive_high_fps_timestamps(start_s: float, end_s: float, peak_s: float, duration_s: float, *, n_frames: int = 12, burst_half_s: float = 1.5, burst_frames: int = 6) -> tuple[float, ...]`
  - CLI flag `--adaptive-burst-zoom` in `scripts/eval_c3_soft_vlm.py` (included in `.meta.json` fingerprint — Review Focus #5).

- [ ] **Step 1: Write failing tests in `tests/vad_suite/test_visual_prompt.py` and `tests/vad_suite/test_eval_c3_soft_vlm.py`**

```python
def test_adaptive_high_fps_timestamps_concentrates_around_peak_and_clamps_edges():
    # Review Focus #4: normal window + near-0 edge + ultra-short clip
    ts = adaptive_high_fps_timestamps(10.0, 22.0, peak_s=15.0, duration_s=30.0, n_frames=12, burst_half_s=1.5, burst_frames=6)
    assert len(ts) == 12
    assert list(ts) == sorted(ts)
    assert all(0.0 <= t <= 30.0 for t in ts)
    # At least 6 frames concentrated inside [13.5, 16.5] (~2-4 fps burst around peak)
    assert sum(13.5 <= t <= 16.5 for t in ts) >= 6

    # Edge case: peak at 0.0 s in a 0.4 s clip
    ts_short = adaptive_high_fps_timestamps(0.0, 0.4, peak_s=0.0, duration_s=0.4, n_frames=8, burst_half_s=1.5, burst_frames=4)
    assert len(ts_short) == 8
    assert all(0.0 <= t <= 0.4 for t in ts_short)
```
Plus a cache-fingerprint test in `test_eval_c3_soft_vlm.py` asserting that `adaptive_burst_zoom=True` mismatches a cache saved with `adaptive_burst_zoom=False`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_eval_c3_soft_vlm.py -k "burst" -v`
Expected: FAIL with `ImportError` / `TypeError`.

- [ ] **Step 3: Implement `adaptive_high_fps_timestamps` and wire `--adaptive-burst-zoom`**

- Sample `burst_frames` evenly in `[max(start_s, peak_s - burst_half_s), min(end_s, peak_s + burst_half_s)]` and `n_frames - burst_frames` context frames across `[start_s, end_s]`, clamp to `[0.0, max(0.0, duration_s)]`, sort monotonically, and return exact length `n_frames`.
- Wire `adaptive_burst_zoom: bool = False` into `evaluate_c3_soft_vlm` and `main()`, including it in the `.meta.json` config fingerprint.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_eval_c3_soft_vlm.py -q`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add vad/verify/visual_prompt.py scripts/eval_c3_soft_vlm.py tests/vad_suite/test_visual_prompt.py tests/vad_suite/test_eval_c3_soft_vlm.py
git commit -m "feat(vlm): add adaptive high-FPS burst sampling inside Tier-2 candidate windows"
```

---

### Task 6: GB10 Execution Runbook (CPU Wave A + GPU Wave B) & Verification Gate

**Files:**
- Create (on GB10, synced back):
  - `results/eval_D1_v8_smarthome_ring_v5c.json` (testing `v5c_replay` / `v6a_replay` on clean `smarthome_ring_237`)
  - `results/eval_C1_v8_multistream_ucf.json`, `results/eval_C1_v8_multistream_xd.json`
  - `results/eval_C3_v8_burst_visual_ucf.json`
  - `notes/2026-12-30-v8-per-class-80-results.md`

- [ ] **Step 1: Wave A (CPU-only on GB10 — no GPU gate needed)**

```bash
# 1. Precompute 10-fps fast kinematics (OpenCV CPU) & 2-fps audio cues (ffmpeg CPU) for UCF + XD
python scripts/cache_fast_kinematics.py --manifest manifests/ucf_train_kb.csv --out-dir cache/fast_kinematics --resume
python scripts/cache_fast_kinematics.py --manifest manifests/ucf_val_tune.csv --out-dir cache/fast_kinematics --resume
python scripts/cache_fast_kinematics.py --manifest manifests/ucf_test.csv --out-dir cache/fast_kinematics --resume
python scripts/cache_fast_kinematics.py --manifest manifests/xd_train_kb.csv --out-dir cache/fast_kinematics --resume
python scripts/cache_fast_kinematics.py --manifest manifests/xd_val_tune.csv --out-dir cache/fast_kinematics --resume
python scripts/cache_fast_kinematics.py --manifest manifests/xd_test.csv --out-dir cache/fast_kinematics --resume

python scripts/cache_audio_cues.py --manifest manifests/xd_train_kb.csv --out-dir cache/audio_cues --resume
python scripts/cache_audio_cues.py --manifest manifests/xd_val_tune.csv --out-dir cache/audio_cues --resume
python scripts/cache_audio_cues.py --manifest manifests/xd_test.csv --out-dir cache/audio_cues --resume

# 2. Quick free check: re-score clean Data_stec smarthome_ring_237 with v5c_replay & v6a_replay
python scripts/eval_datastec.py --manifest manifests/datastec_videos.csv \
  --checkpoint checkpoints/temporal_mil_v5c_replay_so400m.pt \
  --external-labels results/datastec_smarthome_gt_labels.csv \
  --exclude-unknown --deduplicate --domain-filter smarthome_ring --group-cv \
  --train-head --use-text-prototypes --use-motion-features \
  --pose-physics-dir cache/pose_physics --rag-bridge-dir index/rag_v5c_pseudo \
  --out results/eval_D1_v8_smarthome_ring_v5c.json --device cpu
```

- [ ] **Step 2: Wave B (GPU on GB10 — ONLY after 2 clean idle readings >= 10 min apart in `notes/gb10-gate.md`)**

1. Finish remaining 69 UCF + XD v6 Phase 1 class-conditioned pseudo-labels (`cache/pseudo_labels_v6_cc/`).
2. Precompute `cache/person_crops/` on UCF (`train_kb`, `val_tune`, `test`) using `scripts/cache_person_crops.py`.
3. Warm-start train `C1_v8_multistream` from `checkpoints/temporal_mil_v6a_replay_so400m.pt` with `--aux-feature-dirs cache/fast_kinematics,cache/audio_cues --person-crop-dir cache/person_crops --pseudo-label-dir cache/pseudo_labels_v6_cc --pseudo-class-balance`, then Stage-2 80/20 replay -> evaluate UCF + XD.
4. Run Tier-2 `C3_v8_burst_visual` on UCF with `--low-light-clahe --motion-roi-zoom --baseline-frame --adaptive-burst-zoom` + `val_tune`-calibrated `configs/vera_priors.json`.

- [ ] **Step 3: Full Verification Gate & Commit**

```bash
python3 -m pytest -q
python3 scripts/check_leakage.py --check-all
python3 scripts/audit_report_numbers.py
```
Document exact per-class deltas (every gain AND every honest negative) in `notes/2026-12-30-v8-per-class-80-results.md` and commit.
