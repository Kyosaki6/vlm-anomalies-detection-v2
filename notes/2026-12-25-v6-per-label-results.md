# Per-Label Breakthrough v6 — Code & Phase 0 CPU Results (2026-12-25)

**Branch:** `feat/v6-per-label-breakthrough`  
**Plan:** `docs/superpowers/plans/2026-12-25-v6-per-label-breakthrough.md`  
**Host:** NVIDIA GB10 (`gx10@aitopatom-d4ac`) — Phase 0 ran CPU-only (`CUDA_VISIBLE_DEVICES=""`).  
**GB10 GPU Gate (`notes/gb10-gate.md`):** Three consecutive same-day readings on `2026-12-25` (`16:54`, `17:18`, `19:43+07:00`) all returned **no-go** (`94–95%` util, `72–78 °C`, foreign `acl2027_cutover` and `mixedwm` compute PIDs active). Per gate rules, Phases 1–5 GPU runs stay cleanly blocked until a same-day `go` reading lands.  
**Zero leakage verified:** `python3 scripts/check_leakage.py --check-all` → `OK: 0 leakage` (`UCF` 290/1363/247, `XD` 799/3337/613).  
**Offline CPU test suite:** `python3 -m pytest -q` → **972 passed** in 62.38s (0 failures).

---

## 1. Completed Code Tracks (Tasks 1–8)

All 8 v6 architectural tracks are implemented, unit-tested, and committed on `feat/v6-per-label-breakthrough` (`1b5f786`..`6b1fa60`):
- **Normal-Anchored Memory + 2nd-Order Acceleration (`Δ²e_t`) + Semantic 4-Expert MoE + Class-Balanced Pseudo Loss** (`39bb238`)
- **Native-2fps `pseudo_peak` Crops + Normal-Anchored Debiasing** (`da0f76f`)
- **Class-Conditioned SOP Teacher + Relative Calibration for UCF + XD Pseudo-Labels** (`0799eb6`)
- **VLM-Verified A-Branch Vision-RAG FAISS KB Mining** (`b5dcc57`)
- **Visual Prompting (Motion-ROI Zoom + Low-Light CLAHE + Baseline Frame) + `val_tune` VERA Prior Calibration** (`e019573`)
- **`Data_stec` Dual-Stream, Tri-Phase, 6-D Pose Physics (OpenCV Silhouette + YOLO), UCF RAG Bridge, and MIL-Peak Pairwise VLM** (`d8eaf2b`, `6b1fa60`)

---

## 2. Phase 0 CPU-Only Results (Zero GPU Inference)

### 2.1 Vision-RAG (`C2`) Revival with VLM-Verified `v5c` Pseudo-Labeled KB

| Run | Dataset | Micro AUC | Micro AP | Artifact |
|---|---|---:|---:|---|
| **`C2_v5c_pseudo_ucf`** | **UCF (290)** | **88.72%** | **37.95%** | `results/eval_C2_v5c_pseudo_ucf.json` |
| **`C2_v5c_pseudo_xd`** | **XD (799)** | **94.21%** | **75.56%** | `results/eval_C2_v5c_pseudo_xd.json` |

### 2.2 Step 0A — Majority-Anomaly Inversion Diagnostic (`v5c_replay`)

Re-evaluating `checkpoints/temporal_mil_v5c_replay_so400m.pt` with `--debias-beta 0.0` reproduced the exact `88.90%` AUC / `37.85%` AP of `eval_C1_v5c_replay_ucf.json` (`Arson007` `29.8%`, `Assault006` `54.6%`, `Shoplifting031` `0.0%`, `Vandalism007` `37.5%`), confirming that `v5c_replay` already ran at `debias_beta=0.0` and that majority-anomaly inversion originates inside the model's `use_bg_delta` branch subtracting the video's own mean—directly validating the Phase 2 switch to `--num-normal-memory 64` (normal-anchored memory).

### 2.3 `Data_stec` (`D1_v6`) CPU-Only Physics + UCF RAG Bridge + Nighttime-Normal Ablations

| Run | Labelled N | OOF Acc | 6-Class Macro F1 | `Unauthorized_Access` | `Fallen_Person` | `Sleeping_On_Duty` | `Stealing` | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `D1_v3_motion` (baseline) | 141 | 0.7589 | 0.6293 | 0.0000 | 0.5714 | 0.6667 | 0.8257 | `results/eval_D1_v3_motion_datastec.json` |
| `D1_v6_dual_141` (dual-stream) | 141 | 0.7305 | 0.5522 | 0.0000 | 0.6111 | 0.3077 | **0.8491** | `results/eval_D1_v6_dual_141_datastec.json` |
| `D1_v6_ragbridge_141` (+UCF RAG) | 141 | 0.7801 | 0.6508 | 0.0000 | 0.6286 | 0.7059 | 0.8333 | `results/eval_D1_v6_ragbridge_141_datastec.json` |
| `D1_v6_phys_rag5c_141` (+Pose +`v5c` RAG) | 141 | 0.7730 | 0.6508 | 0.0000 | **0.6452** | **0.7368** | 0.8214 | `results/eval_D1_v6_phys_rag5c_141_datastec.json` |
| **`D1_v6_phys_ragjoint_141` (+Pose +Joint RAG)** | **141** | **0.7872** | **0.6531** | 0.0000 | **0.6452** | 0.7000 | 0.8142 | `results/eval_D1_v6_phys_ragjoint_141_datastec.json` |
| `D1_v6_ragbridge_167` (curated +26) | 167 | 0.6228 | **0.5947** | 0.1875 | 0.6250 | 0.5556 | 0.6207 | `results/eval_D1_v6_ragbridge_167_datastec.json` |
| `D1_v6_phys_ragjoint_167` (curated +26) | 167 | 0.6407 | 0.5831 | 0.1429 | 0.5652 | 0.5263 | 0.6885 | `results/eval_D1_v6_phys_ragjoint_167_datastec.json` |
| `D1_v6_phys_ragjoint_194` (+27 night Normals) | 194 | 0.5567 | 0.5221 | **0.1935** | 0.5714 | 0.5455 | 0.5280 | `results/eval_D1_v6_phys_ragjoint_194_datastec.json` |

**Key `Data_stec` Phase 0 findings:**
1. **New 141-labelled record (`D1_v6_phys_ragjoint_141`):** Combining zero-GPU 6-D OpenCV silhouette pose physics + UCF Vision-RAG bridge lifted 141-labelled OOF accuracy to **`78.72%`** (`+2.83%`), 6-class Macro F1 to **`0.6531`** (`+0.0238`), `Fallen_Person` to **`0.6452`** (`+0.0738`), and `Sleeping_On_Duty` to **`0.7368`** (`+0.0701` under `v5c` RAG).
2. **Dual-stream background subtraction (`D1_v6_dual_141`) hurt `Sleeping_On_Duty` (`0.667 → 0.308`)** because subtracting the video mean removes static posture signal, while lifting `Stealing` to **`0.8491`**.
3. **Adding 27 nighttime `SmartHome Bench LLM` `Normal` clips (`194`)** lifted `Unauthorized_Access` to **`0.1935`** but dropped zero-shot video AUC (`0.9295 → 0.5457`), confirming that `temporal_mil_so400m_v2` fires at `~0.91` on nearly all nighttime doorbell cameras regardless of anomaly—showing why Phase 5B MIL-guided pairwise VLM tie-breaking is needed once GPU opens.

---

## 3. Blocked GPU Phases (Phases 1–5, Ready to Launch on Next `go` Gate)

All v6 code is committed and verified (`972 passed`, `0 leakage`). Once `nvidia-smi` on GB10 reports `< 10%` util and zero foreign compute PIDs (logged in `notes/gb10-gate.md`), execute Phases 1 → 5 from `docs/superpowers/plans/2026-12-25-v6-per-label-breakthrough.md`:
1. **Phase 1:** Class-conditioned SOP teacher pseudo-labels (`--class-conditioned --relative-norm`) on UCF + XD weak classes (`cache/pseudo_labels_v6_cc/`).
2. **Phase 2:** Train `C1_v6_joint` & `C1_v6_replay` (`--num-normal-memory 64 --use-accel-delta --semantic-moe-weight 0.15 --crop-mode pseudo_peak`).
3. **Phase 3:** Rebuild `index/rag_so400m_v6` & evaluate `C2_v6_rag`.
4. **Phase 4:** Calibrate VERA priors on `val_tune` + visual prompting (`--motion-roi-zoom --low-light-clahe --baseline-normal-frame`) → `C3_v6`.
5. **Phase 5:** Pairwise VLM tie-breaking on `Data_stec` (`D1_v6`).
