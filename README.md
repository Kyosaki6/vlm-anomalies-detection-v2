# Xây dựng hệ thống Vision-RAG và đồ thị tri thức ontology cho bài toán dự đoán, phân tích hành vi bất thường trên camera CCTV

Hệ thống **Vision-RAG** kết hợp **đồ thị tri thức / ontology điều phối cảnh báo** (Alert Policy Graph)
cho bài toán dự đoán và phân tích hành vi bất thường trên camera CCTV: **SigLIP 2** trích xuất đặc trưng
khung hình → **Weakly-Supervised Temporal MIL v3b/v5** (`motion-delta` + `domain-FiLM` + đa thang `top-k`
+ **4-Expert MoE**, **SOP-cue A-Branch** và **chưng cất nhãn giả VLM-to-MIL trên `train_kb`**, `C1`) →
**Vision-RAG với FAISS** (`C2`, sinh chú thích KB bằng **Qwen3-VL-8B**) → **hợp nhất mềm tầng 2 với
`Qwen3SoftVerifier` (Qwen3-VL-8B-Instruct + 2-hop GraphRAG / VERA decomposed)** (`C3`) → **Alert Policy
Graph** → dashboard Streamlit, cùng nhánh huấn luyện liên miền **XD-Violence** và chuyển giao miền thương
mại **Data\_stec** (`D1`, phân loại 6 lớp S-TEC). Mốc zero-shot ban đầu (`A4c` / `A6`) được giữ làm baseline
đối chứng.

> **Đọc đúng thuật ngữ:** SigLIP 2 là **dual-encoder**, không phải VLM sinh ngôn ngữ — nó chỉ xuất vector
> nhúng cho từng khung hình. Phần suy luận/mô tả sự việc và kiểm chứng ngôn ngữ thị giác ở tầng 2 do
> **Qwen3-VL-8B-Instruct** (`Qwen3SoftVerifier`, mốc `C3` và sinh caption Vision-RAG KB) đảm nhiệm, và chỉ
> chạy trên các cửa sổ ứng viên đã lọc ở tầng 1.

## TL;DR kết quả

Mọi số liệu trích trực tiếp từ các file JSON đã khóa trong `results/` (tất cả `fake=false`), CI 95% tái
lấy mẫu theo **video** (`n_bootstraps=1000`, `seed=42`), và đã kiểm tra chống rò rỉ dữ liệu bằng
`python scripts/check_leakage.py --check-all` (`0 leakage`).

### 1. Tiến trình trên UCF-Crime test (290 video, 1.111.808 khung hình)

| Cấu hình | Mô tả ngắn | Micro AUC (%) `[95% CI]` | Micro AP (%) | Macro VidAUC (%) | FA/hour | Incident Recall (%) | Window Precision (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A4c` | Zero-shot Tier-1 (SigLIP 2 + `calib_normal`, τ = 1.1686) | 73.00 `[64.45, 81.15]` | — | 63.35 | 20.64 | 51.90 | 28.00 |
| `A6` | Zero-shot Tier-2 (lọc cứng, baseline cũ) | 67.90 `[58.39, 77.49]` | — | — | **0.17** | 39.70 | 49.60 |
| `C1_joint_replay` | Temporal MIL liên miền (trước v3b) | 85.68 `[80.91, 89.96]` | 26.53 | 68.81 | 7.32 | 91.67 | 65.99 |
| `C1_v3b_replay` | Temporal MIL v3b (`motion-delta` + `FiLM` + 80/20 replay) | 87.34 `[81.98, 91.37]` | 31.27 | 68.76 | 7.49 | **93.59** | **68.21** |
| `C1_v5b_distill` | MIL v5 (4-Expert MoE + SOP + distill 241 video yếu, Tier-1) | 87.53 `[82.27, 91.45]` | 34.56 | 75.93 | **2.16** | 67.95 | 49.58 |
| `C1_v5c_replay` | MIL v5c (distill toàn bộ 687 `train_kb` + replay, Tier-1) | 88.90 `[84.33, 92.41]` | 37.85 | 76.26 | 2.50 | 78.21 | 41.40 |
| `C3_v3b_replay` | MIL v3b + `Qwen3SoftVerifier` hợp nhất mềm (`cctv`) | 89.19 `[84.93, 92.52]` | 39.45 | 73.60 | 7.49 | **93.59** | 67.86 |
| `C3_v3b_ens_max` | MIL v3b + ensemble VLM (1.953 clip) | 89.72 `[85.14, 93.07]` | 41.97 | 77.59 | 7.49 | **93.59** | 67.86 |
| `C3_v5c_replay_sym` | MIL v5c + `cctv_subtle_v2` (962 clip, giảm 3.2× FA/hr) | 89.20 `[84.59, 92.72]` | 41.49 | **78.31** | 2.33 | 78.85 | 43.05 |
| **`C3_v8_burst_visual`** | **MIL v5c + burst-zoom + Motion-ROI 2× + CLAHE (962 clip, kỷ lục AUC/AP)** | **89.78** `[85.02, 93.34]` | **44.15** | 74.27 | **2.16** | 80.13 | 48.79 |
| `C3_v8_all70` | Ensemble `v5c + v6_cc` (50/50) + guarded asym VLM (1.035 clip, TB 13 lớp 79.36%) | 89.27 `[84.83, 92.79]` | 37.91 | 76.70 | 2.83 | 82.05 | 48.85 |
| **`C3_v8_v6cc_asym`** | **MIL `v6_cc` + guarded asym VLM (981 clip, 13/13 lớp > 70%, TB 13 lớp 79.76%)** | 88.11 `[83.43, 91.97]` | 35.54 | 76.54 | 6.99 | 80.13 | 44.72 |

- **Mốc zero-shot (`A4c` → `A6`):** tầng 2 lọc cứng **đổi báo động giả lấy recall** — dập 99% báo động
  giả (`20.64 → 0.17` FA/hour) và nâng window precision lên gần gấp đôi (`28.0% → 49.6%`), nhưng làm mất
  22 cửa sổ có thật nên micro AUC giảm 5.10 điểm (hiệu cặp CI 95% `[-11.42, -0.25]`).
- **Mốc v8 đột phá mới nhất (`C3_v8_burst_visual` & `C3_v8_v6cc_asym`):**
  - **`C3_v8_burst_visual`** (`results/eval_C3_v8_burst_visual_ucf.json`): kết hợp `C1_v5c_replay` với thu phóng mật độ khung hình cao quanh đỉnh sự cố (`--adaptive-burst-zoom`), Motion-ROI 2×, LAB CLAHE và khung nền cùng camera đạt kỷ lục toàn cục mới trên UCF-Crime: **89.78%** micro AUC `[85.02, 93.34]` (sánh ngang MTFL SOTA `89.78%`) và **44.15%** micro AP (`+2.07%` AP) chỉ với **962 clip VLM** (`2.16` FA/hr).
  - **`C3_v8_v6cc_asym`** (`results/eval_C3_v8_v6cc_asym_ucf.json`, `981` clip): kết hợp `C1_v6_cc_replay` với bảo vệ khung nền (`--baseline-max-score 0.25`) và hợp nhất VLM bất đối xứng (`--vlm-weight-down 0.10 --boost-trigger-threshold 0.30`) đưa **toàn bộ 13/13 lớp UCF-Crime vượt ngưỡng >70% VidAUC** (`min = 70.69%` `Shoplifting`, `Arson 74.01%`, `Explosion 71.12%`, **TB 13 lớp = 79.76%**, Micro AUC **88.11%** `[83.43, 91.97]`, `6.99` FA/hr); cùng nhánh cân bằng **`C3_v8_all70`** (`v5c+v6_cc` 50/50) đạt **89.27%** Micro AUC / **2.83** FA/hr / **79.36%** TB 13 lớp. Chi tiết: `notes/2026-12-31-all-labels-above-70-results.md`.
- **Mốc chưng cất v5c / v6_cc (Tier-1 only, 0 lượt gọi VLM lúc test):** `C1_v5c_replay` đạt **88.90%** AUC
  (`2.50` FA/hour); `C1_v6_cc_replay` (chưng cất có điều kiện lớp trên `399` video `train_kb`) lập kỷ lục lớp yếu
  với **`Shoplifting` 69.12%**, **`Arson` 70.52%**, **`Burglary` 82.58%** (`joint`), **`Robbery` 96.65%**.
  Chi tiết: `report/v8_research_progress_report.md` & `notes/2026-12-30-v8-per-class-80-results.md`.

### 2. Đa tập dữ liệu & Chuyển giao miền (XD-Violence + `Data_stec` D1)

| Tập dữ liệu | Cấu hình | Kết quả chính | Ghi chú & giới hạn đã biết |
|---|---|---|---|
| **XD-Violence** (799 video đa nhãn) | `C1_v5c_distill_all_xd` (**Tier-1 only, 0 VLM calls**) / `C2_v5c_pseudo_xd` (**Vision-RAG**) | **94.89%** micro AUC `[93.92, 95.71]`, **82.41%** micro AP, **2.49 FA/hour** (`C2_v5c_pseudo_xd`: **94.21%** AUC, **75.55%** AP, **2.90 FA/hr**, `w2_rag=0.3`) | Kỷ lục mới trên XD-Violence, vượt cả mốc Tier-2 VLM trước (`C3_v3b_asym`: `93.62%` AUC / `75.68%` AP); `C2_v5c_pseudo_ucf` đạt **88.72%** AUC / **37.95%** AP / **2.50 FA/hr** với `w2_rag=0.1` |
| **`Data_stec` (`D1_v8`)** (nghiên cứu tình huống vệ sinh dữ liệu & chuyển giao miền S-TEC) | Kiểm toán vệ sinh (`--deduplicate --strict-guard-policy --group-cv`) + đơn miền sạch **`SmartHome-Bench` Ring (`237` clip độc nhất, nhãn gốc)** (`eval_D1_v8_smarthome_ring_v5c.json`) | **Đơn miền sạch `smarthome_ring` (`n=237`, 0 trùng lặp, 0 train trên Ring):** Zero-shot video AUC **85.27%** (`v5c_replay`, `+9.85%` so với `v2` `75.42%`, `Normal` TB `0.3419` vs `Anomalous` `0.8497`), 5-fold Group-CV OOF Acc **83.12–83.54%**, `Normal` **0.9249**, `Stealing` **0.7126–0.7356**, `Unauthorized_Access` **0.3200** (`n=13`); **Đa miền khử trùng + Group-CV (`n=336` sạch / `309` nhóm):** OOF Acc **73.51%**, `Fighting` **0.7397** | Kiểm toán `results/datastec_hygiene_audit.json` phát hiện **42** clip trùng lặp (`12` nhãn mâu thuẫn), `169` clip ngoài phạm vi động vật/thú cưng, `28` clip bảo vệ cùng 1 buổi quay và `3` clip đuôi `_0` trong `TRỘM CẮP`; AUC gộp đa miền (`34.00%`) bị đảo do lệch miền Ring vs bãi đỗ xe/bảo vệ VN (`0` clip `Normal`), đã giải quyết bằng đánh giá đơn miền (`85.27%`) |

Dữ liệu đã tính sẵn trong repo: 290 kết quả tầng 1 zero-shot (`results/run_A4c/`), 307 cửa sổ đã được VLM
thật kiểm chứng (`results/verify/`, 129 xác nhận), **101 cảnh báo trong 72 video**, các file đánh giá
`eval_C1/C2/C3/D1*.json`, và 9 hình cho báo cáo (`results/figures/01..09*.png`).

## Hệ thống chạy thế nào

```
Video ──> lấy mẫu 1 fps ──> SigLIP 2 (cache .npy)
                              │
        ┌─────────────────────┴────────────────────────────────────────┐
        │ NHÁNH CHÍNH — VISION-RAG + MIL v3b + QWEN3-VL (C1 → C2/C3/D1)│
        │  C1: TemporalMILModel v3b (motion-delta + domain-FiLM +      │
        │      multi-scale top-k, 80/20 replay)                        │
        │  C2: Vision-RAG FAISS retrieval (KB caption bởi Qwen3-VL-8B) │
        │  C3: Qwen3SoftVerifier (Qwen3-VL-8B + 2-hop GraphRAG fusion) │
        │  D1: MIL-attention + SigLIP 2 prototypes (đầu 6 lớp S-TEC)   │
        ├──────────────────────────────────────────────────────────────┤
        │ BASELINE ĐỐI CHỨNG ZERO-SHOT (A4c → A6)                      │
        │  Tầng 1: prompt tổng quát → robust_normalize (calib_normal)  │
        │          → top-k pooling + EMA/median → candidate windows    │
        │  Tầng 2: lọc cứng theo chunk (baseline cũ, giữ nguyên kết quả│
        │          để so sánh trong Chương 4)                          │
        └─────────────────────┬────────────────────────────────────────┘
                              │
        Typer / S-TEC head ──> Alert Policy Graph (YAML → NetworkX)
                              │
                    Dashboard Streamlit (replay)
```

Bốn nguyên tắc thiết kế được khóa bằng test và kiểm toán tự động:

1. **Không rò rỉ nhãn ở nhánh zero-shot:** prompt phát hiện chỉ dùng câu tổng quát ("an unusual event is
   happening"), không chứa tên lớp ("fighting", "explosion"). Tên lớp chỉ xuất hiện ở bước gọi tên.
2. **Không hiệu chỉnh trên tập test:** ngưỡng `A4c` (τ = 1.1686) lấy từ phân vị 95% của 60 video
   `calib_normal`; nhánh MIL kiểm tra tách train/val/test bằng `scripts/check_leakage.py --check-all`.
3. **Cửa sổ bị VLM loại (lọc cứng) không bao giờ thành cảnh báo:** chặn hai lần (build + policy), có test khóa.
4. **Không giả lập kết quả:** mọi backend GPU đều có `Fake*` chỉ dùng cho test/`--fake`; đường chạy thật
   raise lỗi rõ ràng nếu thiếu model/cache.

## Cài đặt và chạy

```bash
pip install -r requirements.txt            # thư viện lõi (bao gồm faiss-cpu cho RAG)
pip install -r requirements-dev.txt        # thêm pytest cho test CPU, không tải model
pip install -r requirements-app.txt        # thêm streamlit để mở dashboard

python -m pytest -q                        # 1.038 passed (~51 s trên CPU), không cần GPU
python -m streamlit run app/streamlit_app.py   # dashboard đọc results/run_A4c/ (dữ liệu thật)
```

Dashboard mở tab **Replay** (chọn video, xem timeline điểm theo thời gian, cửa sổ tô màu theo verdict,
danh sách cảnh báo kèm lực lượng ứng cứu) và tab **Overview** (bảng ablation, điểm vận hành A6, chi phí).

> ⚠️ Đừng chạy `streamlit run app/streamlit_app.py -- --demo`. Cờ đó hiển thị **dữ liệu tổng hợp**
> (điểm ngẫu nhiên, verifier giả) để thử giao diện, và app tự in cảnh báo "DEMO DATA". Khi trình diễn,
> chạy lệnh trơn như trên.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `vad/` | Thư viện lõi: `types.py`/`interfaces.py` (hợp đồng), `embed/` (SigLIP 2 + CLIP, cache), `score/`, `temporal/`, `models/` (`TemporalMILModel` v3b), `rag/` (FAISS KB store), `train/`, `verify/` (`VLMVerifier` + `Qwen3SoftVerifier`), `graph/` (Alert Policy), `eval/` (AUC/AP, video bootstrap, FA/hour), `datasets/` (UCF-Crime, XD-Violence, sharding), `leakcheck.py` |
| `scripts/` | Nhánh zero-shot: `precompute_embeddings.py`, `fetch_cache.py`, `run_benchmark.py`, `calibrate_threshold.py`, `export_windows.py`, `run_verify.py`, `build_results.py`, `eval_tier2.py`, `eval_vlm_typing.py`, `make_figures.py`. Nhánh MIL/RAG/v5/D1: `train_temporal_mil.py`, `eval_temporal_mil.py`, `generate_train_pseudo_labels.py`, `mine_rag_kb.py`, `caption_rag_kb.py`, `eval_c2_rag.py`, `eval_c3_soft_vlm.py`, `eval_datastec.py`, `check_leakage.py`, `make_v3b_figures.py` |
| `app/` | `data.py` (đọc `RunResult`, không import streamlit), `streamlit_app.py` |
| `configs/` | `prompts.yaml` (prompt phát hiện/gọi tên), `policy.yaml` (zone, khung giờ, leo thang) |
| `manifests/` | `ucf_test.csv` (290), `ucf_calib_normal.csv` (60), `ucf_train*.csv`, `ucf_val_tune.csv`, `xd_train*.csv`, `xd_val_tune.csv`, `xd_test.csv` (799), `own_demo*.csv` (7 clip demo) |
| `results/` | Kết quả đã tính sẵn: `ablation_A*.json`, `run_A4c/` (290 + windows), `verify/` (307), `eval_C1/C2/C3/D1*.json`, `figures/` (9 hình `01..09`), `vlm_typing_eval*.json` |
| `report/` | Báo cáo tiếng Việt: chương `01`–`04`, `04b-trained.md`, `04c-v3b-and-datastec.md`, `05-ket-luan.md`, `06-phu-luc.md`, `refs.md` |
| `notes/` | Nhật ký thí nghiệm, giao thức đăng ký trước, phân tích lỗi và kế hoạch thực thi |
| `tests/` | `tests/vad_suite/` — 1.038 test chạy trên CPU, không cần GPU hay tải model |

## Kết quả chi tiết

- **Ablation zero-shot (`report/04-thuc-nghiem.md` §4.2, nguồn `results/ablation_A*.json`):** A0 CLIP B/32
  **48.77** → A1 SigLIP 2 **65.87** → A2 prompt ensemble **72.39** → A3/A4/A5 chuẩn hóa theo từng video làm
  micro AUC giảm (`58.99 / 58.41 / 57.08`) → A3c/A4c chuẩn hóa theo `calib_normal` trở lại **73.00** (A5c
  thêm normal memory giảm 8.1 điểm còn `64.95`) → A6 thêm VLM lọc cứng **67.90**.
- **Cổng kiểm chứng A0:** tái lập ZS-CLIP của LAVAD cho **48.77** (`CI [38.30, 59.40]`), thấp hơn mốc 53.16
  và nằm ngoài dải 50.2–56.2 đặt trước (mốc bài báo vẫn nằm trong CI). Chi tiết debug: `notes/a0-gate.md`.
- **Gọi tên sự kiện (C7e, 62 cửa sổ xác nhận ∩ GT):** VLM **83.9%** (52/62) vs typer zero-shot **24.2%**
  (15/62) vs đoán mò 7.7%. Mẫu lệch lớp (73% rơi vào 4 lớp) nên **không** trích thành "VLM gọi tên đúng 84%
  mọi sự cố".
- **Mở rộng MIL v3b, XD-Violence & `Data_stec` (`report/04c-v3b-and-datastec.md`):**
  - `C3_v3b_replay` trên UCF-Crime cải thiện mạnh `Fighting (+28.11%)`, `Explosion (+16.31%)`,
    `Stealing (+13.60%)`, `RoadAccidents (+10.66%)`, nhưng giảm cục bộ ở `Burglary (-16.60%)`,
    `Robbery (-15.01%)`, `Abuse (-7.32%)`; `Shoplifting` còn thấp (`61.73%` VidAUC).
  - `C2` FAISS RAG đạt **85.68%** AUC trên UCF-Crime và **91.27%** AUC (`62.12%` AP) trên XD-Violence
    (unified KB).
  - `Data_stec` `D1_v7–v8` (nghiên cứu tình huống vệ sinh dữ liệu & chuyển giao miền): kiểm toán `scripts/audit_datastec_hygiene.py`
    khử sạch **42** clip trùng lặp (`12` nhãn mâu thuẫn), tách **169** clip ngoài phạm vi và nhóm **28** clip bảo vệ
    cùng buổi quay vào Group-CV; trên tập đơn miền sạch **`smarthome_ring` (`n=237` clip độc nhất, nhãn gốc SmartHome-Bench)**,
    hệ thống đạt **85.27%** zero-shot video AUC (`v5c_replay`, `+9.85%` so với `v2` `75.42%`) và **83.12–83.54%** 5-fold Group-CV OOF Acc (`Normal 0.9249`, `Stealing 0.7126–0.7356`,
    `Unauthorized_Access 0.3200`). Chi tiết: `notes/2026-12-29-datastec-hygiene-results.md` & `report/v8_research_progress_report.md`.

## Clip demo

7 clip ngắn tải từ iStock (bản preview có watermark, **chưa mua licence**). Hiện chỉ có manifest và nhãn tay
(`manifests/own_demo*.csv`); **chưa** chạy qua pipeline và **không** có kết quả trong `results/`. Các clip
này **không tham gia bất kỳ số liệu benchmark nào**.

## Tái lập

### Nhánh chính: Vision-RAG, Temporal MIL v3b (`C1`–`C3`) & `Data_stec` (`D1`)

```bash
# Kiểm tra chống rò rỉ dữ liệu trên toàn bộ manifest/split
python scripts/check_leakage.py --check-all

# Huấn luyện & đánh giá Temporal MIL v3b (C1), Vision-RAG (C2, KB caption bằng Qwen3-VL-8B),
# hợp nhất mềm Qwen3-VL-8B + 2-hop GraphRAG (C3) và chuyển giao Data_stec (D1)
python scripts/train_temporal_mil.py --help
python scripts/eval_temporal_mil.py --help
python scripts/caption_rag_kb.py --help
python scripts/eval_c2_rag.py --help
python scripts/eval_c3_soft_vlm.py --help
python scripts/eval_datastec.py --help

# Sinh 4 hình báo cáo cho Chương 4c (06..09 trong results/figures/)
python scripts/make_v3b_figures.py
```

### Baseline đối chứng Zero-Shot (`A4c` → `A6`, lưu trữ Chương 4)

```bash
# 0) Tải embedding cache đã tính sẵn (~101 MB, có kiểm SHA-256)
python scripts/fetch_cache.py

# 1) Kiểm chuẩn tầng 1
python scripts/run_benchmark.py --manifest manifests/ucf_test.csv --ablation A4c \
    --calib-manifest manifests/ucf_calib_normal.csv --out-dir results

# 2) Hiệu chỉnh ngưỡng trên calib_normal (KHÔNG dùng tập test)
python scripts/calibrate_threshold.py --ablation A4c --calib-manifest manifests/ucf_calib_normal.csv

# 3) Tầng 2 baseline lọc cứng (mốc A6 lịch sử) trên các cửa sổ ứng viên
python scripts/run_verify.py --manifest manifests/ucf_test.csv --windows-dir results/windows \
    --out-dir results/verify --k 4

# 4) Dựng RunResult + cảnh báo cho dashboard
python scripts/build_results.py --manifest manifests/ucf_test.csv \
    --calib-manifest manifests/ucf_calib_normal.csv --ablation A4c --threshold 1.1686 \
    --threshold-source calib_normal --verify-dir results/verify --out-dir results/run_A4c

# 5) Đánh giá, gọi tên, xuất hình
python scripts/eval_tier2.py --manifest manifests/ucf_test.csv --verify-dir results/verify
python scripts/eval_vlm_typing.py
python scripts/make_figures.py
```

## Báo cáo và tài liệu

- `report/README.md` — cấu trúc báo cáo, trạng thái từng chương, lệnh xuất PDF/DOCX bằng Pandoc.
- `report/04-thuc-nghiem.md` — thực nghiệm zero-shot (`A0`–`A6`), typing và chỉ số vận hành.
- `report/04c-v3b-and-datastec.md` — kết quả MIL v3b, XD-Violence, chẩn đoán theo lớp và `Data_stec` `D1`.
- `report/v8_research_progress_report.md` — báo cáo tổng hợp tiến độ nghiên cứu v7–v8 mới nhất (kỷ lục `89.78%` AUC / `44.15%` AP, `13/13` lớp UCF-Crime > 70%, XD-Violence `94.89%` / `82.41%` AP, `Data_stec` `85.27%`).
- `notes/2026-12-31-all-labels-above-70-results.md` — kết quả & phân tích từng lớp khi đẩy toàn bộ **13/13 lớp UCF-Crime > 70% VidAUC** (`C3_v8_v6cc_asym`, `C3_v8_all70`, `C3_v8_burst_asym`).
- `notes/2026-12-30-v8-per-class-80-results.md` — nhật ký thí nghiệm v8 (`C3_v8_burst_visual`, `C1_v6_cc`, `D1_v8`).
- `notes/2026-12-22-v5-research-results.md` — tổng hợp đầy đủ kết quả nâng cấp v5 (4-Expert MoE, chưng cất nhãn giả VLM-to-MIL `v5b`/`v5c`, VERA GraphRAG, `Data_stec` debias/peak-zoom).
- `notes/a6-protocol.md` — giao thức đánh giá tầng 2, commit **trước** khi có verdict.
- `notes/a6-handcheck.md` — kiểm tay 20 cửa sổ (precision 6/10, mẫu nhỏ, không kiểm được bỏ sót).
- `notes/a7-fp-analysis.md` — phân tích 5 lost true positive và 1 báo động giả sống sót.
- `notes/own-clips.md` — nguồn và nhãn của 7 clip demo (chưa chạy pipeline).

## License

MIT — © 2026 Kyosaki6, xem [LICENSE](LICENSE).
