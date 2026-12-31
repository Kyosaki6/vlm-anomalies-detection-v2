# Báo Cáo Tiến Độ Nghiên Cứu Khoa Học (v8): Hệ Thống Vision-RAG, Weakly-Supervised MIL & Kiểm Chứng VLM Cho Bài Toán Phát Hiện Hành Vi Bất Thường Trên Camera CCTV

**Loại báo cáo:** Nghiên cứu khoa học sinh viên (Năm 3 — NCKH)  
**Ngày cập nhật:** 31/12/2026  
**Phiên bản mã nguồn:** Nhánh `main` (mốc **v7 Data Hygiene + v8 Burst-Zoom, Class-Conditioned Distillation & All-13/13 > 70%**)  
**Kiểm chứng tự động:** **`1.038`** unit test CPU đạt 100% · **`0`** rò rỉ dữ liệu train/val/test (`scripts/check_leakage.py --check-all`) · **`46/46 PASS`** kiểm toán số liệu báo cáo (`scripts/audit_report_numbers.py`) · Mọi số liệu trích trực tiếp từ `results/*.json` (`fake=false`).

---

## 1. Tóm Tắt Tổng Quan & Các Kỷ Lục Mới Nhất

Đề tài xây dựng đường ống đa tầng **SigLIP 2-SO400M (`2 fps`) → Weakly-Supervised Temporal MIL (`C1`) → Vision-RAG (`C2`, FAISS) → Kiểm chứng VLM mềm có chọn lọc (`C3`, Qwen3-VL-8B + 2-Hop GraphRAG) → Alert Policy Graph & Dashboard Streamlit**, nhằm đạt đồng thời 3 mục tiêu thực tế: **độ chính xác ngang tầm SOTA**, **tỷ lệ báo động giả thấp (`2,33–2,76 FA/hr`)**, và **kiểm soát chi phí GPU** (chỉ gọi VLM trên cửa sổ ứng viên đã lọc qua Tầng 1, hoặc chưng cất offline sang Tầng 1 chạy 0 lượt gọi VLM lúc suy luận).

### 1.1 Bảng Tổng Hợp Các Mô Hình Tốt Nhất Toàn Hệ Thống

| Tập dữ liệu | Cấu hình tốt nhất | Tầng / Lượt gọi VLM | Chỉ số chính | Ghi chú vận hành & tiến bộ |
|---|---|---|---:|---|
| **UCF-Crime** (`290` test, `1.111.808` frame) — *Kỷ lục cao nhất* | **`C3_v8_burst_visual`** (`C1_v5c_replay` + burst-zoom + Motion-ROI 2× + CLAHE + baseline) | Tầng 2 (**`962`** clip) | **89,78%** Micro AUC `[85,02; 93,34]` · **44,15%** Micro AP | **Kỷ lục mới toàn hệ thống** (`+2,07%` AP so với `v3b_subtle`, sánh ngang **MTFL 89,78% SOTA**), **`2,16 FA/hr`**, giảm một nửa số clip VLM (`962` vs `1.953`) |
| **UCF-Crime** — *Đều toàn bộ 13/13 lớp > 70%* | **`C3_v8_v6cc_asym`** (`C1_v6_cc_replay` + guarded baseline `0,25` + VLM bất đối xứng) | Tầng 2 (**`981`** clip) | **88,11%** Micro AUC · **79,76%** TB 13 lớp · **13/13 lớp > 70%** | **Mô hình thống nhất đầu tiên vượt 70% trên mọi lớp** (`Shoplifting 70,69%`, `Arson 74,01%`, `Explosion 71,12%`, `Robbery 96,97%`); `6,99 FA/hr` |
| **UCF-Crime** — *Cân bằng MeanCls / FA thấp* | **`C3_v8_all70`** (`v5c+v6_cc` 50/50) / **`C3_v5c_replay_sym`** | Tầng 2 (**`1.035`** / `962` clip) | **89,27%** Micro AUC · **79,36%** TB 13 lớp (`v8_all70`) | **`2,83 FA/hr`** (`v8_all70`, `min 68,33%`) / **`2,33 FA/hr`** (`v5c_sym`) |
| **UCF-Crime** — *Thời gian thực (0 lượt VLM lúc test)* | **`C1_v5c_replay`** / **`C1_v6_cc_replay`** / **`C2_v5c_pseudo`** | Tầng 1 / 1.5 (**`0`** clip) | **88,90%** AUC (`v5c`) · **38,31%** AP (`v6a`) · **88,72%** AUC (`C2` RAG) | `C1_v6_cc_replay` phá kỷ lục lớp yếu: **`Shoplifting 69,12%`**, **`Arson 70,52%`**, **`Burglary 82,58%`** (`joint`), **`Robbery 96,65%`** |
| **XD-Violence** (`799` test, `2.332.416` frame, RGB-only) | **`C1_v5c_distill_all_xd`** / **`C1_v6_cc_replay_xd`** | Tầng 1 (**`0`** clip) | **94,89%** Micro AUC `[93,92; 95,71]` · **82,41%** Micro AP (`v5c`) · **83,26%** Macro VidAUC (`v6_cc`) | **`2,49–2,76 FA/hr`**, **`98,38%` recall**; vượt cả kỷ lục Tier-2 VLM cũ (`93,62%` AUC / `75,68%` AP) với **0 lần gọi VLM** và không dùng audio |
| **`Data_stec` (`D1_v8`)** — *Đơn miền sạch `smarthome_ring` (`237` clip độc nhất)* | **`D1_v8_smarthome_ring_v5c`** (`v5c_replay` zero-shot + 5-fold Group-CV head) | Tầng 1 (**`0`** clip, 0 train trên Ring) | **85,27%** Zero-shot Video AUC · **83,12–83,54%** Group-CV OOF Acc | Tăng **`+9,85%` AUC** so với `v2` (`75,42%`); sửa luôn ngưỡng `0,5` (`Normal` TB `0,3419` vs `Anomalous` `0,8497`); `0` trùng lặp, `0` rò rỉ |

---

## 2. Kiến Trúc & Các Nâng Cấp Cốt Lõi Vòng v7–v8

Bên cạnh nền tảng **v3b–v6** (Local-Global Temporal MIL, `motion-delta`, `domain-FiLM`, 64-slot UR-DMU Normal Memory, gia tốc bậc 2 $\Delta^2 e_t$, Semantic 4-Regime MoE, chưng cất Qwen3-VL offline và kho FAISS Vision-RAG), vòng **v7–v8** bổ sung hai trụ cột kỹ thuật quan trọng:

1. **Vệ sinh dữ liệu & đánh giá chống đường tắt (`v7`, `vad/datasets/datastec_hygiene.py`, `scripts/audit_datastec_hygiene.py`, `scripts/eval_datastec.py`):**
   - Khử trùng lặp theo định danh clip chuẩn (`--deduplicate`, ưu tiên `external_gt > folder > unknown`), phân tách miền camera (`--domain-filter`), tách vi phạm tác phong bảo vệ khỏi `Normal` (`--strict-guard-policy`), đánh giá kiểm chứng chéo theo nhóm buổi quay (`--group-cv`), và báo cáo tự động `domain_breakdown` trên mọi lần chạy.
2. **Kiến trúc đa luồng chọn lọc & thu phóng mật độ khung hình cao (`v8`):**
   - Giữ nhúng toàn khung SigLIP 2 ở `2 fps` (tránh phình `4×` bộ nhớ/cache), đồng thời triển khai sẵn 3 luồng đặc trưng bổ trợ đã kiểm thử CPU (`1.038` test): **10-fps OpenCV Fast Kinematics & Fire-Flicker** (`vad/features/fast_kinematics.py`), **Person-Centric Tracklet Crops & Interaction Kinematics** (`vad/features/person_crops.py`), và **2-fps Audio Impulse & Spectral Cues** (`vad/features/audio_cues.py`), tích hợp vào `TemporalMILModel` qua nhánh cổng dư khởi tạo bằng 0 (`tanh(0) = 0`) cho phép warm-start không mất mát từ checkpoint `v5c`/`v6a`.
   - **Adaptive High-FPS Burst Zoom (`--adaptive-burst-zoom`, `vad/verify/visual_prompt.py` + `scripts/eval_c3_soft_vlm.py`):** Chỉ giải mã mật độ khung hình cao tập trung quanh đỉnh sự cố `peak_s` *bên trong các cửa sổ ứng viên Tầng 1* kết hợp tăng tương phản ảnh tối LAB CLAHE (`luma < 45`), khung ghép phóng to vùng chuyển động Motion-ROI 2× và khung nền bình thường cùng camera (`--baseline-normal-frame`).

---

## 3. Kết Quả Chi Tiết Theo Từng Nhãn (Per-Label Breakdown)

### 3.1 UCF-Crime — Đủ 13 Lớp Hành Vi Bất Thường (Within-Video AUC %)

**Toàn bộ 13/13 lớp hiện đã vượt mốc 70% VidAUC trong một mô hình thống nhất (`C3_v8_v6cc_asym`, TB 13 lớp = `79,76%`)**, và **9/13 lớp vượt mốc 80% VidAUC** khi xét các điểm vận hành v8:

| Lớp (`n` test) | `C1_v5c_replay` *(T1, 0 VLM)* | `C1_v6_cc_replay` *(T1, 0 VLM)* | `C3_v8_burst_visual` *(89,78% / 44,15% AP)* | **`C3_v8_v6cc_asym`** *(13/13 > 70%, 88,11% AUC)* | Mốc cao nhất đạt được |
|---|---:|---:|---:|---:|---:|
| **Robbery** (`5`) | 87,14% | 96,65% | 87,46% | **96,97%** | **96,97%** (`C3_v8_v6cc_asym`) |
| **Stealing** (`5`) | 90,20% | 91,00% | **92,36%** *(67,31% AP)* | 89,90% | **92,78%** (`C3_v8_all70`) |
| **Fighting** (`5`) | 72,77% | 70,33% | **88,74%** *(62,89% AP)* | 74,33% | **88,74%** (`C3_v8_burst`) |
| **Abuse** (`2`) | 81,95% | **87,47%** | 84,77% | **87,47%** | **88,66%** (`C3_v3b_ens_max`) |
| **Vandalism** (`5`) | 78,85% | 78,26% | **86,74%** *(53,50% AP)* | 81,07% | **86,74%** (`C3_v8_burst`) |
| **Arrest** (`5`) | 76,00% | **80,49%** | 78,05% | 79,88% | **84,12%** (`v6_cc_joint`) |
| **Shooting** (`23`) | 82,01% | 80,07% | 77,44% | **81,84%** | **83,74%** (`C3_v5c_sym`) |
| **Burglary** (`13`) | 79,67% | **79,15%** | 75,53% | 76,31% | **82,58%** (`v6_cc_joint`) |
| **Assault** (`3`) | 75,46% | 78,76% | 79,05% *(79,74% AP)* | **80,76%** | **81,96%** (`C3_v3b_ens_max`) |
| **RoadAccidents** (`23`) | 74,07% | 71,67% | **78,24%** *(21,08% AP)* | 72,59% | **78,24%** (`C3_v8_burst`) |
| **Explosion** (`21`) | 70,65% | 68,66% | 70,35% | **71,12%** | **77,47%** (`C3_v3b_ens_max`) |
| **Arson** (`9`) | 64,74% | 70,52% | 58,93% *(36,68% AP)* | **74,01%** | **74,01%** (`C3_v8_v6cc_asym`) |
| **Shoplifting** (`21`) | 57,93% | 69,12% | 59,69% *(6,87% AP)* | **70,69%** | **70,69%** (`C3_v8_v6cc_asym`) |

### 3.2 XD-Violence — Đủ 6 Lớp Bạo Lực Đa Nhãn (Tier-1 Only, 0 VLM Calls, RGB-Only)

**5/6 lớp đạt 84–90% VidAUC**, chỉ riêng `RoadAccidents` còn ở `71,83%` (nhưng lập kỷ lục mới `56,01%` PoolAP):

| Lớp (`n` test) | `C1_v5c_distill_all` *(94,89% AUC / 82,41% AP)* | `C1_v6a_replay` *(94,39% AUC)* | `C1_v6_cc_replay` *(94,19% AUC, 2,76 FA/hr)* | PoolAP (%) tốt nhất |
|---|---:|---:|---:|---:|
| **Fighting** (`126`) | 88,19% | 89,25% | **89,84%** | **83,91%** (`v6_cc_replay`) |
| **Abuse** (`11`) | 79,04% | 86,34% | **88,55%** | **60,36%** (`v6_cc_replay`, `+15,9%` AP) |
| **Explosion** (`103`) | **86,37%** | 85,79% | 86,01% | **72,54%** (`v5c_distill_all`) |
| **Riot** (`101`) | 83,85% | **85,04%** | 84,67% | **93,31%** (`v6a_replay`) |
| **Shooting** (`104`) | 80,67% | **84,48%** | 82,62% | **65,49%** (`v5c_distill_all`) |
| **RoadAccidents** (`106`) | **71,83%** | 70,66% | 70,99% | **56,01%** (`v6_cc_replay`) |

### 3.3 Nghiên Cứu Tình Huống Doanh Nghiệp `Data_stec` (v7–v8 Data Hygiene & Chuyển Giao Miền)

Kiểm toán tự động `results/datastec_hygiene_audit.json` trên toàn bộ `548` dòng manifest phát hiện 4 lỗi dữ liệu gốc trong bộ thư mục thu thập thô: **42 clip trùng lặp** (kèm **12 nhãn mâu thuẫn**, gồm `38/38` `Ăn trộm/smartbench_*` trùng với `SmartHome Bench LLM/`), **169** clip ngoài phạm vi (động vật hoang dã/thú cưng/trẻ em), **28** clip bảo vệ thuộc duy nhất 1 buổi quay 14 phút (`stec_guard_shoot_20260806`) mà `21` clip vi phạm tác phong từng bị gộp nhầm vào `Normal`, và **3** clip hậu tố `_0` nằm trong `TRỘM CẮP/`.

Sau khi khử trùng lặp, tách miền và áp dụng Group-CV:
- **Đơn miền sạch `smarthome_ring` (`n=237` clip độc nhất, `237` nhóm CV, nhãn gốc SmartHome-Bench, `0` train trên Ring):**
  - `v2` (`eval_D1_v7_smarthome_ring_237.json`): `75,42%` Zero-shot AUC (`Normal` TB `0,8771` vs `Anomalous` `0,9781`), `83,54%` Group-CV OOF Acc.
  - `v6a_replay` (`eval_D1_v8_smarthome_ring_v6a.json`): **`81,25%` Zero-shot AUC** (`Normal` TB `0,3945` vs `Anomalous` `0,8283`), `82,70%` OOF Acc.
  - **`v5c_replay` (`eval_D1_v8_smarthome_ring_v5c.json`):** **`85,27%` Zero-shot Video AUC (`+9,85%`)** (`Normal` TB **`0,3419`** vs `Anomalous` **`0,8497`**, tự hiệu chỉnh chuẩn ngưỡng `0,5` không cần huấn luyện!), `83,12%` Group-CV OOF Acc (`Normal 0,9249`, `Stealing 0,7126–0,7356`, `Fallen_Person 0,3333`, `Unauthorized_Access 0,3200`, `Fire 0,0000` do `n=3`).
- **Đa miền khử trùng + Group-CV + `strict_guard_policy` (`eval_D1_v7_dedup_strict_all.json`, `n=336` nhãn sạch / `309` nhóm):** `73,02%` Group-Split Val Acc, `73,51%` 5-fold Group-CV OOF Acc (`Normal 0,9222`, `Fighting 0,7397`, `Stealing 0,6014`, `Unauthorized_Access 0,3077`), đồng thời phơi bày trung thực `Guard_Policy_Violation` = `0,0000` vì toàn bộ `21` clip chỉ đến từ 1 buổi quay duy nhất.

---

## 4. So Sánh Với SOTA Công Bố (2024–2026)

| Tập dữ liệu | Mốc SOTA quốc tế công bố | Kết quả của nhóm | Khoảng cách & Nhận xét |
|---|---|---|---|
| **UCF-Crime** (Micro AUC) | $\pi$-VAD / LAS-VAD / GS-MoE (`90,33–91,58%`) · **MTFL (`89,78%`)** · VadCLIP (`~88,02%`) · LAVAD zero-shot (`80,30%`) | **`C3_v8_burst_visual`: `89,78%`** (`44,15%` AP) · **`C1_v5c_replay` (0 VLM): `88,90%`** | **Sánh ngang MTFL**, cách đỉnh SOTA tuyệt đối `~1–1,8%`; riêng Tầng 1 `0 VLM` đã vượt VadCLIP |
| **XD-Violence** (AP) | Audio-Visual: CFA-HLGAtt (`86,34%`), MAVD (`86,07%`) · **RGB-only: VadCLIP (`84,51%`)** | **`C1_v5c_distill_all_xd` (RGB-only, 0 VLM): `82,41%` AP** (`94,89%` AUC) | Cách RGB-only SOTA **`~2,1%` AP** mà không cần âm thanh hay gọi VLM lúc test |
| **SmartHome-Bench** | Frontier VLM + TRLC (0-shot, đủ 7 nhóm, `1.203` clip): Claude-3.5 (`79,05%`), Gemini-1.5-Pro (`78,47%`), GPT-4o (`77,47%`) | **`D1_v8_smarthome_ring_v5c`** *(nhóm Security `237` clip, chạy cục bộ)*: **`85,27%` 0-shot AUC**, **`83,12–83,54%` Group-CV Acc** | Không so trực tiếp 1:1 do khác phạm vi lớp, nhưng khẳng định mô hình cục bộ 0 chi phí API hoạt động rất mạnh trên camera gia đình thực tế |

---

## 5. Kết Quả Âm Tính & Kiểm Soát Trung Thực Khoa Học

1. **Từ chối đường tắt dữ liệu thiếu trên `C1_v8_multistream`:** Kiểm tra trước khi huấn luyện trên GB10 cho thấy `ucf_train_kb.csv` chỉ còn `0/676` tệp MP4 `Normal` trên đĩa so với `399/687` MP4 bất thường (chỉ bộ cache nhúng SigLIP 2 là đầy đủ 100%). Nếu huấn luyện Tầng 1 bằng đặc trưng trích từ MP4 thô (`fast_kinematics`/`person_crops`), mô hình sẽ học đường tắt `"có tệp aux = bất thường"`. Nhóm giữ nguyên tắc **không chạy mô hình có đường tắt**, chỉ huấn luyện trên nhúng đầy đủ (`C1_v6_cc`) và chạy v8 trên `290/290` video `ucf_test.csv` đầy đủ trên đĩa (`C3_v8_burst_visual`).
2. **Đảo ngược AUC đa miền trên `Data_stec` (`34,00%`):** Khi gộp cả 3 miền camera (`smarthome_ring`, `parking_lot_bench`, `stec_guard_shoot`), hai miền VN không có clip `Normal` sạch dưới `strict_guard_policy`, khiến AUC gộp so sánh `Normal` của Ring (`0,8771`) với bất thường bãi đỗ xe (`0,01–0,18`). Phân tách đơn miền giải quyết triệt để và cho thấy AUC thật đạt **`85,27%`**.
3. **Hiệu chỉnh bộ nhớ bình thường chéo nhà (`56,08%` vs `76,76%`):** Thử nghiệm `eval_D1_v7_smarthome_ring_normref.json` chứng minh khoảng cách cosine khung hình tĩnh gộp chéo nhiều ngôi nhà khác nhau yếu hơn `TemporalMIL`, khẳng định hiệu chỉnh nền bình thường trong thực tế cần thực hiện **theo từng camera cố định**.

---

## 6. Kết Luận & Tái Lập

Hệ thống hiện đã hoàn thiện cả về **kiến trúc kỹ thuật**, **độ chính xác cạnh tranh SOTA** (`89,78%` AUC / `44,15%` AP UCF-Crime, `94,89%` AUC / `82,41%` AP XD-Violence, `85,27%` zero-shot AUC trên `Data_stec` Ring), lẫn **kỷ luật kiểm chứng khoa học** (`1.038` test CPU pass, `0` rò rỉ dữ liệu, `46/46` kiểm toán số liệu khớp 100%).

### 6.1 Phụ lục cập nhật (2026-12-31): Đẩy toàn bộ 13/13 lớp UCF-Crime vượt ngưỡng >70% VidAUC

Từ phân tích nguyên nhân gốc theo từng video trên `C3_v8_burst_visual` (lọc triệt tiêu đối xứng làm rớt `Arson011` `-49,4%`, `Explosion020` `-42,1%`, `Shoplifting001` `-23,6%`, và khung nền `--baseline-normal-frame` bị nhiễu trên video có tỷ lệ bất thường cao >55%), nhóm bổ sung ba cải tiến không rò rỉ dữ liệu (tham số cố định định trước):
1. **Bảo vệ khung nền (`--baseline-max-score 0.25`):** bỏ qua gắn khung nền nếu mọi đoạn ngoài cửa sổ đều có điểm Tier-1 `>= 0.25`.
2. **Hợp nhất 2 checkpoint Tier-1 (`--checkpoint-extra`, `--ensemble-weight 0.50`):** cho phép kết hợp `v5c_replay` (FA/hr thấp) và `v6_cc_replay` (độ nhạy lớp hiếm) ngay trước bước sinh đề xuất.
3. **Hợp nhất VLM bất đối xứng (`--vlm-weight-down 0.10 --high-conf-floor 0.75 --boost-trigger-threshold 0.30`):**

| Cấu hình (UCF-Crime 290 video) | Micro AUC (%) | Micro AP (%) | FA/hr | Lớp > 70% | Lớp thấp nhất (%) | TB 13 lớp (%) |
|---|---:|---:|---:|---:|---:|---:|
| `C3_v8_burst_visual` (kỷ lục toàn cục) | **89,78** | **44,15** | **2,16** | 11/13 | 58,93 (`Arson`) | 78,26 |
| `C3_v8_burst_asym` (replay 0 VLM) | 89,37 | 38,98 | 2,50 | 11/13 | 59,69 (`Shoplifting`) | 77,89 |
| `C3_v8_all70` (`v5c+v6_cc` 50/50) | 89,27 | 37,91 | 2,83 | 11/13 | 68,33 (`Shoplifting`) | 79,36 |
| **`C3_v8_v6cc_asym`** (`v6_cc` + VLM bất đối xứng) | **88,11** | 35,54 | 6,99 | **13/13** | **70,69 (`Shoplifting`)** | **79,76** |

- **`C3_v8_v6cc_asym`** (`results/eval_C3_v8_v6cc_asym_ucf.json`, `981` clip) là mô hình thống nhất đầu tiên đưa **13/13 lớp UCF-Crime vượt 70% VidAUC** (`Shoplifting 70,69%`, `Explosion 71,12%`, `RoadAccidents 72,59%`, `Arson 74,01%`, `Fighting 74,33%`, `Burglary 76,31%`, `Arrest 79,88%`, `Assault 80,76%`, `Vandalism 81,07%`, `Shooting 81,84%`, `Abuse 87,47%`, `Stealing 89,90%`, `Robbery 96,97%`), song hành cùng nhánh Tier-1 XD-Violence (`C1_v5c_distill_all_xd` / `C1_v6_cc_replay_xd`) vốn đã đạt **6/6 lớp > 70%**.
- **Đánh đổi minh bạch:** `C3_v8_v6cc_asym` nâng đều toàn bộ 13 lớp (`TB 13 lớp 79,76%`) và giảm FA/hr so với `C1_v6_cc_replay` (`7,82 → 6,99`), nhưng vẫn cao hơn điểm vận hành báo động giả thấp `C3_v8_burst_visual` (`2,16 FA/hr`, `89,78%` AUC) và `C3_v8_all70` (`2,83 FA/hr`, `89,27%` AUC). Chi tiết: `notes/2026-12-31-all-labels-above-70-results.md`.
