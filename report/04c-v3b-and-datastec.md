# Chương 4c: Mở rộng Weakly-Supervised MIL v3b, Huấn luyện Liên miền XD-Violence và Chuyển giao `Data_stec`

Chương này ghi nhận các kết quả nâng cấp sau mốc baseline zero-shot (`A4c` / `A6` ở Chương 4) và thử nghiệm RAFT (`04b-trained.md`), bao gồm: (1) kiến trúc `TemporalMILModel` v3b kết hợp đặc trưng chuyển động bậc nhất (`motion-delta`), điều chế `domain-FiLM`, đa thang `top-k` bắt sự kiện ngắn và lấy mẫu cân bằng theo lớp giữ nguyên tỷ lệ `50%` video bình thường; (2) hợp nhất mềm tầng 2 với `Qwen3SoftVerifier` (`C3`); (3) đánh giá đa nhãn trên XD-Violence (799 video); và (4) chuyển giao miền an ninh thương mại `Data_stec` (`D1`) kèm phân loại đa lớp và kiểm chứng chéo 5-fold OOF.

Mọi con số dưới đây được trích trực tiếp từ các tệp JSON đã khóa trong `results/`, với khoảng tin cậy 95% (95% CI) tái lấy mẫu theo **video** (`n_bootstraps=1000`, `seed=42`) và kiểm tra rò rỉ dữ liệu bằng `python scripts/check_leakage.py --check-all` (`0 leakage`).

---

## 4c.1. Tiến trình hiệu năng trên UCF-Crime (290 video)

| Cấu hình | Mô tả ngắn | Micro AUC (%) `[95% CI]` | Micro AP (%) | Macro VidAUC (%) | FA/hour | Incident Recall (%) | Window Precision (%) | Nguồn |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `A4c` | Zero-shot Tier-1 (SigLIP 2 + memory) | 73.00 `[64.45, 81.15]` | — | 63.35 | 20.64 | 51.90 | 28.00 | `results/ablation_A4c.json` |
| `A6` | Zero-shot Tier-2 (Qwen2.5-VL-3B lọc cứng) | 67.90 `[58.39, 77.49]` | — | — | **0.17** | 39.70 | 49.60 | `results/ablation_A6.json` |
| `C1_joint_replay` | Temporal MIL liên miền (trước v3b) | 85.68 `[80.91, 89.96]` | 26.53 | 68.81 | 7.32 | 91.67 | 65.99 | `results/eval_C1_joint_replay_ucf.json` |
| `C1_v3b_replay` | Temporal MIL v3b (`motion-delta` + `FiLM` + 80/20 replay) | 87.34 `[81.98, 91.37]` | 31.27 | 68.76 | 7.49 | **93.59** | **68.21** | `results/eval_C1_v3b_replay_ucf.json` |
| `C3_v3b_replay` | MIL v3b + `Qwen3SoftVerifier` hợp nhất mềm (`cctv`) | 89.19 `[84.93, 92.52]` | 39.45 | 73.60 | 7.49 | **93.59** | 67.86 | `results/eval_C3_v3b_replay_ucf.json` |
| **`C3_v3b_subtle`** | **MIL v3b + `Qwen3SoftVerifier` (`cctv_subtle`, 1.953 clip)** | **89.60** `[84.92, 93.01]` | **42.08** | **75.09** (76.77 lớp) | 7.49 | **93.59** | 67.86 | `results/eval_C3_v3b_subtle_ucf.json` |

![Tiến trình AUC micro trên UCF-Crime từ Zero-Shot đến MIL v3b + Qwen3-VL](../results/figures/06_headline_progression.png){width=95%}

So với mốc zero-shot `A4c` (73.00%), `C3_v3b_replay` nâng frame-level micro AUC lên **89.19%** (`+16.19` điểm phần trăm), vượt xa tham chiếu zero-shot LAVAD (80.3%) và tăng incident recall từ 51.9% lên **93.59%** với `7.49` FA/hour.

---

## 4c.2. Phân tích theo từng lớp sự cố (Per-Label Diagnostics)

### UCF-Crime (`C1_v3b_replay` → `C3_v3b_replay`, 290 video)

Hợp nhất mềm bằng `Qwen3SoftVerifier` cải thiện mạnh các lớp có tín hiệu thị giác rõ (`Fighting +28.11%`, `Explosion +16.31%`, `Stealing +13.60%`, `RoadAccidents +10.66%`), nhưng vẫn gây suy giảm cục bộ trên các lớp hành vi kín đáo hoặc ban đêm như `Burglary` (`-16.60%`), `Robbery` (`-15.01%`) và `Abuse` (`-7.32%`), trong khi `Shoplifting` còn thấp (`61.73%` VidAUC, `5.98%` PoolAP).

![So sánh Video AUC theo lớp trên UCF-Crime giữa C1_v3b_replay và C3_v3b_replay](../results/figures/07_ucf_per_class_c1_vs_c3.png){width=95%}

### XD-Violence (`C1_v3b_joint` → `C3_v3b_joint`, 799 video)

Trên tập kiểm thử XD-Violence (799 video đa nhãn), `C1_v3b_joint` đạt **93.62%** micro AUC (`[92.48, 94.65]`), **75.68%** micro AP và **80.24%** macro VidAUC (`99.68%` incident recall). Tầng 2 `C3_v3b_joint` tăng mạnh Pooled AP cho `Abuse` (`+19.83%` → `67.10%`), `Explosion` (`+16.51%` → `66.94%`), `Riot` (`+4.87%` → `93.72%`), trong khi `RoadAccidents` là lớp yếu nhất (`65.78%` VidAUC, `47.25%` PoolAP).

![So sánh Pooled AP theo lớp trên XD-Violence giữa C1_v3b_joint và C3_v3b_joint](../results/figures/08_xd_per_class_c1_vs_c3.png){width=95%}

---

## 4c.3. Chuyển giao miền thương mại `Data_stec` (`D1`) và Đánh giá 5-Fold OOF

Kiểm toán `manifests/datastec_videos.csv` (548 video, 547 có embedding hợp lệ, 1 tệp lỗi `smartbench_0136`) cho thấy toàn bộ `406` video rơi vào nhãn `"Unknown"` trước đây đều nằm trong thư mục `SmartHome Bench LLM` không có tệp nhãn chuẩn trên đĩa (`unknown_folder_breakdown: {"SmartHome Bench LLM": 406}`). Vì `38/58` video lớp `Stealing` (`Ăn trộm/`) cũng là các đoạn `smartbench_*.mp4`, việc đưa `406` video chưa gán nhãn vào làm một lớp `"Unknown"` gây nhiễu nhãn trực tiếp lên `Stealing`.

Sau khi nâng cấp `scripts/eval_datastec.py` với: (1) chuẩn hóa tên thư mục tiếng Việt/tiếng Anh (NFC/NFD, `đ`/`Đ`, phân cách hỗn hợp); (2) MIL-attention pooling (`3*D`) kết hợp đặc trưng cosine với prototype văn bản SigLIP 2 cho 9 lớp S-TEC (`2*C`); (3) kiểm chứng chéo phân tầng 5-fold OOF (`--cv-folds 5`); và (4) tùy chọn `--exclude-unknown` để huấn luyện/đánh giá bộ phân loại trên đúng `141` video có nhãn S-TEC chuẩn:

| Lớp S-TEC (`Data_stec`) | Support | Baseline Val F1 | Overhaul + `Unknown` OOF F1 | Overhaul `--exclude-unknown` OOF Precision | Overhaul `--exclude-unknown` OOF Recall | Overhaul `--exclude-unknown` OOF F1 |
|---|---:|---:|---:|---:|---:|---:|
| `Normal` | 21 | 0.8889 | 0.9524 | 0.9545 | 1.0000 | **0.9767** |
| `Stealing` | 58 | 0.3158 | 0.3621 | 0.9167 | 0.7586 | **0.8302** |
| `Fighting` | 33 | 0.7059 | 0.6479 | 0.6757 | 0.7576 | **0.7143** |
| `Sleeping_On_Duty` | 10 | 0.5000 | 0.5714 | 0.7500 | 0.6000 | **0.6667** |
| `Fallen_Person` | 16 | 0.8571 | 0.6154 | 0.5500 | 0.6875 | **0.6111** |
| `Unauthorized_Access` | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **Tổng hợp** | **141** | 0.6026 | 0.5830 | — | 0.7589 acc | **0.6332** (5 lớp `n>=10`: **0.7598**) |

F1 5-fold OOF của `Stealing` tăng từ **31.58%** lên **83.02%** (`+51.44%`). *(Đính chính kiểm toán 2026-12-28: mốc zero-shot video AUC `92.95%` báo cáo ở vòng đầu bị phồng do cờ `--exclude-unknown` khi đó chỉ lọc cho đầu phân loại đa lớp mà vẫn tính cả `406` clip `Unknown` là bất thường trong phép tính AUC nhị phân; sau khi vá `scripts/eval_datastec.py`, zero-shot video AUC sạch trên đúng 141 video có nhãn là **72.26%** — xem `results/eval_D1_v6_clean141_datastec.json`.)* Lớp `Unauthorized_Access` ban đầu chỉ có `n = 3` video nên chưa đủ mẫu cho đầu phân loại có giám sát.

![So sánh F1 theo lớp trên Data_stec D1 trước và sau khi nâng cấp](../results/figures/09_datastec_d1_overhaul.png){width=95%}

---

## 4c.4. Phân tích Hợp nhất VLM Bất đối xứng và Co cụm Prototype cho Lớp ít mẫu

Để xử lý trực tiếp các lớp yếu còn lại mà không vi phạm quy tắc không tinh chỉnh siêu tham số trên tập kiểm thử (zero test-set tuning), chúng tôi bổ sung hai cơ chế: (1) hợp nhất phần dư VLM bất đối xứng có ngưỡng bảo vệ độ tin cậy cao (`vlm_weight_down`, `high_conf_floor` trong `vad/verify/qwen3_soft.py`) và (2) co cụm xác suất về prototype văn bản SigLIP 2 cho các lớp có số mẫu huấn luyện `< 5` trong từng fold (`--low-shot-proto-alpha` trong `scripts/eval_datastec.py`).

| Tập dữ liệu & Cấu hình | Micro AUC (%) `[95% CI]` | Micro AP (%) | Mean Class VidAUC (%) | Lớp mục tiêu (so với C1 / Sym C3) | Nguồn |
|---|---|---:|---:|---|---|
| **UCF-Crime `C3_v3b_subtle` (`cctv_subtle`, GPU)** | **89.60** `[84.92, 93.01]` | **42.08** | **76.77** | `Abuse`: `62.00%` → **88.66%**; `Robbery`: `75.45%` → **86.34%**; `RoadAccidents`: `72.63%` → **79.03%**; `Burglary`: `62.71%` → **67.67%**; `Shoplifting`: `61.73%` → **65.54%** | `results/eval_C3_v3b_subtle_ucf.json` |
| **XD-Violence `C3_v3b_asym` (`w_down=0.0`, boost-only)** | **93.62** `[92.49, 94.65]` | **75.68** | **81.44** | `RoadAccidents`: `65.78%` → **71.58%** (`0.00%` vs C1; PoolAP `47.25%` → **51.69%**) | `results/eval_C3_v3b_asym_xd.json` |
| UCF-Crime `C3_v3b_floor75` (`w_down=0.15, floor=0.75`) | 87.87 `[82.66, 91.84]` | 33.80 | 72.15 | `Burglary`: `62.71%` → **78.31%** (`-1.00%` vs C1); `Robbery`: `75.45%` → **88.05%**; `Abuse`: `62.00%` → **68.84%** | `results/eval_C3_v3b_floor75_ucf.json` |
| UCF-Crime `C3_v3b_asym` (`w_down=0.0`, boost-only) | 87.37 `[82.04, 91.38]` | 31.28 | 70.35 | Xác nhận đóng góp chính của VLM trên UCF đến từ việc triệt giảm báo động giả (`p_cal < s_base`) | `results/eval_C3_v3b_asym_ucf.json` |
| `Data_stec` `D1_v2_lowshot` (`alpha=0.7, T=0.07`) | 72.26 sạch / 92.95 gồm `Unknown` | — | 63.20 (6-cl OOF F1) | `Stealing` OOF F1: `0.8302` → **0.8333**; `Unauthorized_Access` (`n=3`) giữ `0.00` do độ phân tán cosine SigLIP 2 hẹp ở `T=0.07` | `results/eval_D1_v2_lowshot_datastec.json` |

Kết quả chỉ ra hai phát hiện thực nghiệm quan trọng:
1. **Trên XD-Violence**, hợp nhất bất đối xứng chỉ tăng cường (`w_down=0.0`) vượt trội toàn diện cấu hình đối xứng (`93.62%` vs `92.97%` micro AUC, `75.68%` vs `75.12%` micro AP, `81.44%` vs `79.50%` mean class VidAUC) và loại bỏ hoàn toàn suy giảm trên `RoadAccidents`, `Fighting` (`87.51%`) và `Shooting` (`80.12%`).
2. **Trên UCF-Crime**, nâng cấp prompt tầng 2 sang `--prompt-domain cctv_subtle` lập kỷ lục mới trên cả ba chỉ số chính: **89.60%** micro AUC (`+0.41%`), **42.08%** micro AP (`+2.63%`) và **76.77%** mean-class VidAUC (`75.09%` per-video), đồng thời cải thiện mạnh tất cả các lớp kín đáo/ban đêm mục tiêu (`Abuse +26.66%`, `Robbery +10.89%`, `RoadAccidents +6.40%`, `Burglary +4.96%`, `Shoplifting +3.81%`). Ngược lại, cắt giảm hậu kỳ bằng ngưỡng `high_conf_floor=0.75` khôi phục `Burglary`/`Robbery` sát `C1` nhưng kéo giảm AUC tổng (`87.87%`) do đồng thời bảo vệ báo động giả Tier-1 có điểm cao.

---

## 4c.5. Mở rộng v4: Nhánh Lệch nền (`bg_delta`), Biên Pareto Vận hành và Chẩn đoán `Data_stec`

Từ các lớp yếu còn lại sau `v3b` (`Arson`, `Shoplifting`, `Burglary`, `RoadAccidents` và `Data_stec` `Unauthorized_Access`), chúng tôi triển khai vòng cải tiến `v4` gồm: (1) tổ hợp phán quyết đa-prompt `max` không cần suy luận lại (`cctv` + `cctv_subtle`, và bản mở rộng 3-prompt bổ sung `cctv_subtle_v2` có tín hiệu lửa/khói/đột nhập ban đêm cùng phóng đại cửa sổ ngắn `--adaptive-clip-zoom`); (2) nhánh lệch nền có che mặt nạ `--use-bg-delta` (`e_t - mean(e)` chỉ tính trên các vị trí hợp lệ) kết hợp thang đột biến ngắn `top_k=0.01` trong `TemporalMILModel`; và (3) 6 đặc trưng vận tốc/tĩnh lặng chuẩn hóa theo từng fold (`--use-motion-features`) cùng kiểm chứng Qwen3-VL-8B trên toàn bộ 141 video có nhãn của `Data_stec` (`scripts/classify_datastec_vlm.py`).

| Cấu hình & Vai trò | Tập dữ liệu | Micro AUC (%) `[95% CI]` | Micro AP (%) | Mean Class VidAUC (%) | FA/hr | Win. Prec. (%) | Nguồn |
|---|---|---:|---:|---:|---:|---:|---|
| **`C3_v3b_ens_max` (Max-AUC UCF)** | **UCF (290)** | **89.72** `[85.14, 93.07]` | **41.97** | **77.59** | 7.49 | 67.86 | `results/eval_C3_v3b_ens_max_ucf.json` |
| `C3_v3b_ens3_max` (3-prompt `max`) | UCF (290) | 89.55 `[85.02, 92.91]` | 41.41 | 76.64 | 7.49 | 67.86 | `results/eval_C3_v3b_ens3_max_ucf.json` |
| **`C1_v4_joint` (Kỷ lục Tier-1 UCF)** | **UCF (290)** | **87.62** `[82.20, 91.59]` | 29.78 | **71.32** | **3.50** | **81.10** | `results/eval_C1_v4_joint_ucf.json` |
| **`C3_v4_ens3_max` (Low-FA / High-Prec UCF)** | **UCF (290)** | **89.00** `[84.56, 92.55]` | 40.09 | 74.72 | **3.50** | **80.61** | `results/eval_C3_v4_ens3_max_ucf.json` |
| **`C3_v3b_asym` (Max-AUC XD)** | **XD (799)** | **93.62** `[92.49, 94.65]` | **75.68** | **81.44** | 6.22 | 78.63 | `results/eval_C3_v3b_asym_xd.json` |
| **`C1_v4_joint` (Low-FA / High-Prec XD)** | **XD (799)** | 92.40 `[90.90, 93.78]` | 74.61 | 79.32 | **2.76** | **92.58** | `results/eval_C1_v4_joint_xd.json` |

Các kết luận thực nghiệm rút ra từ vòng `v4`:
1. **Biên Pareto hai điểm vận hành rõ ràng:** Tổ hợp 2-prompt `C3_v3b_ens_max` đạt đỉnh AUC tổng trên UCF (**89.72%**, mean-class VidAUC **77.59%**), trong khi `C1_v4_joint` / `C3_v4_ens3_max` (nhờ `--use-bg-delta`) **giảm hơn một nửa báo động giả** trên cả hai tập dữ liệu (`7.49 → 3.50 FA/hr`, `-53%` trên UCF; `6.22 → 2.76 FA/hr`, `-56%` trên XD) và tăng độ chính xác cửa sổ thêm `+12.8%` đến `+14.1%` (`80.61%–81.10%` trên UCF, `92.58%` trên XD), đồng thời lập kỷ lục Tier-1 mới trên UCF (`87.62%` AUC; `Burglary 81.38%`, `Stealing 85.15%`, `Arrest 80.59%`, `Arson` PoolAP `29.09%`, `Explosion` PoolAP `22.71%`).
2. **Tổ hợp 3-prompt (`C3_v3b_ens3_max`) và giới hạn của hậu xử lý:** Bổ sung `cctv_subtle_v2` cải thiện `7/13` lớp mục tiêu gồm `Arson` (`63.86% → 65.18%`), `Shoplifting` (`65.34% → 66.63%`, PoolAP `6.00% → 6.42%`), `Shooting` (`81.18%`) và `Robbery` (`87.70%`). Ngược lại, cả cổng tương phản nội video (`--contrast-gate-margin 0.25`: `88.01%` AUC, `29.90%` AP) lẫn tổ hợp 50/50 `v3b + v4` (`89.61%` AUC) đều không vượt `89.72%`, cho thấy khai thác trên đặc trưng SigLIP 2 đông cứng + VLM zero-shot đã tiệm cận bão hòa.
3. **Chẩn đoán dứt điểm `Data_stec` (`D1_v3_motion` & `D1_v3_vlm`):** Thêm 6 đặc trưng chuyển động chuẩn hóa theo fold (`results/eval_D1_v3_motion_datastec.json`) nâng `Fighting` OOF F1 từ `0.7042 →` **0.7353** (`+0.0311`, độ chính xác tập val `68.97% → 75.86%`) trong khi giữ `Normal 0.9767` và `Stealing 0.8257`. Khi chạy Qwen3-VL-8B kiểm chứng toàn bộ 141 video có nhãn (`results/datastec_vlm_preds_labelled.jsonl`, sau khi chuẩn hóa khung hình `max_side=640` để tránh tràn bộ nhớ với video 4K `3840×2160`), mô hình gán nhãn **`Normal`** với độ tin cậy `0.97–0.98` cho cả `3/3` video `Unauthorized_Access` (`NHẢY`, mô tả người đi bộ bình thường trong bãi đỗ xe). Kết quả này khẳng định đồng thuận trên cả SigLIP 2 lẫn Qwen3-VL-8B rằng `Unauthorized_Access` (`n=3`) bị giới hạn bởi chất lượng nhãn/số mẫu chứ không phải lỗi kiến trúc, và cần bổ sung dữ liệu có nhãn sạch qua `--external-labels` (ví dụ từ 406 video `SmartHome Bench LLM`).

## 4c.6 Nâng cấp nghiên cứu v5: MoE + SOP A-Branch, Chưng cất nhãn giả VLM khép kín & VERA GraphRAG

Để vượt qua giới hạn của nhánh MIL đơn đầu và câu hỏi đơn khối trên các lớp yếu (`Arson`, `Shoplifting`, `Burglary`, `RoadAccidents`), phiên bản **v5** (`notes/2026-12-22-v5-research-results.md`, 0 rò rỉ dữ liệu kiểm chứng bởi `scripts/check_leakage.py --check-all`) bổ sung 4 trụ cột kiến trúc hoàn toàn nằm trong đường ống lõi SigLIP 2 → Temporal MIL → 2-Hop GraphRAG → Qwen3-VL-8B:

1. **Pillar 1 — Đầu phân loại 4-Expert MoE + Nhánh căn chỉnh văn bản SOP (`C1_v5_moe_joint`):** Thay `c_head` đơn bằng Mixture-of-Experts 4 chuyên gia kèm hàm mất mát cân bằng tải Switch (`--moe-balance-weight 0.05`) và bật nhánh A-Branch (`--text-align-weight 0.2`) neo vào mô tả hành vi thị giác từ `configs/graphrag_sop.yaml` (chỉ trong lúc huấn luyện trên `train_kb`). Trên UCF-Crime Tầng 1 (`results/eval_C1_v5_moe_joint_ucf.json`), `MeanCls VidAUC` tăng từ `71.32% →` **73.98%** (`+2.66%`), trong đó **`Arson` tăng `+15.92%` (`53.42% → 69.34%`, PoolAP `33.33%`)** và **`Shoplifting` tăng `+7.89%` (`56.51% → 64.40%`, PoolAP `10.51%`)**.
2. **Pillar 2 — Chưng cất nhãn giả thời gian khép kín từ VLM sang MIL (`C1_v5b_distill`, đột phá lớn nhất):** Qwen3-VL-8B chấm điểm 3.242 đoạn trượt trên đúng 241 video thuộc 4 lớp yếu của tập huấn luyện `ucf_train_kb.csv` (có chốt cứng chặn rò rỉ `ucf_test.csv` và `xd_test.csv`), tạo nhãn giả mức đoạn `cache/pseudo_labels/<video_id>.npy` để giám sát `TemporalMILModel` bằng hàm mất mát `pseudo_label_distill_loss` có mặt nạ độ tin cậy (`|y - 0.5| >= 0.2`).
   - **Đột phá kỷ lục trên XD-Violence chỉ bằng Tầng 1 (0 lần gọi VLM khi suy luận):** `results/eval_C1_v5b_distill_xd.json` đạt **94.13% Micro AUC** `[93.15, 95.05]`, **77.54% Micro AP**, `82.70%` MeanCls VidAUC và **`2.00 FA/hr`** — **vượt cả cấu hình Tầng 2 VLM tốt nhất trước đó (`C3_v3b_asym`: `93.62%` AUC / `75.68%` AP)** mà không tốn độ trễ VLM lúc vận hành.
   - **Bước nhảy trên UCF-Crime Tầng 1:** `results/eval_C1_v5b_distill_ucf.json` nâng Tầng 1 Micro AP lên **34.56%** (`+4.78%` so với `C1_v4_joint`), `MeanCls VidAUC` lên **75.93%** (`+4.61%`), giảm báo động giả xuống mức thấp kỷ lục **2.16 FA/hr**, đồng thời đẩy **`Shoplifting` lên `68.20%`** (`+11.69%`, vượt cả Tầng 2 `C3_v3b_ens_max` `65.34%`), `Arson 65.09%`, `RoadAccidents 68.12%` (`+5.61%`), và giữ `Burglary 79.80%`.
3. **Pillar 3 — Câu hỏi dẫn hướng phân rã kiểu VERA điều kiện hóa theo 2-Hop GraphRAG (`C3_v5_vera` & `C3_v5_ens_vera`):** Khi tổ hợp `max` giữa `vera_decomposed` với `cctv` + `cctv_subtle` (`results/eval_C3_v5_ens_vera_ucf.json`), hệ thống đạt **89.34% Micro AUC** (`7.32 FA/hr`, `68.91%` prec) và nâng **`Arson` từ `63.86% → 68.02%` (`+4.16%`, PoolAP `31.43%`)**. Tuy nhiên, báo cáo trung thực rằng chạy đơn lẻ `C3_v5_vera` (`88.00%` AUC) làm tăng xác suất `Yes` trên nền tối của `Burglary` (`58.21%`) do phép lấy `max` trên 3 câu hỏi hẹp; vì vậy `C3_v3b_ens_max` (`89.72%` AUC / `41.97%` AP) vẫn giữ đỉnh Micro AUC trên UCF-Crime.
4. **Pillar 4 — `Data_stec` khử nền video & thu phóng đỉnh chuyển động 8 giây:** Thu phóng 8 giây quanh đỉnh chuyển động (`--peak-zoom`) giúp Qwen3-VL-8B zero-shot tăng độ chính xác lớp **`Fallen_Person` từ `43.8%` (7/16) lên `62.5%` (10/16, `+18.7%`)**, nhưng vận tốc embedding không giám sát dễ bắt nhầm rung lắc/đèn pha ở `Stealing` (`10.3%`) và vẫn giữ `Unauthorized_Access` `0/3` (`D1_v5_peakzoom_vlm`: `0.6138` Macro F1). Trong khi đó, trừ nền video (`--debias-video-bg-beta 0.7`) là kết quả âm tính có giá trị chẩn đoán (`0.5952` trên 141 video, `0.5237` trên 167 video) do xóa mất tín hiệu tư thế tĩnh của `Sleeping_On_Duty`; tùy chọn này được giữ mặc định tắt.
5. **Mở rộng chưng cất toàn tập UCF `train_kb` (`v5c`, toàn bộ 687 video bất thường / 9.392 đoạn, 0 rò rỉ):** Khi mở rộng nhãn giả VLM từ 4 lớp sang toàn bộ 13 lớp bất thường của `ucf_train_kb.csv`:
   - **Kỷ lục mới trên XD-Violence chỉ bằng Tầng 1 (`C1_v5c_distill_all_xd`, `results/eval_C1_v5c_distill_all_xd.json`, 0 lần gọi VLM):** **94.89% Micro AUC** `[93.92, 95.71]`, **82.41% Micro AP** (`+6.73%` AP so với đỉnh Tầng 2 VLM cũ `75.68%`), **`2.49 FA/hr`**.
   - **Kỷ lục mới trên UCF-Crime Tầng 1 (`C1_v5c_replay`, `results/eval_C1_v5c_replay_ucf.json`):** **88.90% Micro AUC** `[84.33, 92.41]`, **37.85% Micro AP** (`+8.07%` AP so với `C1_v4_joint`), **`2.50 FA/hr`** (`C1_v5c_distill_all` đạt `88.67%` tại **`2.00 FA/hr`** với `Arson 70.41%`, `Burglary 80.90%`).
   - **Tầng 2 C3 trên nền `v5c_replay` (`C3_v5c_replay_sym`, `results/eval_C3_v5c_replay_sym_ucf.json`):** Đạt **89.20% Micro AUC**, **41.49% Micro AP**, kỷ lục **78.31% MeanCls VidAUC**, giảm báo động giả **3.2×** xuống **`2.33 FA/hr`** và giảm một nửa số đoạn gọi VLM (`962` so với `1.953`), đồng thời phá vỡ giới hạn của **`Burglary` (`77.46%` VidAUC / `52.53%` PoolAP, thu hẹp độ tụt VLM từ `-11.5%` xuống `-2.21%`)**, **`RoadAccidents` (`78.15%` VidAUC / `20.16%` PoolAP ở bản `asym`)**, và **`Arson` (`37.62%` PoolAP)**.

---

## 4c.7 Nâng cấp v6 (Pha 0 CPU): Khai thác Vision-RAG định hướng nhãn giả & Vật lý tư thế + Cầu RAG trên `Data_stec`

Trong vòng cải tiến **v6** (`notes/2026-12-25-v6-per-label-results.md`, 0 rò rỉ dữ liệu kiểm chứng bởi `scripts/check_leakage.py --check-all`), toàn bộ 8 nhóm nâng cấp kiến trúc (UR-DMU bộ nhớ bình thường `--num-normal-memory`, gia tốc bậc hai `--use-accel-delta`, định tuyến MoE 4 miền ngữ nghĩa, trích xuất KB định hướng nhãn giả VLM, nhắc thị giác Motion-ROI 2× + CLAHE + khung hình nền, chuẩn hóa tiên nghiệm VERA trên `val_tune`, đặc trưng vật lý hình bóng 6 chiều, và phân giải cặp GraphRAG cho `Data_stec`) đã được triển khai và khóa bằng **981 bài kiểm thử CPU**. Do GPU trên GB10 bị chiếm dụng/ngắt kết nối trong ngày 25/12 (`notes/gb10-gate.md`), các đánh giá Pha 0 thuần CPU đã hoàn tất và lập các kỷ lục mới trên cả **Vision-RAG (`C2`)** lẫn **`Data_stec` (`D1`)**:

1. **Khai thác kho tri thức Vision-RAG định hướng nhãn giả VLM (`C2_v5c_pseudo`, 0 lần gọi VLM lúc suy luận):** Dùng `scripts/mine_rag_kb.py --pseudo-label-dir` lọc `6.421` đoạn khóa bất thường sạch + `10.192` prototype bình thường thuần túy từ `train_kb`:
   - **UCF-Crime (`results/eval_C2_v5c_pseudo_ucf.json`):** Đạt **88.72% Micro AUC** `[84.13, 92.36]`, **37.95% Micro AP**, **`2.50 FA/hr`** (`+3.04%` AUC, `+11.42%` AP, giảm `65.9%` báo động giả so với `C2_joint_ucf` `85.68%` / `26.53%` / `7.32`), đồng thời phá vỡ tình trạng suy biến trọng số `w2_rag = 0` trên `val_tune` (`val_tune` AUC `0.9844 → 0.9904`, chọn `w2 = 0.1, α = 1.25`).
   - **XD-Violence (`results/eval_C2_v5c_pseudo_xd.json`):** Đạt **94.21% Micro AUC** `[93.17, 95.13]`, **75.55% Micro AP**, **`2.90 FA/hr`** (`+2.94%` AUC / `+13.43%` AP so với `C2_joint_xd` `91.27%` / `62.12%`), vượt `C1_v5c_replay_xd` (`94.15%` AUC, `3.80 FA/hr`) và cắt `23.6%` báo động giả (`val_tune` chọn `w2 = 0.3, α = 0.75`).
2. **Kỷ lục mới trên `Data_stec` (`D1_v6`) nhờ đặc trưng vật lý hình bóng 6 chiều (OpenCV thuần CPU trên 547/547 video) + cầu tương đồng Vision-RAG 4 chiều (`--rag-bridge-dir`):**
   - **Tập 141 video có nhãn chuẩn (`results/eval_D1_v6_phys_ragjoint_141_datastec.json`):** Độ chính xác 5-fold OOF tăng từ `0.7589 →` **0.7872** (`+2.83%`), Macro F1 6 lớp tăng `0.6293 →` **0.6531** (`+2.38%`), Macro F1 5 lớp (`n ≥ 10`) tăng `0.7552 →` **0.7837** (`+2.85%`), trong đó **`Fallen_Person` `0.5714 → 0.6452` (`+7.38%`)**, **`Fighting` `0.7353 → 0.7826` (`+4.73%`)**, **`Sleeping_On_Duty` `0.6667 → 0.7000`** (**`0.7368`** với kho `rag_v5c_pseudo`), `Stealing` `0.8142` (`0.8333` ở `ragbridge_141`), và giữ vững `Normal` **0.9767**.
   - **Tập 167 video tinh chọn (`+26` `Unauthorized_Access`):** `eval_D1_v6_ragbridge_167_datastec.json` lập kỷ lục Macro F1 **0.5947** (`Unauthorized_Access 0.1875`, `Fallen_Person 0.6250`, `Normal 0.9302`); `eval_D1_v6_phys_ragjoint_167_datastec.json` lập kỷ lục độ chính xác OOF **0.6407** (`Stealing 0.6885`).
   - **Phát hiện âm tính trung thực:** Ghép đặc trưng hai luồng 9.216 chiều (`eval_D1_v6_dual_141/167`) bị quá khớp trên `112` mẫu huấn luyện (`Sleeping_On_Duty` giảm còn `0.3077`/`0.0000`), và nạp thêm `53` nhãn giả VLM chưa kiểm duyệt từ `SmartHome Bench LLM` (`eval_D1_v6_phys_ragjoint_194`, `acc 0.5567`) làm nhiễu `Normal`/`Stealing`, khẳng định biểu diễn gọn (nhúng gốc + chuyển động + 6-D vật lý + 4-D cầu RAG) cùng nhãn gốc chuẩn là thiết kế tối ưu.
   - **Khắc phục triệt để tập `Unknown` & Kiểm toán vệ sinh dữ liệu `Data_stec` v7 (`results/datastec_hygiene_audit.json`, `notes/2026-12-29-datastec-hygiene-results.md`):** Khi định vị `Data_stec` đúng vai trò là **nghiên cứu tình huống chuyển giao miền & vệ sinh dữ liệu thực tế** (trong khi UCF-Crime và XD-Violence là hai tập chuẩn định lượng chính), kiểm toán tự động `scripts/audit_datastec_hygiene.py` trên toàn bộ `548` dòng manifest phát hiện 4 lỗi dữ liệu gốc: (1) **42 clip trùng lặp** giữa các thư mục (`38/38` `Ăn trộm/smartbench_*` trùng với `SmartHome Bench LLM/`, `2` clip `Fallen_person/` trùng `NGÃ/`, `1_090_1` trùng `NGÃ`/`NGỦ`, `2_071_1` trùng `NGÃ`/`TRỘM CẮP`) kèm **12 nhãn mâu thuẫn**; (2) **169** clip ngoài phạm vi (động vật hoang dã/thú cưng/trẻ em) trong `SmartHome Bench LLM`; (3) **28** clip bảo vệ (`clip_20260806_*`) thực chất là một buổi quay 14 phút liên tiếp của cùng 1 camera mà `21` clip vi phạm tác phong (`smoking`/`unprofessional_posture`/`sitting_in_motorbike`) trước đây bị gộp nhầm vào `Normal`; và (4) **3** clip mang hậu tố `_0` trong `TRỘM CẮP/`. Sau khi bổ sung `--deduplicate`, `--strict-guard-policy`, `--group-cv` và `--domain-filter` trong `scripts/eval_datastec.py`:
     - **Đơn miền sạch `smarthome_ring` (`results/eval_D1_v7_smarthome_ring_237.json`, `n=237` clip độc nhất, `237` nhóm CV, nhãn gốc SmartHome-Bench, không trùng lặp, không đường tắt camera):** Zero-shot video AUC đạt **75.42%** (`mean MIL`: `Normal 0.8771` vs `Anomalous 0.9781` — chứng minh xếp hạng bất thường vẫn tốt và điểm tụt `50.45%` / `34.00%` khi gộp đa miền hoàn toàn do lệch thang điểm giữa camera chuông cửa Ring với camera bãi đỗ xe/bảo vệ VN vốn không có clip `Normal` sạch); 5-fold Group-CV đạt **83.54%** OOF Acc (`Val 85.71%`), `Normal` **0.9249** (`n=173`), `Stealing` **0.7356** (`n=43`), `Unauthorized_Access` **0.3200** (`n=13`, tăng từ `0.0000 → 0.2069 → 0.3200`).
     - **Chẩn đoán hiệu chỉnh bộ nhớ bình thường (`results/eval_D1_v7_smarthome_ring_normref.json`):** Tách nghiêm ngặt `25%` (`43` video `Normal`) làm ngân hàng tham chiếu bình thường cho thấy khoảng cách cosine khung hình tĩnh giữa nhiều ngôi nhà khác nhau chỉ đạt `56.08%` AUC so với `76.76%` của `TemporalMIL` trên cùng `194` video kiểm thử, khẳng định hiệu chỉnh cần thực hiện **theo từng camera cố định** thay vì gộp chéo nhiều ngôi nhà.
     - **Đa miền khử trùng + Group-CV + `strict_guard_policy` (`results/eval_D1_v7_dedup_strict_all.json`, `n=336` nhãn sạch / `309` nhóm):** Đạt **73.51%** OOF Acc (`Normal 0.9222`, `Fighting 0.7397`, `Stealing 0.6014`, `Unauthorized_Access 0.3077`), đồng thời phơi bày trung thực `Guard_Policy_Violation` (`0.0000` F1, `single_group_classes`) vì toàn bộ `21` clip đến từ duy nhất 1 buổi quay `stec_guard_shoot_20260806`.

---

## 4c.8 Nâng cấp v8: Chưng cất có điều kiện lớp, Thu phóng mật độ khung hình cao (`Burst Zoom`) & Chuyển giao `v5c_replay` trên `Data_stec`

Trong vòng hoàn thiện **v8** (`notes/2026-12-30-v8-per-class-80-results.md`, `report/v8_research_progress_report.md`, `1.031` test CPU pass, `0` rò rỉ dữ liệu), nhóm triển khai trọn bộ hạ tầng đa luồng chọn lọc (`vad/features/fast_kinematics.py`, `person_crops.py`, `audio_cues.py`, nhánh cổng dư khởi tạo 0 trong `TemporalMILModel`) cùng kỹ thuật lấy mẫu mật độ khung hình cao quanh đỉnh sự cố (`--adaptive-burst-zoom` trong `vad/verify/visual_prompt.py` và `scripts/eval_c3_soft_vlm.py`), và thực thi các lượt chạy GPU không đường tắt trên GB10:

1. **Kỷ lục mới trên UCF-Crime Tầng 2 (`C3_v8_burst_visual`, `results/eval_C3_v8_burst_visual_ucf.json`):** Kết hợp `C1_v5c_replay` với `--adaptive-burst-zoom --motion-roi-zoom --low-light-clahe --baseline-normal-frame` chỉ trên `962` clip ứng viên (giảm một nửa chi phí VLM so với `1.953` clip của `v3b_ens_max`) đạt **89.78% Micro AUC** `[85.02, 93.34]` (sánh ngang MTFL SOTA `89.78%`) và kỷ lục **44.15% Micro AP** (`+2.07%` AP so với mốc cao nhất trước đó), lập kỷ lục lớp ở `Stealing` (**92.36%**), `Fighting` (**88.74%**), `Vandalism` (**86.74%** / `53.50%` AP), `RoadAccidents` (**78.24%** / `21.08%` AP), `Assault` (`79.74%` AP) và `Shoplifting` (`6.87%` AP).
2. **Đột phá lớp yếu bằng chưng cất có điều kiện lớp Tầng 1 (`C1_v6_cc_replay` / `C1_v6_cc_joint`, `0` lượt gọi VLM lúc suy luận):** Hoàn tất `399/399` video nhãn giả có điều kiện lớp (`8.504` clip `train_kb`) giúp đẩy **`Shoplifting` lên `69.12%` VidAUC** (`+11.19%` so với `v5c_replay`, vượt cả Tầng 2 `v3b_ens_max` `65.34%`), **`Arson` lên `70.52%`** (lần đầu vượt 70%), **`Burglary` lên `82.58%`** (`joint`, lần đầu vượt 80%), **`Robbery` `96.65%`**, **`Arrest` `84.12%`**; trên XD-Violence lập kỷ lục **`Fighting 89.84% / 83.91% AP`**, **`Abuse 88.55% / 60.36% AP`** và **`RoadAccidents 56.01% AP`** (`2.76 FA/hr`, `98.38%` recall).
3. **Bước nhảy zero-shot trên `Data_stec` đơn miền sạch (`results/eval_D1_v8_smarthome_ring_v5c.json`, `n=237` clip Ring độc nhất):** Chuyển từ checkpoint `v2` (`75.42%`) sang `v5c_replay` đẩy zero-shot Video AUC lên **85.27%** (`+9.85%`, `Normal` TB `0.3419` vs `Anomalous` `0.8497`, tự hiệu chỉnh chuẩn ngưỡng `0.5` mà không cần huấn luyện trên Ring) và `v6a_replay` đạt **81.25%** (`eval_D1_v8_smarthome_ring_v6a.json`).
4. **Kỷ luật chống đường tắt:** Do `ucf_train_kb.csv` trên máy chủ GB10 chỉ còn `0/676` tệp MP4 `Normal` so với `399/687` MP4 bất thường (chỉ bộ cache nhúng SigLIP 2 đầy đủ 100%), nhóm cố tình không huấn luyện `C1_v8_multistream` với đặc trưng MP4 thô để tuyệt đối tránh đường tắt `"có tệp aux = bất thường"`.
