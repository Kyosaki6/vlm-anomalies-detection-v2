# Tier-1: Segment-then-Score (`temporal_segment_direction`)

**Ngày:** 2026-12-14 · **Nhánh:** `feat/tier1-temporal-segment-direction` · **Base:** `origin/main`
**Nguồn:** `report/slides/temporal_segment_direction.tex`

## Vì sao có note này

Lần đầu tôi hiểu `temporal_segment_direction` thành hướng làm mượt (`causal`/`centered`). Slide định nghĩa
một hướng khác: **Segment-then-Score**. Code đã được sửa lại theo slide; note này ghi đúng những gì được
cài, những gì slide không nói rõ và cách tôi xử lý.

## Luồng mới

```
frame_embs E  ->  1. TAS  ->  {S_k}  ->  2. Score_k  ->  3. Hysteresis  ->  Window
```

`PipelineConfig.tier1_mode`:

| Mode | Dùng cho | Hành vi |
|---|---|---|
| `legacy` | A0..A5c | `robust_normalize -> top-k -> ema/median -> candidate_windows` (giữ nguyên số đã đo) |
| `segment` | S1/S2, config mới | Segment-then-Score theo slide |

`ABLATIONS` giữ A0..A5c ở `legacy`; thêm `S1` (checkerboard) và `S2` (DP). `PipelineConfig()` mặc định
`tier1_mode="segment"` cho code mới.

## Bước 1 — TAS (training-free)

### Khử nền tĩnh

```
e~_t = L2(e_t - median_t(e_t))
```

`median_t` là median theo từng chiều trên toàn video. `S = E~ E~^T` cũng được cài (`similarity_matrix`)
nhưng DP dùng prefix sum thay vì ma trận `T x T`.

### Cách A — Checkerboard Novelty

```
d(t) = 1 - cos(mean(e~[t-L,t)), mean(e~[t,t+L)))
```

Cắt tại đỉnh cục bộ `d(t) >= delta`; biên thiếu một phía thì `d(t)=0`. `L` đổi từ giây sang mẫu bằng
`sample_fps`. Plateau bằng nhau được gộp thành một đỉnh ở giữa; plateau phẳng toàn video không tạo biên.
Có guard `min_segment_s` để gộp đoạn quá ngắn (mặc định 1 s; ở 1 fps = 1 mẫu nên gần như không đổi).

### Cách B — Kernel Temporal Segmentation (DP)

```
min_{M,{b_k}} sum_k sum_{t in S_k} ||e~_t - mean(S_k)||^2 + lambda * M
```

Cài bằng DP với chi phí đoạn O(1) qua prefix sum của `E~` và `||E~||^2`; độ phức tạp `O(T^2 D)`, phù hợp
cache 1–2 fps. `lambda` mặc định 0.5.

`SegmentConfig.tas_method` chọn `"checkerboard"` (mặc định) hoặc `"dp"`.

## Bước 2 — Chấm điểm đoạn

Với mỗi `S_k = [b_{k-1}, b_k)`:

- **(a) Pooling bất đối xứng**
  `P_k = (1/beta) log(mean(exp(beta*s_t)))` hoặc Top-q.
  `pool_method="lse"` mặc định, `beta=10`; `topq=3` nếu chọn `"topq"`.
  Text và memory được pool riêng: `P_k^text`, `P_k^mem`.
- **(b) Tương phản cùng camera**
  `C_k = 1 - max_j cos(mean(S_k), B_local[j])`.
  `B_local` = `normal_bank` từ `calib_normal` (đã chốt). Đây là bank toàn cục, chưa phải bank theo camera;
  ghi rõ để không claim "same-camera" quá mức.
- **(c) Biến thiên nội đoạn**
  `D_k = mean_t (1 - cos(e_t, e_{t+1}))` trên embedding gốc. Đoạn 1 mẫu -> `D_k=0`.
- **Tổng hợp**
  `Score_k = w1*P~^text + w2*P~^mem + w3*C_k + w4*D_k`
  mặc định `w=(1.0, 0.5, 0.5, 0.5)`.

`P~` trong slide không định nghĩa chuẩn hoá. Bản này dùng **raw pooled P** (`P~=P`): z-score theo từng
video sẽ xoá mức bất thường tuyệt đối giữa các video và suy biến khi video chỉ có một segment. Khi có
thống kê `calib_normal` cho segment, có thể thay bằng chuẩn hoá toàn cục mà không đổi công thức.

Nếu `w_memory>0` mà không có memory score, hoặc `w_contrast>0` mà không có `normal_bank`, code **raise**
chứ không lặng lẽ bỏ term.

## Bước 3 — Hysteresis

- Core: `Score_k >= tau_high` (`PipelineConfig.threshold` đóng vai `tau_high`).
- Mở rộng `k±1` khi `Score_{k±1} >= tau_low` **hoặc** `cos(mean_k, mean_{k±1}) >= gamma`.
  `tau_low = tau_low_ratio * tau_high`, mặc định `tau_low_ratio=0.5`, `gamma=0.8`.
- Lặp đến khi không đổi; gộp các segment liền kề thành một `Window`.
- `Window.score = max Score_k` trong cụm; `start_s/end_s` lấy từ biên segment chia `sample_fps`.

`Tier1Result.scores` rải `Score_k` lên mọi frame của segment để `expand_to_frames` tính frame AUC.
`Tier1Result.segments` giữ danh sách `Segment(start, end, score, text_score, memory_score, contrast, variation)`.

## Tích hợp

- `vad/temporal/segment.py`: toàn bộ toán học thuần numpy.
- `vad/pipeline.py`: `tier1_mode` + `segment_stage` + dispatch trong `run_tier1`.
- `S1`/`S2`: cùng backbone/prompt/calib với A4c, `use_memory=True` để có memory + contrast.
- `Tier1Result.segments` mặc định `()` cho legacy.

## Giới hạn đã biết (không giả vờ đã xong)

- **Chưa có protocol calibrate `tau_high`/`tau_low`/`gamma` cho segment mode.** `calibrate_threshold.py`
  và `eval_tier2.py` từ chối `tier1_mode="segment"` thay vì dùng nhầm `candidate_windows`/τ của A4c.
- `tau_low_ratio=0.5` và `gamma=0.8` là placeholder: nếu phân phối score hẹp hoặc embedding giữa các
  segment quá giống nhau, hysteresis có thể mở rộng ra gần cả video. Phải tune trên `calib_normal`,
  không dùng ngưỡng A4c.
- `run_benchmark.py --ablation S1 --calib-manifest ...` chạy được và cho **frame AUC**; chưa có operating
  point/tier-2 end-to-end cho segment mode.
- `B_local` hiện là bank `calib_normal` toàn cục, chưa tách theo camera.
- `P~` đang là raw P (xem trên).
- Boundary tIoU là metric của slide nhưng chưa cài; frame AUC đã có qua `expand_to_frames`.

## Test

- `tests/vad_suite/test_segment.py`: background removal, novelty, DP, LSE/Top-q, C/D, score fusion,
  hysteresis (score + cosine), empty/NaN/boundary, config validation.
- `tests/vad_suite/test_pipeline.py`: S1/S2 preset, segment mode sinh `Segment`/`Window`, mode DP,
  raise khi thiếu memory/bank.
- `tests/vad_suite/test_export_windows.py`: file ngưỡng cũ thiếu `tier1_mode`/`segment` vẫn đọc được;
  file khác mode bị từ chối.
- `tests/vad_suite/test_calibrate_threshold.py`: S1/S2 bị từ chối calibrate.
