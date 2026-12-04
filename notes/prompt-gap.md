# Prompt gap — adapter chưa từng thấy câu hỏi lúc chấm (T4)

**Người viết:** Phước · **Ngày:** 2026-12-02
**Kết quả đang chẩn đoán:** citation accuracy **0.0211** (2/95), class prior **0.2632**, abstain **0.9394** (`notes/holdout.md`).
**File liên quan:** `vad/train/citation.py:18` (`prompt_text`), `scripts/train_lora.py:275` (train), `scripts/train_lora.py:325` (chấm).

## Ba trường bắt buộc

| Field | Value |
|---|---|
| Prompt lúc chấm | `Name the event and cite the clip, or say Normal.` + `Retrieved clips:` + danh sách `rank. video_id` |
| Có tên lớp trong prompt | Không |
| Adapter chấm 2026-11-26 được train trên prompt này | Không |

## Prompt nguyên văn

`prompt_text` dựng user turn như sau (ví dụ với hai clip):

```text
Name the event and cite the clip, or say Normal.
Retrieved clips:
1. Abuse001_x264
2. Arrest002_x264
```

Prompt chỉ có thứ hạng và `video_id`. Nó không có `event_class`, không đánh dấu clip nào là `golden`, và không nói clip nào cùng lớp với query. Câu trả lời đúng lúc train là `"<event_class>, cited from <video_id>"`, nên phần tên lớp phải đến từ ảnh, không từ prompt.

## Adapter đã học câu nào

Đường train trước `deb8603` dùng đúng một câu, không có danh sách clip:

```text
Name the event and cite the clip, or say Normal.
```

`git show deb8603^:scripts/train_lora.py` cho thấy dòng đó. `deb8603` (2026-11-26 18:05) mới thay nó bằng `prompt_text(example)` và thêm hàm `generate` dùng cùng `prompt_text` để chấm.

Lần chấm 2026-11-26 chạy sau hai reading 15:06:32 và 15:08:00 (`notes/2026-11-21-phase3-report.md:56`), còn commit ghi lại lần chạy là 18:05. Adapter lưu ngày 2026-11-25 không thấy `prompt_text` (comment tại `vad/train/citation.py:23`), và adapter của lần chấm cũng được train bằng đường train cũ trước khi `prompt_text` vào `_gpu_step`. Vì vậy danh sách clip xuất hiện lần đầu ở lúc inference, không phải lúc train.

Hệ quả: 62/66 ví dụ abstain và 2/95 golden được cite đúng là hành vi của một adapter chưa được train trên định dạng prompt đó. Stop rule `0.0211 < 0.2632` vẫn đúng: không chạy `scripts/eval_trained.py`, không có `results/trained/R3.json`.

## Khuyến nghị

1. **Train và chấm bằng cùng một `prompt_text`** — giữ nguyên danh sách `Retrieved clips` trong user turn khi train, rồi retrain và chấm lại holdout; không thêm tên lớp vào prompt.
