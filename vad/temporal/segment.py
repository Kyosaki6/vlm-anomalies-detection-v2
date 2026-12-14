# -*- coding: utf-8 -*-
"""Tier-1 Segment-then-Score: phân đoạn hành động trong không gian embedding rồi mới chấm điểm.

Theo slide `report/slides/temporal_segment_direction.tex`:

    1. TAS (training-free)
       - khử nền tĩnh:  e~_t = L2(e_t - median_t(e_t))
       - checkerboard novelty: d(t) = 1 - cos(mean[t-L,t), mean[t,t+L))
       - hoặc Kernel Temporal Segmentation (DP):
         min_{M,{b_k}} sum_k sum_{t in S_k} ||e~_t - mean(S_k)||^2 + lambda * M
    2. Chấm điểm đoạn S_k = [b_{k-1}, b_k)
       - P_k = LSE_beta(s_t) hoặc Top-q
       - C_k = 1 - max_j cos(mean(S_k), B_local[j])
       - D_k = mean_t (1 - cos(e_t, e_{t+1}))
       - Score_k = w1 * P~_k^text + w2 * P~_k^mem + w3 * C_k + w4 * D_k
    3. Hysteresis: core Score_k >= tau_high; mở rộng k+-1 khi Score >= tau_low hoặc cos >= gamma.

Module thuần numpy, không GPU, không đọc file. Các hàm nhận/trả mảng 1-D/2-D và không sửa input.
`Segment` dùng chỉ số mẫu, nửa mở [start, end), để `pipeline.py` đổi sang giây qua `sample_fps`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vad.types import Window

TAS_METHODS = ("checkerboard", "dp")
POOL_METHODS = ("lse", "topq")
EPS = 1e-8


@dataclass(frozen=True)
class SegmentConfig:
    """Tham số cho Segment-then-Score. Default theo slide + buổi chốt 2026-12-14."""

    tas_method: str = "checkerboard"      # 'checkerboard' | 'dp'
    novelty_window_s: float = 4.0         # L trong d(t), đổi ra mẫu bằng sample_fps
    novelty_delta: float = 0.25           # delta: ngưỡng đỉnh novelty
    dp_penalty: float = 0.5               # lambda: phạt mỗi đoạn trong DP
    min_segment_s: float = 1.0            # chặn đoạn quá ngắn; 0 = tắt
    pool_method: str = "lse"              # 'lse' | 'topq'
    lse_beta: float = 10.0                # beta trong LSE
    topq: int = 3                         # q trong Top-q
    w_text: float = 1.0                   # w1
    w_memory: float = 0.5                 # w2
    w_contrast: float = 0.5               # w3
    w_variation: float = 0.5              # w4
    tau_low_ratio: float = 0.5            # tau_low = ratio * tau_high
    gamma: float = 0.8                    # ngưỡng cosine khi mở rộng hysteresis

    def __post_init__(self) -> None:
        if self.tas_method not in TAS_METHODS:
            raise ValueError(f"tas_method phải thuộc {TAS_METHODS}, nhận {self.tas_method!r}")
        if self.pool_method not in POOL_METHODS:
            raise ValueError(f"pool_method phải thuộc {POOL_METHODS}, nhận {self.pool_method!r}")
        if self.novelty_window_s <= 0:
            raise ValueError(f"novelty_window_s phải > 0, nhận {self.novelty_window_s}")
        if not 0.0 <= self.novelty_delta <= 2.0:
            raise ValueError(f"novelty_delta phải trong [0, 2], nhận {self.novelty_delta}")
        if self.dp_penalty < 0:
            raise ValueError(f"dp_penalty phải >= 0, nhận {self.dp_penalty}")
        if self.min_segment_s < 0:
            raise ValueError(f"min_segment_s phải >= 0, nhận {self.min_segment_s}")
        if self.lse_beta <= 0:
            raise ValueError(f"lse_beta phải > 0, nhận {self.lse_beta}")
        if self.topq < 1:
            raise ValueError(f"topq phải >= 1, nhận {self.topq}")
        for name in ("w_text", "w_memory", "w_contrast", "w_variation"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} phải >= 0, nhận {getattr(self, name)}")
        if self.w_text + self.w_memory + self.w_contrast + self.w_variation <= 0:
            raise ValueError("phải có ít nhất một trọng số w1..w4 > 0")
        if not 0.0 <= self.tau_low_ratio <= 1.0:
            raise ValueError(f"tau_low_ratio phải trong [0, 1], nhận {self.tau_low_ratio}")
        if not -1.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma phải trong [-1, 1], nhận {self.gamma}")


@dataclass(frozen=True)
class Segment:
    """Một đoạn [start, end) theo chỉ số mẫu. Các score là giá trị đã dùng để fusion."""

    start: int
    end: int
    score: float = 0.0
    text_score: float = 0.0
    memory_score: float = 0.0
    contrast: float = 0.0
    variation: float = 0.0


def _validate_embeddings(frame_embs: np.ndarray) -> np.ndarray:
    e = np.asarray(frame_embs, dtype=np.float64)
    if e.ndim != 2 or e.shape[0] == 0:
        raise ValueError(f"frame_embs phải là (T, D) với T >= 1, nhận shape {e.shape}")
    if not np.isfinite(e).all():
        raise ValueError("frame_embs có NaN/Inf")
    return e


def _validate_scores(scores: np.ndarray, n: int, name: str) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1 or x.size != n:
        raise ValueError(f"{name} phải là mảng 1-D dài {n}, nhận shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} có NaN/Inf")
    return x


def remove_background(frame_embs: np.ndarray, eps: float = EPS) -> np.ndarray:
    """e~_t = L2(e_t - median_t(e_t)): bỏ nền tĩnh camera rồi chuẩn hoá L2 từng frame."""
    e = _validate_embeddings(frame_embs)
    centered = e - np.median(e, axis=0)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return centered / np.maximum(norms, eps)


def similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """S = E E^T trong slide; hữu ích để kiểm tra/trực quan, DP dùng prefix sum thay vì ma trận T x T."""
    e = _validate_embeddings(embeddings)
    return e @ e.T


def checkerboard_novelty(embeddings: np.ndarray, window: int) -> np.ndarray:
    """d(t) = 1 - cos(mean[t-window, t), mean[t, t+window)). Biên thiếu một phía -> d(t)=0."""
    if window < 1:
        raise ValueError(f"window phải >= 1, nhận {window}")
    e = _validate_embeddings(embeddings)
    n, dim = e.shape
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    prefix = np.vstack([np.zeros((1, dim)), np.cumsum(e, axis=0)])
    for t in range(n):
        left0, left1 = max(0, t - window), t
        right0, right1 = t, min(n, t + window)
        if left1 <= left0 or right1 <= right0:
            continue
        left = (prefix[left1] - prefix[left0]) / (left1 - left0)
        right = (prefix[right1] - prefix[right0]) / (right1 - right0)
        ln, rn = np.linalg.norm(left), np.linalg.norm(right)
        if ln < EPS or rn < EPS:
            continue
        cos = float(np.clip(np.dot(left, right) / (ln * rn), -1.0, 1.0))
        out[t] = 1.0 - cos
    return out


def _enforce_min_segments(boundaries: list[int], min_len: int, n: int) -> list[int]:
    """Gộp các đoạn ngắn bằng cách bỏ biên gần nhất cho đến khi mọi đoạn >= min_len."""
    if min_len <= 1 or len(boundaries) <= 2:
        return boundaries
    b = list(boundaries)
    while len(b) > 2:
        lengths = [b[i + 1] - b[i] for i in range(len(b) - 1)]
        short = [i for i, length in enumerate(lengths) if length < min_len]
        if not short:
            break
        # Bỏ biên giữa đoạn ngắn nhất; nếu đoạn ngắn ở đầu/cuối thì bỏ biên kề nó.
        i = min(short, key=lambda k: lengths[k])
        remove = i + 1 if i + 1 < len(b) - 1 else i
        if remove <= 0 or remove >= len(b) - 1:
            break
        b.pop(remove)
    return b


def novelty_boundaries(novelty: np.ndarray, delta: float, min_segment_samples: int = 1) -> list[int]:
    """Cắt tại đỉnh cục bộ d(t) >= delta. Luôn có biên 0 và T.

    Plateau bằng nhau được gộp thành một đỉnh ở giữa; plateau phẳng toàn video (không có sườn dốc)
    không tạo biên, tránh cắt mỗi mẫu khi d(t) hằng.
    """
    d = np.asarray(novelty, dtype=np.float64)
    if d.ndim != 1:
        raise ValueError(f"novelty phải là mảng 1-D, nhận shape {d.shape}")
    if not np.isfinite(d).all():
        raise ValueError("novelty có NaN/Inf")
    if not 0.0 <= delta <= 2.0:
        raise ValueError(f"delta phải trong [0, 2], nhận {delta}")
    n = d.size
    if n == 0:
        return [0]
    cuts = [0]
    t = 1
    while t < n - 1:
        if d[t] < delta or d[t] < d[t - 1] or d[t] < d[t + 1]:
            t += 1
            continue
        a = t
        while a > 1 and d[a - 1] == d[t]:
            a -= 1
        b = t
        while b < n - 2 and d[b + 1] == d[t]:
            b += 1
        # Chỉ nhận plateau có ít nhất một sườn dốc; plateau phẳng toàn video không phải đỉnh.
        if (d[a] >= d[a - 1] and d[b] >= d[b + 1]
                and (d[a] > d[a - 1] or d[b] > d[b + 1])):
            cuts.append((a + b) // 2)
        t = b + 1
    cuts.append(n)
    return _enforce_min_segments(sorted(set(cuts)), max(1, int(min_segment_samples)), n)


def dp_boundaries(embeddings: np.ndarray, penalty: float, min_segment_samples: int = 1) -> list[int]:
    """Kernel Temporal Segmentation bằng DP: tối thiểu phương sai nội đoạn + penalty * số đoạn.

    Chi phí đoạn [i, j) tính O(1) từ prefix sum của E và ||E||^2. Độ phức tạp O(T^2 D).
    """
    if penalty < 0:
        raise ValueError(f"penalty phải >= 0, nhận {penalty}")
    e = _validate_embeddings(embeddings)
    n, dim = e.shape
    min_len = max(1, int(min_segment_samples))
    if n <= min_len:
        return [0, n]
    prefix = np.vstack([np.zeros((1, dim)), np.cumsum(e, axis=0)])
    energy = np.concatenate([[0.0], np.cumsum(np.sum(e * e, axis=1))])
    dp = np.full(n + 1, np.inf, dtype=np.float64)
    prev = np.full(n + 1, -1, dtype=np.int64)
    dp[0] = 0.0
    for j in range(1, n + 1):
        i_max = j - min_len
        if i_max < 0:
            continue
        i = np.arange(0, i_max + 1)
        length = (j - i).astype(np.float64)
        means = (prefix[j] - prefix[i]) / length[:, None]
        cost = (energy[j] - energy[i]) - length * np.sum(means * means, axis=1)
        values = dp[i] + np.maximum(cost, 0.0) + penalty
        k = int(np.argmin(values))
        dp[j] = values[k]
        prev[j] = int(i[k])
    if not np.isfinite(dp[n]):
        return [0, n]
    bounds = [n]
    j = n
    while j > 0:
        j = int(prev[j])
        if j < 0:
            return [0, n]
        bounds.append(j)
    return sorted(set(bounds))


def lse_pool(values: np.ndarray, beta: float) -> float:
    """(1/beta) log(mean(exp(beta * s))) — bản ổn định số học."""
    if beta <= 0:
        raise ValueError(f"beta phải > 0, nhận {beta}")
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("lse_pool cần ít nhất một giá trị")
    if not np.isfinite(x).all():
        raise ValueError("values có NaN/Inf")
    m = float(np.max(beta * x))
    return float((m + np.log(np.mean(np.exp(beta * x - m)))) / beta)


def topq_pool(values: np.ndarray, q: int) -> float:
    """Trung bình q giá trị lớn nhất; q > độ dài thì dùng cả đoạn."""
    if q < 1:
        raise ValueError(f"q phải >= 1, nhận {q}")
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("topq_pool cần ít nhất một giá trị")
    if not np.isfinite(x).all():
        raise ValueError("values có NaN/Inf")
    k = min(q, x.size)
    return float(np.sort(x)[-k:].mean())


def pooled(values: np.ndarray, config: SegmentConfig) -> float:
    if config.pool_method == "lse":
        return lse_pool(values, config.lse_beta)
    return topq_pool(values, config.topq)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < EPS or nb < EPS:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def segment_contrast(mean_emb: np.ndarray, normal_bank: np.ndarray | None) -> float:
    """C_k = 1 - max_j cos(mean(S_k), B_local[j]); không có bank -> 0 (caller phải cảnh báo nếu w3>0)."""
    if normal_bank is None:
        return 0.0
    if np.linalg.norm(mean_emb) < EPS:
        return 0.0
    bank = np.asarray(normal_bank, dtype=np.float64)
    if bank.ndim != 2 or bank.shape[0] == 0:
        return 0.0
    if not np.isfinite(bank).all():
        raise ValueError("normal_bank có NaN/Inf")
    norms = np.linalg.norm(bank, axis=1) * np.linalg.norm(mean_emb)
    sims = (bank @ mean_emb) / np.maximum(norms, EPS)
    return float(1.0 - np.clip(np.max(sims), -1.0, 1.0))


def segment_variation(frame_embs: np.ndarray, start: int, end: int) -> float:
    """D_k = trung bình 1 - cos(e_t, e_{t+1}) trong đoạn; đoạn 1 mẫu -> 0."""
    e = np.asarray(frame_embs, dtype=np.float64)
    if e.ndim != 2 or not 0 <= start < end <= e.shape[0]:
        raise ValueError(f"đoạn [{start}, {end}) không hợp lệ cho {e.shape}")
    if not np.isfinite(e[start:end]).all():
        raise ValueError("frame_embs trong đoạn có NaN/Inf")
    if end - start <= 1:
        return 0.0
    a, b = e[start:end - 1], e[start + 1:end]
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = np.maximum(na * nb, EPS)
    cos = np.sum(a * b, axis=1) / denom
    return float(np.mean(1.0 - np.clip(cos, -1.0, 1.0)))


def score_segments(frame_embs: np.ndarray, text_scores: np.ndarray, memory_scores: np.ndarray | None,
                   normal_bank: np.ndarray | None, boundaries: list[int],
                   config: SegmentConfig) -> tuple[Segment, ...]:
    """Chấm điểm từng đoạn theo công thức Score_k trong slide.

    P~^text, P~^mem: slide ghi tilde nhưng không định nghĩa chuẩn hoá. Bản này dùng raw pooled score
    (P~ = P) vì z-score theo từng video sẽ xoá mức bất thường tuyệt đối giữa các video và suy biến
    khi video chỉ có một segment. C_k, D_k dùng embedding gốc như công thức slide.
    """
    e = _validate_embeddings(frame_embs)
    n = e.shape[0]
    text = _validate_scores(text_scores, n, "text_scores")
    memory = None if memory_scores is None else _validate_scores(memory_scores, n, "memory_scores")
    if config.w_memory > 0 and memory is None:
        raise ValueError("w_memory > 0 nhưng không có memory_scores (không được lặng lẽ bỏ term memory)")
    if config.w_contrast > 0 and (normal_bank is None or np.asarray(normal_bank).size == 0):
        raise ValueError("w_contrast > 0 nhưng không có normal_bank (không được lặng lẽ bỏ term contrast)")
    if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != n:
        raise ValueError(f"boundaries phải bắt đầu 0 và kết thúc {n}, nhận {boundaries}")
    if any(b <= a for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError(f"boundaries phải tăng nghiêm ngặt, nhận {boundaries}")

    spans = list(zip(boundaries, boundaries[1:]))
    raw_text = np.array([pooled(text[a:b], config) for a, b in spans], dtype=np.float64)
    raw_mem = (np.array([pooled(memory[a:b], config) for a, b in spans], dtype=np.float64)
               if memory is not None else np.zeros(len(spans), dtype=np.float64))
    # P~ trong slide: chưa có thống kê calib cho segment nên dùng raw P. Z-score theo từng video sẽ
    # xoá mức bất thường tuyệt đối giữa các video và suy biến khi video chỉ có 1 segment.
    norm_text = raw_text
    norm_mem = raw_mem

    out: list[Segment] = []
    for k, (a, b) in enumerate(spans):
        mean_raw = e[a:b].mean(axis=0)
        contrast = segment_contrast(mean_raw, normal_bank)
        variation = segment_variation(e, a, b)
        score = (config.w_text * norm_text[k] + config.w_memory * norm_mem[k]
                 + config.w_contrast * contrast + config.w_variation * variation)
        out.append(Segment(start=a, end=b, score=float(score), text_score=float(raw_text[k]),
                           memory_score=float(raw_mem[k]), contrast=float(contrast),
                           variation=float(variation)))
    return tuple(out)


def _segment_means(frame_embs: np.ndarray, segments: tuple[Segment, ...]) -> list[np.ndarray]:
    e = np.asarray(frame_embs, dtype=np.float64)
    return [e[s.start:s.end].mean(axis=0) for s in segments]


def hysteresis_windows(frame_embs: np.ndarray, segments: tuple[Segment, ...], tau_high: float,
                       tau_low_ratio: float, gamma: float, sample_fps: float,
                       video_id: str = "") -> list[Window]:
    """Core >= tau_high; mở rộng k+-1 khi Score >= tau_low hoặc cos(mean_k, mean_neighbor) >= gamma."""
    if sample_fps <= 0:
        raise ValueError(f"sample_fps phải > 0, nhận {sample_fps}")
    if not np.isfinite(tau_high):
        raise ValueError(f"tau_high phải hữu hạn, nhận {tau_high}")
    if tau_high < 0:
        raise ValueError(f"tau_high phải >= 0 (score của segment không âm), nhận {tau_high}")
    if not 0.0 <= tau_low_ratio <= 1.0:
        raise ValueError(f"tau_low_ratio phải trong [0, 1], nhận {tau_low_ratio}")
    if not -1.0 <= gamma <= 1.0:
        raise ValueError(f"gamma phải trong [-1, 1], nhận {gamma}")
    if not segments:
        return []
    e = _validate_embeddings(frame_embs)
    if any(not (0 <= s.start < s.end <= e.shape[0]) for s in segments):
        raise ValueError("segments có đoạn nằm ngoài frame_embs")
    if segments[0].start != 0 or segments[-1].end != e.shape[0]:
        raise ValueError("segments phải phủ từ 0 đến hết frame_embs")
    if any(b.start != a.end for a, b in zip(segments, segments[1:])):
        raise ValueError("segments phải liền kề, không chồng lấn/hở")
    scores = np.array([s.score for s in segments], dtype=np.float64)
    means = _segment_means(e, segments)
    selected = set(int(k) for k in np.flatnonzero(scores >= tau_high))
    if not selected:
        return []
    tau_low = tau_low_ratio * tau_high
    changed = True
    while changed:
        changed = False
        for k in list(selected):
            for nb in (k - 1, k + 1):
                if 0 <= nb < len(segments) and nb not in selected:
                    if scores[nb] >= tau_low or _cosine(means[k], means[nb]) >= gamma:
                        selected.add(nb)
                        changed = True
    ordered = sorted(selected)
    runs: list[list[int]] = [[ordered[0]]]
    for k in ordered[1:]:
        if k == runs[-1][-1] + 1:
            runs[-1].append(k)
        else:
            runs.append([k])
    return [Window(video_id=video_id, start_s=segments[r[0]].start / sample_fps,
                   end_s=segments[r[-1]].end / sample_fps,
                   score=float(max(segments[k].score for k in r))) for r in runs]


def scores_to_frames(segments: tuple[Segment, ...], n_samples: int) -> np.ndarray:
    """Rải score của từng đoạn lên mọi frame thuộc đoạn, để `expand_to_frames` tính AUC frame-level."""
    if n_samples < 0:
        raise ValueError(f"n_samples phải >= 0, nhận {n_samples}")
    out = np.zeros(n_samples, dtype=np.float64)
    covered = np.zeros(n_samples, dtype=bool)
    for s in segments:
        if not 0 <= s.start < s.end <= n_samples:
            raise ValueError(f"segment [{s.start}, {s.end}) nằm ngoài [0, {n_samples})")
        out[s.start:s.end] = s.score
        covered[s.start:s.end] = True
    if n_samples and not covered.all():
        raise ValueError("segments không phủ hết các mẫu")
    return out
