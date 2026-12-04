# -*- coding: utf-8 -*-
"""Tỷ lệ láng giềng cùng lớp trong chỉ mục RAFT. Không dựng lại chỉ mục, không đụng tập test.

Mỗi video lấy hit đầu tiên sau khi loại chính nó, rồi đếm phần có `event_class` trùng query.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from vad.index.siglip import Hit, SiglipIndex
from vad.train.raft import Clip

SearchFn = Callable[..., tuple[Hit, ...]]


def same_class_rate(
    index: SiglipIndex, catalog: Mapping[str, Clip], search: SearchFn | None = None
) -> tuple[float, int, str]:
    """(fraction, n_same, worst_class). worst_class là lớp có tỷ lệ cùng lớp thấp nhất.

    `search` mặc định là `index.search` và phải nhận `(embedding, k, exclude_video_id)`.
    Callable truyền vào thay thế `index.search` toàn bộ, nên nó tự phải loại video của query.
    Hòa tỷ lệ thì lớp đứng trước theo alphabet thắng, vì khoá sắp là `(tỷ lệ, tên lớp)` tăng dần.
    Một video không có trong catalog, hoặc truy ra chính nó, thì ValueError.
    """
    if not index.video_ids:
        raise ValueError("chỉ mục rỗng")
    lookup = index.search if search is None else search
    per_class: dict[str, list[bool]] = {}
    for i, vid in enumerate(index.video_ids):
        clip = catalog.get(vid)
        if clip is None:
            raise KeyError(vid)
        hits = lookup(index.vectors[i], k=1, exclude_video_id=vid)
        if not hits or hits[0].video_id == vid:
            raise ValueError(f"{vid} truy ra chính nó hoặc không có láng giềng")
        neighbour = catalog.get(hits[0].video_id)
        if neighbour is None:
            raise KeyError(hits[0].video_id)
        per_class.setdefault(clip.event_class, []).append(
            neighbour.event_class == clip.event_class
        )
    counts = {cls: int(np.sum(flags)) for cls, flags in per_class.items()}
    total = sum(len(flags) for flags in per_class.values())
    same = sum(counts.values())
    worst = min(per_class, key=lambda c: (counts[c] / len(per_class[c]), c))
    return same / total, same, worst
