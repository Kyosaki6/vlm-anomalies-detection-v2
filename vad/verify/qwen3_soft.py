# -*- coding: utf-8 -*-
"""Continuous Soft VLM Verification (Qwen3-VL-8B) & Calibrated 3-Way Fusion (Phase 4 / C3).

Replaces binary hard-gating (which subtracted -5.10 AUC in A6) with:
  1. Dense peak-centered clip sampling (8-12s at 1-2 fps -> 8-16 frames; sliding 12s sub-windows
     for long windows > 20s).
  2. Continuous soft first-token logit probability:
         p_VLM = P("Yes") / (P("Yes") + P("No"))
     grounded with the 2-hop GraphRAGContextPacket.
  3. Structured JSON alert explanation only for confirmed alerts above threshold tau.
  4. Calibrated continuous fusion:
         S_final(t) = w1 * S_temp(t) + w2 * S_rag(t) + w3 * S_vlm(t)
     with smooth exponential decay to a prior outside VLM-evaluated windows (never hard-zeroing).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from vad.eval.metrics import fast_frame_level_auc
from vad.graph.graphrag import GraphRAGContextPacket
from vad.types import EventType, Window

DEFAULT_QWEN3_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
PROMPT_DOMAINS = ("cctv", "cctv_subtle", "cctv_subtle_v2", "vera_decomposed", "general")
VERA_AGG_MODES = ("max", "noisy_or")

VERA_BASE_QUESTIONS: dict[str, str] = {
    "property_stealth": (
        "Is a person concealing merchandise into clothing/bags, bypassing checkout, "
        "or stealthily taking property without permission?"
    ),
    "intrusion_night": (
        "Is a person forcing a door/window/lock, climbing a fence/barrier, "
        "sweeping a flashlight in a dark closed space, or rummaging after hours?"
    ),
    "fire_explosion": (
        "Are visible flames, deliberate ignition, an explosion flash, or a rising smoke plume "
        "occurring (not static streetlights or headlights)?"
    ),
    "traffic_impact": (
        "Is a sudden vehicle collision, sharp swerve/rollover, or pedestrian/rider being "
        "struck or knocked down occurring?"
    ),
    "violence_weapon": (
        "Is physical fighting, violent striking/assault, armed threat/robbery, "
        "or someone shooting a firearm occurring?"
    ),
}

_EVENT_TO_VERA_KEY: dict[str, str] = {
    "Shoplifting": "property_stealth",
    "Stealing": "property_stealth",
    "Burglary": "intrusion_night",
    "Unauthorized_Access": "intrusion_night",
    "Vandalism": "intrusion_night",
    "Arson": "fire_explosion",
    "Explosion": "fire_explosion",
    "Fire_Leak_Damage": "fire_explosion",
    "RoadAccidents": "traffic_impact",
    "Fighting": "violence_weapon",
    "Assault": "violence_weapon",
    "Abuse": "violence_weapon",
    "Robbery": "violence_weapon",
    "Shooting": "violence_weapon",
    "Riot": "violence_weapon",
}


def _build_graphrag_guiding_items(
    context_packet: GraphRAGContextPacket | None,
    top_k: int = 3,
) -> list[tuple[str, str]]:
    """Select top-K (question_key, question_text) VERA binary visual checks routed by 2-Hop GraphRAG."""
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    ordered: list[tuple[str, str]] = []
    seen_q: set[str] = set()

    def _add(key: str, q: str) -> None:
        q_clean = q.strip()
        if q_clean and q_clean not in seen_q:
            seen_q.add(q_clean)
            ordered.append((key, q_clean))

    if context_packet is not None:
        for ev in context_packet.top_event_types:
            key = _EVENT_TO_VERA_KEY.get(str(ev))
            if key and key in VERA_BASE_QUESTIONS:
                _add(key, VERA_BASE_QUESTIONS[key])

        cues = [str(c).replace("_", " ").strip() for c in context_packet.visual_cues[:3] if str(c).strip()]
        if cues:
            top_ev = context_packet.top_event_types[0] if context_packet.top_event_types else "security anomaly"
            diff = ""
            if context_packet.confused_with_checks:
                first_chk = context_packet.confused_with_checks[0]
                if isinstance(first_chk, dict):
                    diff = str(first_chk.get("differentiator") or "").strip()
            cue_question = f"Do these frames show {top_ev} cues ({', '.join(cues)})"
            if diff:
                cue_question = f"{cue_question} — noting: {diff}?"
            else:
                cue_question = f"{cue_question}?"
            cue_key = _EVENT_TO_VERA_KEY.get(str(top_ev), "graphrag_cue")
            _add(cue_key, cue_question)

    for key, q in VERA_BASE_QUESTIONS.items():
        _add(key, q)

    return ordered[: int(top_k)]


def build_graphrag_guiding_questions(
    context_packet: GraphRAGContextPacket | None,
    top_k: int = 3,
) -> list[str]:
    """Select top-K VERA binary visual checks routed by 2-Hop GraphRAG context."""
    return [q for _, q in _build_graphrag_guiding_items(context_packet, top_k=top_k)]


def load_vera_priors(path: str | Path) -> dict[str, float]:
    """Load calibrated per-question VERA normal logit priors from JSON (UTF-8-SIG)."""
    p = Path(path)
    with open(p, encoding="utf-8-sig") as f:
        data = json.load(f)
    raw = data.get("priors", data) if isinstance(data, dict) else {}
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid VERA priors JSON structure in {p}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite VERA prior for {k!r}: {v}")
        out[str(k)] = fv
    return out

# Injectable runners for CPU unit tests (real model is lazy-loaded only when runners are None)
LogitRunner = Callable[[str, str, Sequence[Any]], tuple[float, float]]
JsonRunner = Callable[[str, str, Sequence[Any]], str]


@dataclass(frozen=True)
class ClipPlan:
    """One dense clip to sample and score with Qwen3-VL."""

    video_id: str
    start_s: float
    end_s: float
    peak_s: float
    timestamps_s: tuple[float, ...]


@dataclass(frozen=True)
class SoftClipVerdict:
    """Continuous VLM probability for one evaluated clip."""

    video_id: str
    start_s: float
    end_s: float
    p_vlm: float


@dataclass(frozen=True)
class StructuredAlertExplanation:
    """Structured JSON output emitted for confirmed alerts above operating threshold."""

    event_type: EventType
    caption: str
    matched_past_events: tuple[str, ...]
    visual_cues_confirmed: tuple[str, ...]
    handling_plan: tuple[str, ...]
    p_vlm: float
    esoac: dict[str, Any] | None = None


def sample_clip_timestamps(
    start_s: float,
    end_s: float,
    clip_fps: float = 1.5,
    min_frames: int = 8,
    max_frames: int = 16,
) -> tuple[float, ...]:
    """Compute 8-16 evenly spaced timestamps inside [start_s, end_s]."""
    if end_s < start_s:
        raise ValueError(f"end_s ({end_s}) < start_s ({start_s})")
    if clip_fps <= 0 or min_frames < 1 or max_frames < min_frames:
        raise ValueError("Invalid clip_fps / min_frames / max_frames")
    dur = max(0.0, end_s - start_s)
    n = int(round(dur * clip_fps))
    n = max(min_frames, min(max_frames, n))
    if dur == 0.0:
        return tuple(round(start_s, 3) for _ in range(n))
    ts = np.linspace(start_s, end_s, n)
    return tuple(round(float(t), 3) for t in ts)


def plan_peak_centered_clips(
    window: Window,
    snippet_scores: np.ndarray,
    sample_fps: float,
    video_duration_s: float,
    clip_s: float = 10.0,
    long_window_s: float = 20.0,
    sub_clip_s: float = 12.0,
    sub_stride_s: float = 8.0,
    clip_fps: float = 1.5,
    min_frames: int = 8,
    max_frames: int = 16,
    max_peaks: int = 1,
    adaptive_zoom: bool = False,
) -> list[ClipPlan]:
    """Plan dense 8-12s peak-centered clips (or sliding 12s sub-windows if window > 20s)."""
    if sample_fps <= 0 or video_duration_s <= 0:
        raise ValueError("sample_fps and video_duration_s must be > 0")
    if max_peaks < 1:
        raise ValueError(f"max_peaks must be >= 1, got {max_peaks}")
    scores = np.asarray(snippet_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("snippet_scores must be non-empty 1-D array")

    def _peak_in(s_s: float, e_s: float) -> float:
        i0 = max(0, int(math.floor(s_s * sample_fps)))
        i1 = min(scores.size, max(i0 + 1, int(math.ceil(e_s * sample_fps))))
        rel = int(np.argmax(scores[i0:i1]))
        return min(video_duration_s, (i0 + rel + 0.5) / sample_fps)

    def _multi_peaks_in(s_s: float, e_s: float, k: int) -> list[float]:
        i0 = max(0, int(math.floor(s_s * sample_fps)))
        i1 = min(scores.size, max(i0 + 1, int(math.ceil(e_s * sample_fps))))
        work = scores[i0:i1].copy()
        sep = max(1, int(round((clip_s / 2.0) * sample_fps)))
        peaks: list[float] = []
        for _ in range(k):
            if not np.isfinite(work).any():
                break
            rel = int(np.nanargmax(work))
            if not math.isfinite(float(work[rel])):
                break
            peaks.append(min(video_duration_s, (i0 + rel + 0.5) / sample_fps))
            lo = max(0, rel - sep)
            hi = min(work.size, rel + sep + 1)
            work[lo:hi] = -np.inf
        return sorted(peaks)

    w_start = max(0.0, float(window.start_s))
    w_end = min(float(video_duration_s), float(window.end_s))
    if w_end <= w_start:
        w_end = min(float(video_duration_s), w_start + 1.0)

    plans: list[ClipPlan] = []
    if (w_end - w_start) <= long_window_s:
        eff_clip_s = clip_s
        eff_clip_fps = clip_fps
        if adaptive_zoom and (w_end - w_start) <= 6.0:
            eff_clip_s = max(4.0, min(clip_s, (w_end - w_start) + 2.0))
            eff_clip_fps = max(clip_fps, 2.5)
        peak_times = [_peak_in(w_start, w_end)] if max_peaks == 1 else _multi_peaks_in(w_start, w_end, max_peaks)
        half = eff_clip_s / 2.0
        seen_spans: set[tuple[float, float]] = set()
        for peak_s in peak_times:
            c_start = max(0.0, peak_s - half)
            c_end = min(video_duration_s, c_start + eff_clip_s)
            c_start = max(0.0, c_end - eff_clip_s)
            span = (round(c_start, 3), round(c_end, 3))
            if span in seen_spans:
                continue
            seen_spans.add(span)
            plans.append(
                ClipPlan(
                    video_id=window.video_id,
                    start_s=span[0],
                    end_s=span[1],
                    peak_s=round(peak_s, 3),
                    timestamps_s=sample_clip_timestamps(c_start, c_end, eff_clip_fps, min_frames, max_frames),
                )
            )
        return plans

    # Long window (> 20s): slide sub_clip_s sub-windows across [w_start, w_end]
    cur = w_start
    while cur < w_end:
        c_end = min(video_duration_s, cur + sub_clip_s)
        c_start = max(0.0, c_end - sub_clip_s)
        peak_s = _peak_in(c_start, c_end)
        plans.append(
            ClipPlan(
                video_id=window.video_id,
                start_s=round(c_start, 3),
                end_s=round(c_end, 3),
                peak_s=round(peak_s, 3),
                timestamps_s=sample_clip_timestamps(c_start, c_end, clip_fps, min_frames, max_frames),
            )
        )
        if c_end >= w_end:
            break
        cur += sub_stride_s
    return plans


def yes_no_probability(logit_yes: float, logit_no: float) -> float:
    """Numerically stable 2-class softmax P('Yes') / (P('Yes') + P('No'))."""
    if not (math.isfinite(logit_yes) and math.isfinite(logit_no)):
        raise ValueError(f"Logits must be finite, got yes={logit_yes}, no={logit_no}")
    diff = max(-60.0, min(60.0, float(logit_yes) - float(logit_no)))
    return float(1.0 / (1.0 + math.exp(-diff)))


def parse_structured_explanation(raw: str, p_vlm: float) -> StructuredAlertExplanation:
    """Strictly parse confirmed-alert JSON output from Qwen3-VL; raise ValueError if invalid."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in VLM output: {raw[:80]!r}")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise ValueError(f"Malformed JSON from VLM: {e}") from e

    for req in ("event_type", "caption", "matched_past_events", "visual_cues_confirmed", "handling_plan"):
        if req not in data:
            raise ValueError(f"Missing required key {req!r} in VLM alert JSON")

    def _as_str_tuple(val: Any, key: str) -> tuple[str, ...]:
        if not isinstance(val, list):
            raise ValueError(f"Key {key!r} must be a list, got {type(val).__name__}")
        return tuple(str(x) for x in val)

    esoac = data.get("esoac")
    if esoac is not None and not isinstance(esoac, dict):
        raise ValueError("Optional 'esoac' field must be a dict or null")

    return StructuredAlertExplanation(
        event_type=EventType.from_label(str(data["event_type"])),
        caption=str(data["caption"]),
        matched_past_events=_as_str_tuple(data["matched_past_events"], "matched_past_events"),
        visual_cues_confirmed=_as_str_tuple(data["visual_cues_confirmed"], "visual_cues_confirmed"),
        handling_plan=_as_str_tuple(data["handling_plan"], "handling_plan"),
        p_vlm=float(p_vlm),
        esoac=esoac,
    )


def project_vlm_scores_with_decay(
    n_samples: int,
    sample_fps: float,
    verdicts: Sequence[SoftClipVerdict],
    prior: float = 0.5,
    decay_tau_s: float = 6.0,
) -> np.ndarray:
    """Project clip-level p_VLM scores onto the snippet timeline with smooth prior decay.

    Outside VLM-evaluated windows, scores decay smoothly toward `prior` (never hard-zeroing).
    """
    if n_samples < 0 or sample_fps <= 0:
        raise ValueError("n_samples must be >= 0 and sample_fps > 0")
    if n_samples == 0:
        return np.empty(0, dtype=np.float64)
    if not verdicts:
        return np.full(n_samples, float(prior), dtype=np.float64)

    times = (np.arange(n_samples, dtype=np.float64) + 0.5) / sample_fps
    out = np.full(n_samples, float(prior), dtype=np.float64)

    # For each sample, compute the highest-influence decayed contribution from all evaluated clips
    best_weight = np.zeros(n_samples, dtype=np.float64)
    for v in verdicts:
        if not (0.0 <= v.p_vlm <= 1.0):
            raise ValueError(f"p_vlm must be in [0, 1], got {v.p_vlm}")
        dist = np.where(
            times < v.start_s,
            v.start_s - times,
            np.where(times > v.end_s, times - v.end_s, 0.0),
        )
        if decay_tau_s <= 0.0:
            w = (dist == 0.0).astype(np.float64)
        else:
            w = np.exp(-dist / decay_tau_s)
        candidate = prior + w * (v.p_vlm - prior)
        # Prefer clips with stronger proximity weight; break ties by higher p_vlm
        take = (w > best_weight + 1e-9) | ((np.abs(w - best_weight) <= 1e-9) & (candidate > out))
        out = np.where(take, candidate, out)
        best_weight = np.where(take, w, best_weight)
    return out


def fuse_three_way(
    s_temp: np.ndarray,
    s_rag: np.ndarray,
    s_vlm: np.ndarray,
    w1: float = 0.5,
    w2: float = 0.2,
    w3: float = 0.3,
    rag_temp: float = 0.1,
) -> np.ndarray:
    """Calibrated continuous 3-way fusion: S_final = w1*S_temp + w2*sigmoid(S_rag/T) + w3*S_vlm."""
    st = np.asarray(s_temp, dtype=np.float64)
    sr = np.asarray(s_rag, dtype=np.float64)
    sv = np.asarray(s_vlm, dtype=np.float64)
    if not (st.shape == sr.shape == sv.shape):
        raise ValueError(f"Shape mismatch: temp={st.shape}, rag={sr.shape}, vlm={sv.shape}")
    if not (np.isfinite(st).all() and np.isfinite(sr).all() and np.isfinite(sv).all()):
        raise ValueError("Input scores contain NaN or Inf")
    denom = w1 + w2 + w3
    if denom <= 0 or rag_temp <= 0:
        raise ValueError("Weights sum and rag_temp must be > 0")
    sr_prob = 1.0 / (1.0 + np.exp(-np.clip(sr / rag_temp, -60.0, 60.0)))
    return (w1 * st + w2 * sr_prob + w3 * sv) / denom


def fuse_vlm_residual(
    s_base: np.ndarray,
    sample_fps: float,
    verdicts: Sequence[SoftClipVerdict],
    vlm_weight: float = 0.15,
    vlm_temp: float = 3.0,
    decay_tau_s: float = 6.0,
    vlm_weight_down: float | None = None,
    high_conf_floor: float = 0.75,
    adaptive_decay: bool = False,
    contrast_gate_margin: float | None = None,
) -> np.ndarray:
    """Proximity-gated residual fusion with temperature-scaled VLM probabilities.

    Outside VLM-evaluated windows, influence m(t) decays smoothly to 0 so un-evaluated
    normal frames retain their exact Tier-1 score s_base(t) instead of drifting to a flat prior.

    When ``vlm_weight_down is None`` (default) and ``contrast_gate_margin is None``, uses symmetric
    blending with ``vlm_weight``.
    When ``vlm_weight_down`` is provided, boosts (``p_cal >= s_base``) use ``vlm_weight`` while
    suppressions (``p_cal < s_base``) use ``vlm_weight_down`` and are further attenuated for
    high-confidence Tier-1 detections (``s_base >= high_conf_floor``).
    When ``adaptive_decay=True``, each verdict uses ``min(decay_tau_s, max(1.0, 0.5 * dur_s))``.
    When ``contrast_gate_margin`` is set in ``[0, 1)``, suppression on localized peaks
    (``s_base - median(s_base) >= margin``) is smoothly attenuated while flat high-baseline
    false positives retain full suppression.
    """
    base = np.asarray(s_base, dtype=np.float64)
    if base.ndim != 1:
        raise ValueError(f"s_base must be 1-D, got shape {base.shape}")
    if sample_fps <= 0 or vlm_temp <= 0:
        raise ValueError("sample_fps and vlm_temp must be > 0")
    if not (math.isfinite(vlm_weight) and 0.0 <= vlm_weight <= 1.0):
        raise ValueError(f"vlm_weight must be in [0, 1], got {vlm_weight}")
    if vlm_weight_down is not None and not (math.isfinite(vlm_weight_down) and 0.0 <= vlm_weight_down <= 1.0):
        raise ValueError(f"vlm_weight_down must be in [0, 1], got {vlm_weight_down}")
    if not (math.isfinite(high_conf_floor) and 0.0 <= high_conf_floor <= 1.0):
        raise ValueError(f"high_conf_floor must be in [0, 1], got {high_conf_floor}")
    if contrast_gate_margin is not None and not (
        math.isfinite(contrast_gate_margin) and 0.0 <= contrast_gate_margin < 1.0
    ):
        raise ValueError(f"contrast_gate_margin must be in [0, 1), got {contrast_gate_margin}")
    if not np.isfinite(base).all():
        raise ValueError("s_base contains NaN or Inf")
    w_down_val = vlm_weight if vlm_weight_down is None else float(vlm_weight_down)
    if base.size == 0 or not verdicts or (vlm_weight == 0.0 and w_down_val == 0.0):
        return base.copy()

    times = (np.arange(base.size, dtype=np.float64) + 0.5) / sample_fps
    best_m = np.zeros(base.size, dtype=np.float64)
    best_p = np.zeros(base.size, dtype=np.float64)

    for v in verdicts:
        p_clamped = min(1.0 - 1e-6, max(1e-6, float(v.p_vlm)))
        logit = math.log(p_clamped / (1.0 - p_clamped))
        p_cal = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit / vlm_temp))))

        dist = np.where(
            times < v.start_s,
            v.start_s - times,
            np.where(times > v.end_s, times - v.end_s, 0.0),
        )
        if decay_tau_s <= 0.0:
            m = (dist == 0.0).astype(np.float64)
        else:
            tau_eff = (
                min(decay_tau_s, max(1.0, 0.5 * max(0.0, float(v.end_s) - float(v.start_s))))
                if adaptive_decay
                else decay_tau_s
            )
            m = np.exp(-dist / tau_eff)
        take = (m > best_m + 1e-9) | ((np.abs(m - best_m) <= 1e-9) & (p_cal > best_p))
        best_p = np.where(take, p_cal, best_p)
        best_m = np.where(take, m, best_m)

    if vlm_weight_down is None and contrast_gate_margin is None:
        eff_w = vlm_weight * best_m
    else:
        w_up = vlm_weight * best_m
        atten = np.ones(base.size, dtype=np.float64)
        if vlm_weight_down is not None:
            atten = atten * np.where(
                base >= high_conf_floor,
                np.clip((1.0 - base) / max(1.0 - high_conf_floor, 1e-6), 0.0, 1.0),
                1.0,
            )
        if contrast_gate_margin is not None:
            med = float(np.median(base))
            contrast = np.clip(base - med, 0.0, 1.0)
            c_atten = np.where(
                contrast >= contrast_gate_margin,
                np.clip(
                    1.0 - (contrast - contrast_gate_margin) / max(1.0 - contrast_gate_margin, 1e-6),
                    0.0,
                    1.0,
                ),
                1.0,
            )
            atten = atten * c_atten
        w_down = w_down_val * best_m * atten
        eff_w = np.where(best_p >= base, w_up, w_down)
    return (1.0 - eff_w) * base + eff_w * best_p


def tune_three_way_weights(
    s_temp_pv: Sequence[np.ndarray],
    s_rag_pv: Sequence[np.ndarray],
    s_vlm_pv: Sequence[np.ndarray],
    labels_pv: Sequence[np.ndarray],
    step: float = 0.1,
    rag_temp: float = 0.1,
) -> tuple[tuple[float, float, float], float]:
    """Grid-search simplex weights (w1, w2, w3) on val_tune ONLY to maximize micro frame AUC."""
    if not (len(s_temp_pv) == len(s_rag_pv) == len(s_vlm_pv) == len(labels_pv)):
        raise ValueError("All score/label video lists must have the same length")
    if step <= 0 or step > 1.0:
        raise ValueError("step must be in (0, 1]")

    n_steps = int(round(1.0 / step))
    best_w = (1.0, 0.0, 0.0)
    best_auc = -1.0

    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            w1, w2, w3 = round(i * step, 4), round(j * step, 4), round(k * step, 4)
            if w1 + w2 + w3 <= 0:
                continue
            fused_pv = [
                fuse_three_way(st, sr, sv, w1=w1, w2=w2, w3=w3, rag_temp=rag_temp)
                for st, sr, sv in zip(s_temp_pv, s_rag_pv, s_vlm_pv)
            ]
            auc = fast_frame_level_auc(fused_pv, labels_pv)
            if not math.isnan(auc) and auc > best_auc:
                best_auc = auc
                best_w = (w1, w2, w3)
    return best_w, float(best_auc)


class Qwen3SoftVerifier:
    """Continuous soft-logit Qwen3-VL-8B verifier grounded with GraphRAG context."""

    SYSTEM_SOFT = (
        "You are a precision CCTV surveillance anomaly verifier. "
        "Carefully inspect the sequence of frames and the GraphRAG historical context. "
        "Check the CONFUSED_WITH false-alarm differentiators before deciding. "
        "Answer with a single word: Yes if a real security/safety anomaly is occurring, or No if normal."
    )
    SYSTEM_SOFT_SUBTLE = (
        "You are a precision CCTV surveillance anomaly verifier specializing in subtle and low-light incidents. "
        "Carefully inspect the sequence of frames and the GraphRAG historical context, paying close attention to "
        "subtle retail merchandise concealment into bags or clothing, low-light forced entry or door/lock tampering, "
        "coercive counter confrontation, and sudden vehicle collisions, swerves, or pedestrian impacts. "
        "Check the CONFUSED_WITH false-alarm differentiators before deciding. "
        "Answer with a single word: Yes if a real security/safety anomaly is occurring, or No if normal."
    )
    SYSTEM_SOFT_SUBTLE_V2 = (
        "You are a precision CCTV surveillance anomaly verifier specializing in subtle, low-light, and burst incidents. "
        "Carefully inspect the sequence of frames and the GraphRAG historical context, paying close attention to "
        "subtle retail merchandise concealment into bags or clothing, low-light forced entry, perimeter/door/lock tampering, "
        "or flashlight-lit after-hours intrusion, small or distant flames, ignition, or rising smoke plumes (arson/fire), "
        "coercive counter confrontation, and sudden brief vehicle collisions, swerves, or pedestrian impacts. "
        "Check the CONFUSED_WITH false-alarm differentiators before deciding. "
        "Answer with a single word: Yes if a real security/safety anomaly is occurring, or No if normal."
    )
    SYSTEM_SOFT_GENERAL = (
        "You are a precision video violence and anomaly verifier. "
        "Carefully inspect the sequence of video frames and the GraphRAG historical context. "
        "Check the CONFUSED_WITH false-alarm differentiators before deciding. "
        "Answer with a single word: Yes if a real violent or anomalous incident is occurring, or No if normal."
    )
    SYSTEM_SOFT_VERA = (
        "You are a precision CCTV visual-cue verifier. "
        "Inspect the frames carefully for the ONE specific visual check asked below. "
        "Do not default to No on dark or subtle footage if the specific cue is visible. "
        "Answer with a single word: Yes or No."
    )
    SYSTEM_EXPLAIN = (
        "You are a surveillance incident analyst. Return ONLY a valid JSON object with keys: "
        "event_type (string), caption (1-2 factual sentences), matched_past_events (list of IDs), "
        "visual_cues_confirmed (list of strings), handling_plan (list of actionable steps), "
        "and optional esoac (object or null)."
    )

    def __init__(
        self,
        model_id: str = DEFAULT_QWEN3_MODEL_ID,
        device: str | None = None,
        quantization: str = "bf16",
        logit_runner: LogitRunner | None = None,
        json_runner: JsonRunner | None = None,
        max_attempts: int = 2,
        prompt_domain: str = "cctv",
        vera_top_k_questions: int = 3,
        vera_agg: str = "max",
        vera_priors: dict[str, float] | None = None,
    ):
        if prompt_domain not in PROMPT_DOMAINS:
            raise ValueError(f"prompt_domain must be in {PROMPT_DOMAINS}, got {prompt_domain!r}")
        if int(vera_top_k_questions) < 1:
            raise ValueError(f"vera_top_k_questions must be >= 1, got {vera_top_k_questions}")
        if vera_agg not in VERA_AGG_MODES:
            raise ValueError(f"vera_agg must be in {VERA_AGG_MODES}, got {vera_agg!r}")
        self.model_id = model_id
        self.device = device
        self.quantization = quantization
        self._logit_runner = logit_runner
        self._json_runner = json_runner
        self.max_attempts = max(1, int(max_attempts))
        self.prompt_domain = prompt_domain
        self.vera_top_k_questions = int(vera_top_k_questions)
        self.vera_agg = vera_agg
        self.vera_priors: dict[str, float] = {}
        for k, v in (vera_priors or {}).items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite VERA prior for {k!r}: {v}")
            self.vera_priors[str(k)] = fv
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = torch.bfloat16 if self.quantization == "bf16" else torch.float16
        kwargs: dict[str, Any] = {"device_map": self.device or "auto"}
        if self.quantization == "8bit":
            kwargs["load_in_8bit"] = True
        else:
            kwargs["torch_dtype"] = dtype

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs)
        self._model.eval()

    def _run_logits_real(self, system: str, user: str, frames: Sequence[Any]) -> tuple[float, float]:
        import torch

        self._ensure_loaded()
        assert self._model is not None and self._processor is not None
        content = [{"type": "image", "image": f} for f in frames]
        content.append({"type": "text", "text": user})
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[prompt], images=list(frames), return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model(**inputs)
            next_logits = out.logits[0, -1, :]
        tok = self._processor.tokenizer
        yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        no_id = tok.encode("No", add_special_tokens=False)[0]
        return float(next_logits[yes_id].item()), float(next_logits[no_id].item())

    def _run_json_real(self, system: str, user: str, frames: Sequence[Any]) -> str:
        import torch

        self._ensure_loaded()
        assert self._model is not None and self._processor is not None
        content = [{"type": "image", "image": f} for f in frames]
        content.append({"type": "text", "text": user})
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]
        prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[prompt], images=list(frames), return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            gen = self._model.generate(**inputs, max_new_tokens=256, do_sample=False)
        trimmed = gen[0, inputs["input_ids"].shape[1]:]
        return str(self._processor.decode(trimmed, skip_special_tokens=True))

    BASELINE_NOTICE = (
        "Note: Image 1 is the normal baseline view of this same camera; Images 2..N are the chronological "
        "candidate event (side-by-side full frame + zoomed active-motion ROI if composited). "
        "Judge whether a real anomalous change occurs relative to Image 1.\n\n"
    )

    def score_clip_decomposed(
        self,
        frames: Sequence[Any],
        context_packet: GraphRAGContextPacket | None = None,
        top_k: int | None = None,
        agg: str | None = None,
        has_baseline_frame: bool = False,
    ) -> float:
        """VERA-style decomposed guiding-question verification conditioned on 2-Hop GraphRAG."""
        if not frames:
            raise ValueError("frames must be non-empty")
        k = self.vera_top_k_questions if top_k is None else int(top_k)
        agg_mode = self.vera_agg if agg is None else agg
        if k < 1:
            raise ValueError(f"top_k must be >= 1, got {k}")
        if agg_mode not in VERA_AGG_MODES:
            raise ValueError(f"agg must be in {VERA_AGG_MODES}, got {agg_mode!r}")

        items = _build_graphrag_guiding_items(context_packet, top_k=k)
        ctx = context_packet.to_prompt_text() if context_packet is not None else "No prior context."
        prefix = self.BASELINE_NOTICE if has_baseline_frame else ""
        runner = self._logit_runner or self._run_logits_real
        probs: list[float] = []
        for key, q in items:
            user = f"{prefix}{ctx}\n\nFocused Visual Check: {q}\nReply with a single word: Yes or No."
            ly, ln = runner(self.SYSTEM_SOFT_VERA, user, frames)
            prior_offset = float(self.vera_priors.get(key, 0.0))
            probs.append(yes_no_probability(float(ly) - prior_offset, float(ln)))

        if agg_mode == "noisy_or":
            return float(1.0 - math.prod(1.0 - p for p in probs))
        return float(max(probs))

    def score_clip(
        self,
        frames: Sequence[Any],
        context_packet: GraphRAGContextPacket | None = None,
        has_baseline_frame: bool = False,
    ) -> float:
        """Compute continuous p_VLM in [0, 1] from first-token Yes/No logits."""
        if not frames:
            raise ValueError("frames must be non-empty")
        if self.prompt_domain == "vera_decomposed":
            return self.score_clip_decomposed(
                frames, context_packet=context_packet, has_baseline_frame=has_baseline_frame
            )
        ctx = context_packet.to_prompt_text() if context_packet is not None else "No prior context."
        prefix = self.BASELINE_NOTICE if has_baseline_frame else ""
        if self.prompt_domain == "general":
            sys_prompt = self.SYSTEM_SOFT_GENERAL
            user = f"{prefix}{ctx}\n\nQuestion: Is a real violent or anomalous incident occurring in these video frames? Reply Yes or No."
        elif self.prompt_domain == "cctv_subtle":
            sys_prompt = self.SYSTEM_SOFT_SUBTLE
            user = (
                f"{prefix}{ctx}\n\nQuestion: Is a real security or safety anomaly occurring in these CCTV frames "
                "(including subtle item concealment, low-light forced entry, or sudden vehicle collision/impact)? "
                "Reply Yes or No."
            )
        elif self.prompt_domain == "cctv_subtle_v2":
            sys_prompt = self.SYSTEM_SOFT_SUBTLE_V2
            user = (
                f"{prefix}{ctx}\n\nQuestion: Is a real security or safety anomaly occurring in these CCTV frames "
                "(including subtle item concealment, low-light forced entry/intrusion, small or distant flames/smoke/arson, "
                "or sudden brief vehicle collision/impact)? "
                "Reply Yes or No."
            )
        else:
            sys_prompt = self.SYSTEM_SOFT
            user = f"{prefix}{ctx}\n\nQuestion: Is a real security or safety anomaly occurring in these CCTV frames? Reply Yes or No."
        runner = self._logit_runner or self._run_logits_real
        logit_yes, logit_no = runner(sys_prompt, user, frames)
        return yes_no_probability(logit_yes, logit_no)

    def score_clip_with_prompt(
        self,
        frames: Sequence[Any],
        system_prompt: str,
        user_prompt: str,
    ) -> float:
        """Compute continuous p_VLM in [0, 1] using explicit custom system/user prompts (e.g. train_kb teacher)."""
        if not frames:
            raise ValueError("frames must be non-empty")
        runner = self._logit_runner or self._run_logits_real
        logit_yes, logit_no = runner(system_prompt, user_prompt, frames)
        return yes_no_probability(logit_yes, logit_no)

    def explain_alert(
        self,
        frames: Sequence[Any],
        p_vlm: float,
        context_packet: GraphRAGContextPacket | None = None,
    ) -> StructuredAlertExplanation:
        """Generate structured JSON explanation for a confirmed alert (retries once with nudge)."""
        if not frames:
            raise ValueError("frames must be non-empty")
        ctx = context_packet.to_prompt_text() if context_packet is not None else "No prior context."
        base_user = (
            f"{ctx}\n\nProvide a concise structured incident report in JSON matching the required schema."
        )
        runner = self._json_runner or self._run_json_real
        last_err: Exception | None = None
        for attempt in range(self.max_attempts):
            user = base_user if attempt == 0 else base_user + "\nReply with valid JSON ONLY, no markdown prose."
            raw = runner(self.SYSTEM_EXPLAIN, user, frames)
            try:
                return parse_structured_explanation(raw, p_vlm=p_vlm)
            except ValueError as e:
                last_err = e
        raise RuntimeError(f"Failed to parse structured VLM JSON after {self.max_attempts} attempts: {last_err}")
