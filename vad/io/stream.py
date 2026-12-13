# -*- coding: utf-8 -*-
"""Live Stream & Single-Image Inference Mode with Online Ring Buffer (Phase 5.2).

Maintains a fixed-length sliding ring buffer of frame embeddings with online running-median
scene debiasing (beta=0.5), real-time TemporalMIL + FAISS RAG scoring, and threshold-gated
GraphRAG + Qwen3-VL soft verification with per-camera cooldown.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vad.graph.graphrag import ESOACInput, GraphRAGContextPacket, SurveillanceGraphRAG
from vad.models.temporal_mil import TemporalMILModel
from vad.rag.store import MultimodalRAGStore, fuse_temp_rag, l2_normalize
from vad.verify.qwen3_soft import Qwen3SoftVerifier, StructuredAlertExplanation


@dataclass(frozen=True)
class StreamTickResult:
    """Output emitted for each incoming live stream frame or snapshot."""

    timestamp_s: float
    s_temp: float
    s_rag: float | None
    s_fused: float
    triggered_vlm: bool
    p_vlm: float | None = None
    context_packet: GraphRAGContextPacket | None = None
    explanation: StructuredAlertExplanation | None = None


class OnlineRingBuffer:
    """Sliding ring buffer storing recent frame embeddings and optional raw frames."""

    def __init__(self, max_len: int = 128, dim: int | None = None):
        if max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}")
        self.max_len = int(max_len)
        self.dim = dim
        self._embs: deque[np.ndarray] = deque(maxlen=self.max_len)
        self._frames: deque[Any] = deque(maxlen=self.max_len)
        self._timestamps: deque[float] = deque(maxlen=self.max_len)

    def __len__(self) -> int:
        return len(self._embs)

    def push(self, timestamp_s: float, embedding: np.ndarray, frame: Any = None) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.size == 0 or not np.isfinite(vec).all():
            raise ValueError("Embedding must be non-empty and finite")
        if self.dim is None:
            self.dim = int(vec.size)
        elif vec.size != self.dim:
            raise ValueError(f"Embedding dim {vec.size} != buffer dim {self.dim}")
        self._embs.append(vec)
        self._frames.append(frame)
        self._timestamps.append(float(timestamp_s))

    def debiased_embeddings(self, beta: float = 0.5) -> np.ndarray:
        """Return (T, D) float32 array debiased with online running median across the buffer."""
        if not self._embs:
            raise RuntimeError("Ring buffer is empty")
        mat = np.stack(list(self._embs), axis=0).astype(np.float32)
        if beta > 0.0 and len(mat) >= 2:
            med = np.median(mat, axis=0, keepdims=True)
            mat = mat - float(beta) * med
        return l2_normalize(mat)

    def recent_frames(self, n_frames: int = 12) -> list[Any]:
        """Return up to `n_frames` most recent non-None frames for VLM verification."""
        frames = [f for f in self._frames if f is not None]
        if len(frames) <= n_frames:
            return frames
        idx = np.linspace(0, len(frames) - 1, n_frames, dtype=int)
        return [frames[i] for i in idx]


class LiveStreamEngine:
    """Real-time SigLIP 2 + TemporalMIL + FAISS RAG engine with threshold-gated Qwen3-VL + GraphRAG."""

    def __init__(
        self,
        mil_model: TemporalMILModel,
        embedder: Any | None = None,
        rag_store: MultimodalRAGStore | None = None,
        graphrag: SurveillanceGraphRAG | None = None,
        vlm_verifier: Qwen3SoftVerifier | None = None,
        buffer_len: int = 128,
        debias_beta: float = 0.5,
        trigger_threshold: float = 0.5,
        cooldown_s: float = 10.0,
        rag_alpha: float = 1.0,
        w_temp: float = 0.7,
        w_rag: float = 0.3,
        vlm_frames: int = 12,
        zone: str = "default",
        hour: int | None = None,
        device: str | torch.device = "cpu",
    ):
        self.mil_model = mil_model
        self.mil_model.eval()
        self.embedder = embedder
        self.rag_store = rag_store
        self.graphrag = graphrag
        self.vlm_verifier = vlm_verifier
        self.buffer = OnlineRingBuffer(max_len=buffer_len, dim=mil_model.in_dim)
        self.debias_beta = float(debias_beta)
        self.trigger_threshold = float(trigger_threshold)
        self.cooldown_s = float(cooldown_s)
        self.rag_alpha = float(rag_alpha)
        self.w_temp = float(w_temp)
        self.w_rag = float(w_rag)
        self.vlm_frames = int(vlm_frames)
        self.zone = zone
        self.hour = hour
        self.device = torch.device(device)
        self._last_vlm_ts: float | None = None

    @torch.no_grad()
    def process_frame(
        self,
        timestamp_s: float,
        frame: Any = None,
        embedding: np.ndarray | None = None,
        esoac_input: ESOACInput | None = None,
    ) -> StreamTickResult:
        """Process one incoming live frame (or precomputed embedding) and emit StreamTickResult."""
        if embedding is None:
            if self.embedder is None or frame is None:
                raise ValueError("Must provide either `embedding` or both `embedder` and `frame`")
            emb = np.asarray(self.embedder.embed_images([frame])[0], dtype=np.float32)
        else:
            emb = np.asarray(embedding, dtype=np.float32)

        self.buffer.push(timestamp_s=timestamp_s, embedding=emb, frame=frame)
        seq = self.buffer.debiased_embeddings(beta=self.debias_beta)

        x = torch.from_numpy(seq).unsqueeze(0).to(self.device)
        dom_ids = (
            torch.zeros(1, dtype=torch.long, device=self.device)
            if getattr(self.mil_model, "num_domains", 0) > 0
            else None
        )
        logits, aligned = self.mil_model(x, domain_ids=dom_ids) if dom_ids is not None else self.mil_model(x)
        s_temp = float(torch.sigmoid(logits[0, -1]).item())
        q_t = aligned[0, -1].cpu().numpy().astype(np.float32)

        s_rag: float | None = None
        s_fused = s_temp
        if self.rag_store is not None and self.rag_store.abnormal_vis.ntotal > 0 and self.rag_store.normal_vis.ntotal > 0:
            s_rag = float(self.rag_store.score_contrastive(q_t[None, :], k=5, alpha=self.rag_alpha)[0])
            s_fused = float(fuse_temp_rag(np.array([s_temp]), np.array([s_rag]), w1=self.w_temp, w2=self.w_rag)[0])

        cooldown_ok = (self._last_vlm_ts is None) or ((timestamp_s - self._last_vlm_ts) >= self.cooldown_s)
        triggered = (s_fused >= self.trigger_threshold) and cooldown_ok

        p_vlm: float | None = None
        packet: GraphRAGContextPacket | None = None
        explanation: StructuredAlertExplanation | None = None

        if triggered:
            self._last_vlm_ts = float(timestamp_s)
            matches = self.rag_store.retrieve_precedents(q_t, top_k=5) if self.rag_store is not None else []
            if self.graphrag is not None:
                packet = self.graphrag.build_context_packet(
                    matches, zone=self.zone, hour=self.hour, esoac_input=esoac_input
                )
            if self.vlm_verifier is not None:
                clip_frames = self.buffer.recent_frames(self.vlm_frames)
                if clip_frames:
                    p_vlm = self.vlm_verifier.score_clip(clip_frames, context_packet=packet)
                    if p_vlm >= self.trigger_threshold:
                        explanation = self.vlm_verifier.explain_alert(
                            clip_frames, p_vlm=p_vlm, context_packet=packet
                        )

        return StreamTickResult(
            timestamp_s=float(timestamp_s),
            s_temp=s_temp,
            s_rag=s_rag,
            s_fused=s_fused,
            triggered_vlm=triggered,
            p_vlm=p_vlm,
            context_packet=packet,
            explanation=explanation,
        )

    def score_single_image(
        self,
        image: Any,
        embedding: np.ndarray | None = None,
        esoac_input: ESOACInput | None = None,
    ) -> StreamTickResult:
        """Stateless single-image snapshot mode (e.g., Crowd / Luggage image inspection)."""
        temp_engine = LiveStreamEngine(
            mil_model=self.mil_model,
            embedder=self.embedder,
            rag_store=self.rag_store,
            graphrag=self.graphrag,
            vlm_verifier=self.vlm_verifier,
            buffer_len=1,
            debias_beta=0.0,
            trigger_threshold=self.trigger_threshold,
            cooldown_s=0.0,
            rag_alpha=self.rag_alpha,
            w_temp=self.w_temp,
            w_rag=self.w_rag,
            vlm_frames=1,
            zone=self.zone,
            hour=self.hour,
            device=self.device,
        )
        return temp_engine.process_frame(timestamp_s=0.0, frame=image, embedding=embedding, esoac_input=esoac_input)
