# -*- coding: utf-8 -*-
"""Caption mined RAG key-snippets with Qwen3-VL-8B (EN+VI) & build abnormal_txt.faiss (Phase 2.3).

Usage:
    python scripts/caption_rag_kb.py \
        --rag-dir index/rag_so400m \
        --train-kb manifests/ucf_train_kb.csv \
        --vlm-model Qwen/Qwen3-VL-8B-Instruct \
        --embed-model google/siglip2-so400m-patch14-384

Resumable: records that already have non-empty `caption_en` are skipped during VLM captioning.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.rag.store import MultimodalRAGStore, PastEventRecord, l2_normalize  # noqa: E402
from vad.verify.qwen3_soft import DEFAULT_QWEN3_MODEL_ID  # noqa: E402

CaptionRunner = Callable[[str, Sequence[Any]], str]
FrameLoader = Callable[[str, float, float, int], list[Any]]
TextEmbedder = Callable[[list[str]], np.ndarray]

CAPTION_SYSTEM = (
    "You are a factual CCTV surveillance captioner. Describe the security or safety anomaly "
    "in these frames in 1-2 concise factual English sentences. "
    "Return ONLY valid JSON: {\"caption_en\": \"...\"}."
)
CAPTION_SYSTEM_GENERAL = (
    "You are a factual video incident captioner. Describe the violent or anomalous event "
    "in these video frames in 1-2 concise factual English sentences. "
    "Return ONLY valid JSON: {\"caption_en\": \"...\"}."
)


def resolve_caption_system_prompt(domain: str | None, default_domain: str = "cctv") -> str:
    """Resolve the system prompt for a single caption call ('cctv' vs 'general')."""
    eff = default_domain if domain is None else domain
    if eff not in ("cctv", "general"):
        raise ValueError(f"Invalid caption prompt domain {eff!r}; expected 'cctv' or 'general'")
    return CAPTION_SYSTEM_GENERAL if eff == "general" else CAPTION_SYSTEM


def parse_english_caption(raw: str) -> str:
    """Parse {"caption_en": ...} from VLM output."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in caption output: {raw[:80]!r}")
    data = json.loads(match.group(0))
    en = str(data.get("caption_en", "")).strip()
    if not en:
        raise ValueError("Missing non-empty 'caption_en' in VLM caption JSON")
    return en


def _default_frame_loader(video_path: str, t_start: float, t_end: float, n_frames: int = 6) -> list[Any]:
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    f0 = max(0, int(round(t_start * fps)))
    f1 = min(max(f0, total - 1), int(round(t_end * fps))) if total > 0 else f0
    idxs = np.linspace(f0, f1, max(1, n_frames), dtype=int)
    frames: list[Any] = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {video_path} [{t_start}s..{t_end}s]")
    return frames


def _make_qwen3_caption_runner(model_id: str, quantization: str = "bf16", prompt_domain: str = "cctv") -> CaptionRunner:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.bfloat16 if quantization == "bf16" else torch.float16
    kwargs: dict[str, Any] = {"device_map": "auto"}
    if quantization == "8bit":
        kwargs["load_in_8bit"] = True
    else:
        kwargs["torch_dtype"] = dtype

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()

    def _run(class_label: str, frames: Sequence[Any], domain: str | None = None) -> str:
        eff_sys = resolve_caption_system_prompt(domain, default_domain=prompt_domain)
        content = [{"type": "image", "image": f} for f in frames]
        content.append({
            "type": "text",
            "text": f"Event category hint: {class_label}. Describe what happens in 1-2 factual English sentences (JSON).",
        })
        messages = [
            {"role": "system", "content": eff_sys},
            {"role": "user", "content": content},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=list(frames), return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        trimmed = gen[0, inputs["input_ids"].shape[1]:]
        raw = str(processor.decode(trimmed, skip_special_tokens=True))
        return parse_english_caption(raw)

    return _run


def caption_and_index_rag_kb(
    rag_dir: str | Path,
    train_kb_manifest: str | Path,
    vlm_model_id: str = DEFAULT_QWEN3_MODEL_ID,
    embed_model_id: str = "google/siglip2-so400m-patch14-384",
    quantization: str = "bf16",
    n_frames: int = 6,
    caption_runner: CaptionRunner | None = None,
    frame_loader: FrameLoader | None = None,
    text_embedder: TextEmbedder | None = None,
    device: str | None = None,
    save_every: int = 50,
    prompt_domain: str = "auto",
) -> MultimodalRAGStore:
    """Caption mined anomaly key-snippets in EN+VI and build abnormal_txt.faiss."""
    if prompt_domain not in ("cctv", "general", "auto"):
        raise ValueError(f"Invalid prompt_domain {prompt_domain!r}; expected 'cctv', 'general', or 'auto'")
    t0 = time.time()
    store = MultimodalRAGStore.load(rag_dir)

    video_paths: dict[str, str] = {}
    for mp in (Path(s.strip()) for s in str(train_kb_manifest).split(",") if s.strip()):
        with open(mp, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                video_paths[row["video_id"]] = row["path"]

    loader = frame_loader or _default_frame_loader
    runner: Any = caption_runner
    n_captioned = 0
    n_reused = 0
    updated_records: list[PastEventRecord] = list(store.records)

    for i, rec in enumerate(updated_records):
        if rec.caption_en.strip():
            n_reused += 1
            continue
        vpath = video_paths.get(rec.video_id)
        if not vpath:
            raise FileNotFoundError(f"Video path for {rec.video_id!r} not found in {train_kb_manifest}")
        dom = ("general" if rec.source == "xd_train_kb" else "cctv") if prompt_domain == "auto" else prompt_domain
        if runner is None:
            runner = _make_qwen3_caption_runner(vlm_model_id, quantization=quantization, prompt_domain=dom)
        frames = loader(vpath, rec.t_start, rec.t_end, n_frames)
        if caption_runner is not None:
            cap_en = runner(rec.class_label, frames)
        else:
            cap_en = runner(rec.class_label, frames, domain=dom)
        updated_records[i] = replace(rec, caption_en=cap_en, caption_vi="")
        n_captioned += 1
        if save_every > 0 and n_captioned % save_every == 0:
            store.records = updated_records
            store.save(rag_dir)

    store.records = updated_records

    texts = [f"{r.class_label}: {r.caption_en}" for r in store.records]
    if text_embedder is None:
        from vad.embed.siglip import SigLIPEmbedder

        emb_model = SigLIPEmbedder(model_id=embed_model_id, device=device)
        txt_embs = np.asarray(emb_model.embed_texts(texts), dtype=np.float32)
    else:
        txt_embs = np.asarray(text_embedder(texts), dtype=np.float32)

    txt_embs = l2_normalize(txt_embs)
    if txt_embs.shape != (len(store.records), store.dim):
        raise ValueError(f"Text embeddings shape {txt_embs.shape} != expected ({len(store.records)}, {store.dim})")

    idx_txt = faiss.IndexFlatIP(store.dim)
    idx_txt.add(txt_embs)
    store.abnormal_txt = idx_txt
    store.save(rag_dir)
    print(
        f"Captioned RAG KB in {time.time() - t0:.1f}s -> {rag_dir} | "
        f"newly_captioned={n_captioned}, reused={n_reused}, abnormal_txt.ntotal={idx_txt.ntotal}"
    )
    return store


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rag-dir", default="index/rag_so400m")
    p.add_argument("--train-kb", default="manifests/ucf_train_kb.csv")
    p.add_argument("--vlm-model", default=DEFAULT_QWEN3_MODEL_ID)
    p.add_argument("--embed-model", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--quantization", default="bf16", choices=["bf16", "8bit", "fp16"])
    p.add_argument("--n-frames", type=int, default=6)
    p.add_argument("--device", default=None)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--prompt-domain", default="auto", choices=["cctv", "general", "auto"])
    args = p.parse_args(argv)

    caption_and_index_rag_kb(
        rag_dir=args.rag_dir,
        train_kb_manifest=args.train_kb,
        vlm_model_id=args.vlm_model,
        embed_model_id=args.embed_model,
        quantization=args.quantization,
        n_frames=args.n_frames,
        device=args.device,
        save_every=args.save_every,
        prompt_domain=args.prompt_domain,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
