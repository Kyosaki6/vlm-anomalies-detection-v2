# -*- coding: utf-8 -*-
"""Train Lightweight Temporal MIL Head (Phase 2.1) on cached SigLIP 2 embeddings.

Usage:
    python scripts/train_temporal_mil.py \
        --model google/siglip2-so400m-patch14-384 --fps 2 \
        --train-manifest manifests/ucf_train_kb.csv \
        --val-manifest manifests/ucf_val_tune.csv \
        --out checkpoints/temporal_mil_so400m.pt
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vad.embed.cache import DEFAULT_CACHE_DIR, has_cached, load_embeddings  # noqa: E402
from vad.eval.metrics import roc_auc  # noqa: E402
from vad.models.temporal_mil import TemporalMILModel, mil_bce_loss  # noqa: E402


def _is_normal_video(video_id: str, path: str) -> bool:
    return "Normal" in video_id or "Normal" in Path(path).parts


def _scene_debias(embs: np.ndarray, beta: float) -> np.ndarray:
    if beta <= 0.0 or len(embs) == 0:
        return embs
    med = np.median(embs, axis=0, keepdims=True)
    out = embs - beta * med
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(norms, 1e-8)


class CachedVideoDataset(Dataset):
    """Loads cached fp16 embeddings for a manifest, sampling up to max_len snippets."""

    def __init__(
        self,
        manifest_path: Path,
        model_id: str,
        fps: float,
        cache_dir: Path,
        max_len: int = 256,
        debias_beta: float = 0.0,
        training: bool = True,
    ):
        self.model_id = model_id
        self.fps = fps
        self.cache_dir = cache_dir
        self.max_len = max_len
        self.debias_beta = debias_beta
        self.training = training
        self.items: list[tuple[str, float]] = []

        with open(manifest_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                vid = row["video_id"]
                if has_cached(model_id, vid, fps, cache_dir):
                    label = 0.0 if _is_normal_video(vid, row["path"]) else 1.0
                    self.items.append((vid, label))

        if not self.items:
            raise RuntimeError(
                f"No cached embeddings found for manifest={manifest_path}, model={model_id}, fps={fps}"
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, float, str]:
        vid, label = self.items[idx]
        embs = load_embeddings(self.model_id, vid, self.fps, self.cache_dir).astype(np.float32)
        if self.debias_beta > 0.0:
            embs = _scene_debias(embs, self.debias_beta)

        n = len(embs)
        if n > self.max_len:
            if self.training:
                # Uniformly stratified random crop across segments (standard MIL sampling)
                bins = np.linspace(0, n, self.max_len + 1, dtype=int)
                sel = [
                    np.random.randint(bins[i], max(bins[i] + 1, bins[i + 1]))
                    for i in range(self.max_len)
                ]
                embs = embs[sel]
            else:
                sel = np.linspace(0, n - 1, self.max_len, dtype=int)
                embs = embs[sel]

        return torch.from_numpy(embs), label, vid


def collate_padded(batch):
    seqs, labels, vids = zip(*batch)
    max_t = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    x = torch.zeros(len(seqs), max_t, dim, dtype=torch.float32)
    mask = torch.zeros(len(seqs), max_t, dtype=torch.bool)
    for i, s in enumerate(seqs):
        t = s.shape[0]
        x[i, :t] = s
        mask[i, :t] = True
    return x, mask, torch.tensor(labels, dtype=torch.float32), list(vids)


@torch.no_grad()
def eval_video_auc(model: TemporalMILModel, loader: DataLoader, device: torch.device, top_k_frac: float) -> float:
    model.eval()
    scores, labels = [], []
    for x, mask, y, _ in loader:
        x, mask = x.to(device), mask.to(device)
        logits, _ = model(x, mask=mask)
        probs = torch.sigmoid(logits)
        for i in range(x.shape[0]):
            pi = probs[i, mask[i]]
            k = max(1, int(round(pi.numel() * top_k_frac)))
            topk_mean = torch.topk(pi, k=k).values.mean().item()
            scores.append(topk_mean)
            labels.append(float(y[i].item()))
    return float(roc_auc(scores, [y > 0.5 for y in labels]))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    p.add_argument("--train-manifest", default="manifests/ucf_train_kb.csv")
    p.add_argument("--val-manifest", default="manifests/ucf_val_tune.csv")
    p.add_argument("--out", default="checkpoints/temporal_mil_so400m.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--top-k-frac", type=float, default=0.125)
    p.add_argument("--debias-beta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = CachedVideoDataset(
        Path(args.train_manifest), args.model, args.fps, Path(args.cache_dir),
        max_len=args.max_len, debias_beta=args.debias_beta, training=True,
    )
    val_ds = CachedVideoDataset(
        Path(args.val_manifest), args.model, args.fps, Path(args.cache_dir),
        max_len=args.max_len, debias_beta=args.debias_beta, training=False,
    )
    in_dim = train_ds[0][0].shape[1]
    print(f"Loaded train_kb={len(train_ds)}, val_tune={len(val_ds)}, dim={in_dim}, device={device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_padded)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_padded)

    model = TemporalMILModel(in_dim=in_dim, hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TemporalMILModel params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_auc = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for x, mask, y, _ in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(x, mask=mask)
            loss = mil_bce_loss(logits, y, mask=mask, top_k_frac=args.top_k_frac)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        sched.step()

        val_auc = eval_video_auc(model, val_loader, device, args.top_k_frac)
        marker = ""
        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {
                        "in_dim": in_dim,
                        "hidden_dim": args.hidden_dim,
                        "dropout": args.dropout,
                        "model_id": args.model,
                        "fps": args.fps,
                        "debias_beta": args.debias_beta,
                        "top_k_frac": args.top_k_frac,
                    },
                    "best_val_video_auc": best_auc,
                    "epoch": epoch,
                },
                out_path,
            )
            marker = " *best*"
        print(
            f"epoch {epoch:02d}/{args.epochs} | loss={total_loss / max(steps, 1):.4f} | "
            f"val_video_auc={val_auc:.4f} | elapsed={time.time() - t0:.1f}s{marker}",
            flush=True,
        )

    print(f"Done. Best val_tune video AUC = {best_auc:.4f} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
