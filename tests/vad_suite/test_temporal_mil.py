# -*- coding: utf-8 -*-
"""Unit tests for TemporalMILModel and mil_bce_loss (CPU, no GPU/downloads)."""
from __future__ import annotations

import torch

from vad.models.temporal_mil import (
    TemporalMILModel,
    mil_align_text_loss,
    mil_bce_loss,
    multiscale_mil_bce_loss,
)


def test_temporal_mil_forward_and_loss_shapes():
    model = TemporalMILModel(in_dim=64, hidden_dim=32, num_layers=1, num_heads=4, dropout=0.1)
    x = torch.randn(2, 16, 64)
    x = torch.nn.functional.normalize(x, p=2, dim=-1)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 10:] = False

    logits, aligned = model(x, mask=mask)
    assert logits.shape == (2, 16)
    assert aligned.shape == (2, 16, 64)
    # Aligned embeddings must be L2-normalized
    norms = torch.linalg.norm(aligned, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    labels = torch.tensor([0.0, 1.0])
    loss = mil_bce_loss(logits, labels, mask=mask)
    assert torch.isfinite(loss)
    ms_loss = multiscale_mil_bce_loss(logits, labels, mask=mask)
    assert torch.isfinite(ms_loss)
    text_embs = torch.nn.functional.normalize(torch.randn(14, 64), p=2, dim=-1)
    align_loss = mil_align_text_loss(logits, aligned, torch.tensor([0, 3]), text_embs, mask=mask)
    assert torch.isfinite(align_loss)
    (ms_loss + 0.2 * align_loss).backward()
    assert model.a_gate.grad is not None and model.c_head[1].weight.grad is not None
