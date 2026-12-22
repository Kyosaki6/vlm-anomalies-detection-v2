# -*- coding: utf-8 -*-
"""Unit tests for TemporalMILModel and mil_bce_loss (CPU, no GPU/downloads)."""
from __future__ import annotations

import numpy as np
import pytest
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


def test_temporal_mil_motion_delta_and_single_frame():
    torch.manual_seed(0)
    model = TemporalMILModel(
        in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0, use_motion_delta=True
    ).eval()
    # T=1 edge case: delta must be zero without indexing crash or NaN
    x1 = torch.randn(2, 1, 32)
    logits1, aligned1 = model(x1)
    assert logits1.shape == (2, 1)
    assert aligned1.shape == (2, 1, 32)
    assert torch.isfinite(logits1).all() and torch.isfinite(aligned1).all()

    # T=8 sequence: changing motion delta must change logits
    x_static = x1.repeat(1, 8, 1)
    x_moving = torch.randn(2, 8, 32)
    l_static, _ = model(x_static)
    l_moving, _ = model(x_moving)
    assert not torch.allclose(l_static, l_moving)


def test_temporal_mil_domain_film_conditioning():
    torch.manual_seed(0)
    model = TemporalMILModel(
        in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0, num_domains=2
    ).eval()
    with torch.no_grad():
        model.domain_gamma.weight[1].fill_(0.5)
        model.domain_beta.weight[1].fill_(0.25)
    x = torch.randn(2, 6, 32)
    l0, _ = model(x, domain_ids=torch.tensor([0, 0]))
    l1, _ = model(x, domain_ids=torch.tensor([1, 1]))
    assert not torch.allclose(l0, l1)
    # Out-of-range domain_id raises ValueError
    with pytest.raises(ValueError):
        model(x, domain_ids=torch.tensor([2, 0]))
    with pytest.raises(ValueError):
        model(x, domain_ids=torch.tensor([-1, 0]))


def test_load_mil_checkpoint_legacy_and_domain_fallback(tmp_path):
    from scripts.eval_temporal_mil import load_mil_checkpoint, score_embeddings_mil

    legacy_model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    ckpt_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "state_dict": legacy_model.state_dict(),
            "config": {"in_dim": 16, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0},
        },
        ckpt_path,
    )
    loaded, _ = load_mil_checkpoint(ckpt_path, device="cpu")
    assert loaded.use_motion_delta is False
    assert loaded.num_domains == 0
    probs = score_embeddings_mil(loaded, np.ones((5, 16), dtype=np.float32), debias_beta=0.0)
    assert probs.shape == (5,)

    # Domain-conditioned model falls back unknown/out-of-range domain_id to 0 in score_embeddings_mil
    dom_model = TemporalMILModel(
        in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, use_motion_delta=True, num_domains=2
    ).eval()
    dom_probs_default = score_embeddings_mil(dom_model, np.ones((5, 16), dtype=np.float32), debias_beta=0.0, domain_id=0)
    dom_probs_fallback = score_embeddings_mil(dom_model, np.ones((5, 16), dtype=np.float32), debias_beta=0.0, domain_id=99)
    assert np.allclose(dom_probs_default, dom_probs_fallback)


def test_stream_engine_applies_domain_zero_on_film_model():
    from vad.io.stream import LiveStreamEngine

    torch.manual_seed(0)
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, num_domains=2).eval()
    with torch.no_grad():
        model.domain_gamma.weight[0].fill_(1.5)
        model.domain_beta.weight[0].fill_(2.0)

    emb = np.ones(16, dtype=np.float32) / 4.0  # L2-normalized to match buffer.debiased_embeddings
    engine = LiveStreamEngine(mil_model=model, debias_beta=0.0, device="cpu")
    tick = engine.process_frame(timestamp_s=0.0, embedding=emb)
    with torch.no_grad():
        x = torch.from_numpy(emb).view(1, 1, 16)
        logits_dom0, _ = model(x, domain_ids=torch.tensor([0]))
        expected = float(torch.sigmoid(logits_dom0[0, -1]).item())
    assert tick.s_temp == pytest.approx(expected, abs=1e-5)


def test_temporal_mil_bg_delta_masked_mean_and_gradients(tmp_path):
    from scripts.eval_temporal_mil import load_mil_checkpoint

    torch.manual_seed(0)
    model = TemporalMILModel(
        in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, use_bg_delta=True
    ).eval()
    assert model.use_bg_delta is True
    assert model.bg_proj is not None and model.bg_gate is not None

    # Valid sequence of length 8; compare unpadded vs padded with huge garbage values at indices 8..11.
    # Indices 0..5 are outside the 1-layer conv (dilation 2) border at index 7, so any difference
    # there would prove masked tokens leaked into the global video background mean `bg`.
    x_short = torch.randn(1, 8, 16)
    x_padded = torch.cat([x_short, torch.full((1, 4, 16), 100.0)], dim=1)
    mask_short = torch.ones(1, 8, dtype=torch.bool)
    mask_padded = torch.tensor([[True] * 8 + [False] * 4])

    l_short, _ = model(x_short, mask=mask_short)
    l_padded, _ = model(x_padded, mask=mask_padded)
    assert torch.allclose(l_short[:, :5], l_padded[:, :5], atol=1e-5)

    # Gradient flows to bg_proj and bg_gate
    model.train()
    logits, _ = model(x_short, mask=mask_short)
    logits.sum().backward()
    assert model.bg_gate.grad is not None and torch.isfinite(model.bg_gate.grad).all()
    assert model.bg_proj[0].weight.grad is not None

    # Legacy checkpoint without use_bg_delta loads cleanly with use_bg_delta=False
    legacy = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    p_leg = tmp_path / "legacy_nobg.pt"
    torch.save({"state_dict": legacy.state_dict(), "config": {"in_dim": 16, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0}}, p_leg)
    loaded_leg, _ = load_mil_checkpoint(p_leg, device="cpu")
    assert loaded_leg.use_bg_delta is False

    # v4 checkpoint with use_bg_delta=True loads cleanly with use_bg_delta=True
    p_v4 = tmp_path / "v4_bg.pt"
    torch.save({"state_dict": model.state_dict(), "config": {"in_dim": 16, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0, "use_bg_delta": True}}, p_v4)
    loaded_v4, _ = load_mil_checkpoint(p_v4, device="cpu")
    assert loaded_v4.use_bg_delta is True
