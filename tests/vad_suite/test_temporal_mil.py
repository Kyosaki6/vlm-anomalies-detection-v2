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


def test_temporal_mil_moe_head_and_checkpoint(tmp_path):
    from scripts.eval_temporal_mil import load_mil_checkpoint
    from vad.models.temporal_mil import moe_load_balance_loss

    torch.manual_seed(0)
    with pytest.raises(ValueError):
        TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, num_experts=0)

    model = TemporalMILModel(
        in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, num_experts=4
    )
    assert model.num_experts == 4
    assert model.c_head is None
    assert model.moe_router is not None
    assert model.moe_experts is not None and len(model.moe_experts) == 4

    x = torch.randn(2, 10, 16)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[1, 6:] = False

    logits, aligned = model(x, mask=mask)
    assert logits.shape == (2, 10)
    assert aligned.shape == (2, 10, 16)
    assert model._last_moe_gates is not None
    assert model._last_moe_gates.shape == (2, 10, 4)
    assert torch.allclose(model._last_moe_gates.sum(dim=-1), torch.ones(2, 10), atol=1e-5)

    loss = mil_bce_loss(logits, torch.tensor([0.0, 1.0]), mask=mask) + 0.05 * moe_load_balance_loss(
        model._last_moe_gates, mask=mask
    )
    loss.backward()
    assert model.moe_router.weight.grad is not None and torch.isfinite(model.moe_router.weight.grad).all()
    for exp in model.moe_experts:
        assert exp[1].weight.grad is not None and torch.isfinite(exp[1].weight.grad).all()

    # Legacy checkpoint (no num_experts in config) loads with num_experts=1
    legacy = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0)
    p_leg = tmp_path / "legacy_nomoe.pt"
    torch.save(
        {
            "state_dict": legacy.state_dict(),
            "config": {"in_dim": 16, "hidden_dim": 8, "num_layers": 1, "num_heads": 2, "dropout": 0.0},
        },
        p_leg,
    )
    loaded_leg, _ = load_mil_checkpoint(p_leg, device="cpu")
    assert loaded_leg.num_experts == 1

    # v5 MoE checkpoint loads with num_experts=4
    p_v5 = tmp_path / "v5_moe.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "in_dim": 16,
                "hidden_dim": 8,
                "num_layers": 1,
                "num_heads": 2,
                "dropout": 0.0,
                "num_experts": 4,
            },
        },
        p_v5,
    )
    loaded_v5, _ = load_mil_checkpoint(p_v5, device="cpu")
    assert loaded_v5.num_experts == 4


def test_moe_load_balance_loss_uniform_collapsed_and_masked():
    from vad.models.temporal_mil import moe_load_balance_loss

    # Uniform gates -> ~1.0
    uniform = torch.full((2, 8, 4), 0.25)
    assert float(moe_load_balance_loss(uniform).item()) == pytest.approx(1.0, abs=1e-5)

    # Collapsed to expert 0 -> ~E (4.0)
    collapsed = torch.zeros(2, 8, 4)
    collapsed[..., 0] = 1.0
    assert float(moe_load_balance_loss(collapsed).item()) == pytest.approx(4.0, abs=1e-5)

    # Padded tokens (mask=False) with collapsed routing must be ignored when valid tokens are balanced
    gates = torch.zeros(1, 8, 4)
    for i in range(4):
        gates[0, i, i] = 1.0  # valid tokens 0..3 balanced across 4 experts -> loss = 1.0
    gates[0, 4:, 0] = 1.0  # padded tokens 4..7 all collapsed to expert 0
    mask = torch.tensor([[True, True, True, True, False, False, False, False]])
    assert float(moe_load_balance_loss(gates, mask=mask).item()) == pytest.approx(1.0, abs=1e-5)


def test_build_sop_prompts_from_graphrag_yaml():
    from scripts.train_temporal_mil import build_sop_class_prompts

    classes = ["Normal", "Shoplifting", "Arson", "Burglary", "RoadAccidents", "Riot"]
    prompts = build_sop_class_prompts(classes)
    assert len(prompts) == len(classes)
    assert "normal" in prompts[0].lower()
    assert "shoplifting" in prompts[1].lower() and ("conceal" in prompts[1].lower() or "checkout" in prompts[1].lower())
    assert "arson" in prompts[2].lower() and ("flame" in prompts[2].lower() or "ignition" in prompts[2].lower())
    assert "burglary" in prompts[3].lower() and ("door" in prompts[3].lower() or "flashlight" in prompts[3].lower())
    assert "roadaccidents" in prompts[4].lower() and ("collision" in prompts[4].lower() or "vehicle" in prompts[4].lower())
    assert "riot" in prompts[5].lower() and len(prompts[5]) > 25


def test_pseudo_label_distill_loss_confidence_mask_and_validation():
    from vad.models.temporal_mil import pseudo_label_distill_loss

    logits = torch.tensor([[2.0, -2.0, 0.0, 3.0], [1.0, -1.0, 0.5, -0.5]], requires_grad=True)
    # Row 0: confident pos (0.95), confident neg (0.05), uncertain (0.5), confident pos (0.9)
    # Row 1: pseudo_mask is False (no pseudo-labels available) -> must be ignored completely
    pseudo_targets = torch.tensor([[0.95, 0.05, 0.50, 0.90], [0.05, 0.95, 0.05, 0.95]])
    pseudo_mask = torch.tensor([[True, True, True, True], [False, False, False, False]])

    loss = pseudo_label_distill_loss(logits, pseudo_targets, pseudo_mask, conf_margin=0.2)
    assert torch.isfinite(loss) and float(loss.item()) > 0.0

    # Wrong-sign logits must produce higher loss than aligned logits
    wrong_logits = -logits.detach()
    loss_wrong = pseudo_label_distill_loss(wrong_logits, pseudo_targets, pseudo_mask, conf_margin=0.2)
    assert float(loss_wrong.item()) > float(loss.item())

    # All uncertain (0.5) or all masked -> returns 0.0 with valid gradient
    uncertain_targets = torch.full_like(pseudo_targets, 0.5)
    zero_loss = pseudo_label_distill_loss(logits, uncertain_targets, pseudo_mask, conf_margin=0.2)
    assert float(zero_loss.item()) == pytest.approx(0.0, abs=1e-7)
    zero_loss.backward()
    assert logits.grad is not None and torch.allclose(logits.grad, torch.zeros_like(logits.grad))

    # Invalid conf_margin (< 0 or >= 0.5 or NaN) raises ValueError
    with pytest.raises(ValueError):
        pseudo_label_distill_loss(logits, pseudo_targets, pseudo_mask, conf_margin=-0.1)
    with pytest.raises(ValueError):
        pseudo_label_distill_loss(logits, pseudo_targets, pseudo_mask, conf_margin=0.5)
    with pytest.raises(ValueError):
        pseudo_label_distill_loss(logits, pseudo_targets, pseudo_mask, conf_margin=float("nan"))


def test_cached_video_dataset_loads_and_subsamples_pseudo_labels(tmp_path):
    import csv
    from vad.embed.cache import save_embeddings
    from scripts.train_temporal_mil import CachedVideoDataset, collate_padded

    model_id = "fake/siglip2"
    fps = 2.0
    cache_dir = tmp_path / "embs"
    pseudo_dir = tmp_path / "pseudo"
    pseudo_dir.mkdir()

    # Video 1 has pseudo-labels of length 20 (subsampled to max_len=8)
    save_embeddings(np.ones((20, 16), dtype=np.float16), model_id, "Shoplifting001_x264", fps, cache_dir)
    np.save(pseudo_dir / "Shoplifting001_x264.npy", np.linspace(0.0, 1.0, 20, dtype=np.float16))

    # Video 2 has NO pseudo-label file
    save_embeddings(np.ones((10, 16), dtype=np.float16), model_id, "Normal_Videos001_x264", fps, cache_dir)

    manifest = tmp_path / "train.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset"])
        w.writeheader()
        w.writerow({"video_id": "Shoplifting001_x264", "path": "/tmp/a.mp4", "dataset": "ucf_crime"})
        w.writerow({"video_id": "Normal_Videos001_x264", "path": "/tmp/Normal/b.mp4", "dataset": "ucf_crime"})

    ds = CachedVideoDataset(
        manifest, model_id, fps, cache_dir, max_len=8, training=False, pseudo_label_dir=pseudo_dir
    )
    batch = [ds[0], ds[1]]
    x, mask, y, multihot, vids, datasets, pseudo_y, pseudo_mask = collate_padded(batch)
    assert x.shape == (2, 8, 16)
    assert pseudo_y.shape == (2, 8)
    assert pseudo_mask.shape == (2, 8)
    assert bool(pseudo_mask[0].all()) is True
    assert bool(pseudo_mask[1].any()) is False
    assert float(pseudo_y[0, 0].item()) == pytest.approx(0.0, abs=1e-2)
    assert float(pseudo_y[0, -1].item()) == pytest.approx(1.0, abs=1e-2)


def test_accel_delta_and_normal_memory_shapes_and_short_edge_cases(tmp_path):
    import torch.nn.functional as F
    from scripts.eval_temporal_mil import load_mil_checkpoint

    model = TemporalMILModel(
        in_dim=32,
        hidden_dim=16,
        num_layers=1,
        num_heads=2,
        dropout=0.0,
        use_motion_delta=True,
        use_accel_delta=True,
        num_normal_memory=8,
        num_experts=4,
    )
    for t_len in (1, 2, 12):
        x = F.normalize(torch.randn(2, t_len, 32), p=2, dim=-1)
        mask = torch.ones(2, t_len, dtype=torch.bool)
        logits, aligned = model(x, mask=mask)
        assert logits.shape == (2, t_len)
        assert aligned.shape == (2, t_len, 32)
        assert torch.isfinite(logits).all() and torch.isfinite(aligned).all()
        mem_loss = model.normal_memory_loss(x, torch.tensor([0.0, 1.0]), mask=mask)
        assert torch.isfinite(mem_loss) and mem_loss.ndim == 0

    # Round-trip checkpoint save/load with v6 fields
    ckpt_path = tmp_path / "v6_mil.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "in_dim": 32,
                "hidden_dim": 16,
                "num_layers": 1,
                "num_heads": 2,
                "dropout": 0.0,
                "use_motion_delta": True,
                "use_accel_delta": True,
                "num_normal_memory": 8,
                "num_experts": 4,
            },
        },
        ckpt_path,
    )
    loaded, _ = load_mil_checkpoint(ckpt_path, device="cpu")
    assert loaded.use_accel_delta is True
    assert loaded.num_normal_memory == 8


def test_normal_memory_does_not_invert_all_anomalous_video():
    model = TemporalMILModel(in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, num_normal_memory=4)
    with torch.no_grad():
        model.normal_memory.zero_()
        model.normal_memory[:, 0] = 1.0
    x_abn = torch.zeros(1, 10, 16)
    x_abn[:, :, 0] = -1.0
    x_norm = torch.zeros(1, 10, 16)
    x_norm[:, :, 0] = 1.0
    dev_abn = model.compute_normal_memory_deviation(x_abn)
    dev_norm = model.compute_normal_memory_deviation(x_norm)
    assert float(dev_abn.norm(dim=-1).mean().item()) > float(dev_norm.norm(dim=-1).mean().item()) + 0.5


def test_semantic_moe_routing_loss_and_class_balanced_pseudo_loss():
    from vad.models.temporal_mil import class_balanced_pseudo_distill_loss, semantic_moe_routing_loss

    gates = torch.tensor(
        [[[0.9, 0.05, 0.03, 0.02]] * 6, [[0.02, 0.9, 0.05, 0.03]] * 6],
        dtype=torch.float32,
        requires_grad=True,
    )
    names = ["Normal", "Fighting", "Shoplifting", "Arson", "RoadAccidents"]
    mh = torch.tensor([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=torch.float32)
    loss_good = semantic_moe_routing_loss(gates, mh, names)
    loss_bad = semantic_moe_routing_loss(gates.flip(0), mh, names)
    assert float(loss_good.item()) < float(loss_bad.item())
    loss_good.backward()
    assert gates.grad is not None and torch.isfinite(gates.grad).all()

    logits = torch.tensor([[1.5, -1.5, 0.0, 1.5], [-1.5, 1.5, 0.0, -1.5]], requires_grad=True)
    pseudo = torch.tensor([[0.95, 0.05, 0.5, 0.95], [0.95, 0.05, 0.5, 0.95]])
    pmask = torch.ones(2, 4, dtype=torch.bool)
    sw = torch.tensor([1.0, 4.0])
    l_bal = class_balanced_pseudo_distill_loss(logits, pseudo, pmask, sample_weights=sw, conf_margin=0.2)
    l_unif = class_balanced_pseudo_distill_loss(logits, pseudo, pmask, sample_weights=None, conf_margin=0.2)
    assert torch.isfinite(l_bal) and float(l_bal.item()) > float(l_unif.item())
    l_bal.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_accel_delta_masks_padding_at_boundary_and_short_valid_seq():
    torch.manual_seed(0)
    model = TemporalMILModel(
        in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, use_accel_delta=True
    ).eval()
    # Zero out conv weights so boundary token t=L-1 depends strictly on its own pre-block features + attention
    with torch.no_grad():
        for blk in model.blocks:
            blk.conv1.weight.zero_()
            blk.conv1.bias.zero_()
            blk.conv2.weight.zero_()
            blk.conv2.bias.zero_()
        model.accel_gate.fill_(5.0)

    x_short = torch.randn(1, 5, 16)
    x_padded = torch.cat([x_short, torch.full((1, 4, 16), 50.0)], dim=1)
    m_short = torch.ones(1, 5, dtype=torch.bool)
    m_padded = torch.tensor([[True] * 5 + [False] * 4])

    l_short, _ = model(x_short, mask=m_short)
    l_padded, _ = model(x_padded, mask=m_padded)
    # All 5 valid tokens including boundary t=4 must match identically without padding leakage!
    assert torch.allclose(l_short, l_padded[:, :5], atol=1e-5)

    # T_valid=2 inside a T=6 padded batch must also match unpadded T=2 identically
    x2 = torch.randn(1, 2, 16)
    x2_pad = torch.cat([x2, torch.full((1, 4, 16), 50.0)], dim=1)
    l2_short, _ = model(x2, mask=torch.ones(1, 2, dtype=torch.bool))
    l2_pad, _ = model(x2_pad, mask=torch.tensor([[True, True, False, False, False, False]]))
    assert torch.allclose(l2_short, l2_pad[:, :2], atol=1e-5)


def test_temporal_mil_gated_aux_and_person_warmstart_is_lossless():
    # Review Focus #3: legacy v6a checkpoint (aux_dim=0) warm-starts into v8 (aux_dim=16, person_crop_dim=32)
    # with identical step-0 output because aux_gate and person_gate initialize to 0.0
    torch.manual_seed(0)
    m_old = TemporalMILModel(in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0)
    m_new = TemporalMILModel(
        in_dim=32, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0, aux_dim=16, person_crop_dim=32
    )
    missing, unexpected = m_new.load_state_dict(m_old.state_dict(), strict=False)
    assert unexpected == []
    assert len(missing) > 0
    assert all(k.startswith(("aux_", "person_")) for k in missing)
    x = torch.randn(2, 10, 32)
    aux = torch.randn(2, 10, 16)
    pc = torch.randn(2, 10, 32)
    m_old.eval()
    m_new.eval()
    with torch.no_grad():
        s_old, a_old = m_old(x)
        s_new, a_new = m_new(x, aux_feats=aux, person_feats=pc)
    assert torch.allclose(s_old, s_new, atol=1e-6)
    assert torch.allclose(a_old, a_new, atol=1e-6)


def test_align_aux_sequence_handles_length_drift_and_rejects_nan():
    from vad.models.temporal_mil import align_aux_sequence

    # Review Focus #2
    arr = np.ones((12, 8), dtype=np.float32)
    assert align_aux_sequence(arr, 10).shape == (10, 8)
    assert align_aux_sequence(arr, 14).shape == (14, 8)
    assert align_aux_sequence(arr, 12).shape == (12, 8)
    assert align_aux_sequence(arr, 20).shape == (20, 8)
    assert align_aux_sequence(arr, 5).shape == (5, 8)

    bad = arr.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        align_aux_sequence(bad, 12)

    bad_inf = arr.copy()
    bad_inf[1, 2] = np.inf
    with pytest.raises(ValueError):
        align_aux_sequence(bad_inf, 12)

    with pytest.raises(ValueError):
        align_aux_sequence(np.zeros((0, 8), dtype=np.float32), 10)
    with pytest.raises(ValueError):
        align_aux_sequence(arr, 0)


def test_temporal_mil_aux_and_person_masking_and_gradients():
    torch.manual_seed(0)
    model = TemporalMILModel(
        in_dim=16, hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0, aux_dim=6, person_crop_dim=12
    ).eval()
    with torch.no_grad():
        for blk in model.blocks:
            blk.conv1.weight.zero_()
            blk.conv1.bias.zero_()
            blk.conv2.weight.zero_()
            blk.conv2.bias.zero_()
        model.aux_gate.fill_(0.8)
        model.person_gate.fill_(0.6)

    x_short = torch.randn(1, 5, 16)
    aux_short = torch.randn(1, 5, 6)
    pc_short = torch.randn(1, 5, 12)

    x_pad = torch.cat([x_short, torch.full((1, 3, 16), 25.0)], dim=1)
    aux_pad = torch.cat([aux_short, torch.full((1, 3, 6), 50.0)], dim=1)
    pc_pad = torch.cat([pc_short, torch.full((1, 3, 12), 50.0)], dim=1)
    m_short = torch.ones(1, 5, dtype=torch.bool)
    m_pad = torch.tensor([[True] * 5 + [False] * 3])

    l_short, _ = model(x_short, mask=m_short, aux_feats=aux_short, person_feats=pc_short)
    l_pad, _ = model(x_pad, mask=m_pad, aux_feats=aux_pad, person_feats=pc_pad)
    assert torch.allclose(l_short, l_pad[:, :5], atol=1e-5)

    # Non-zero gates must change logits compared to zero-only base forward
    l_base, _ = model(x_short, mask=m_short)
    assert not torch.allclose(l_short, l_base)

    # Gradients flow to both gated branches
    model.train()
    logits, _ = model(x_short, mask=m_short, aux_feats=aux_short, person_feats=pc_short)
    logits.sum().backward()
    assert model.aux_gate.grad is not None and torch.isfinite(model.aux_gate.grad).all()
    assert model.person_gate.grad is not None and torch.isfinite(model.person_gate.grad).all()
    assert model.aux_proj[0].weight.grad is not None
    assert model.person_proj[0].weight.grad is not None


def test_train_and_eval_temporal_mil_with_aux_person_missing_modality_and_zero_leakage(tmp_path):
    import csv
    from scripts.eval_temporal_mil import evaluate_temporal_mil, load_mil_checkpoint, score_embeddings_mil
    from scripts.train_temporal_mil import load_init_checkpoint_weights, main as train_main
    from vad.datasets.ucf_crime import Annotation
    from vad.embed.cache import save_embeddings

    cache_dir = tmp_path / "embs"
    kin_dir = tmp_path / "fast_kinematics"
    aud_dir = tmp_path / "audio_cues"
    pc_dir = tmp_path / "person_crops"
    kin_dir.mkdir()
    aud_dir.mkdir()
    pc_dir.mkdir()

    rng = np.random.default_rng(7)
    train_rows, val_rows = [], []
    # Train videos: 2 UCF (no audio_cues!), 2 XD (have audio_cues).
    # Intentionally add +/-1 frame drift in kin_dir and missing person_crop on one video.
    for vid, ds, path, lbl, n_t, kin_t, has_aud, has_pc in [
        ("Normal_Videos_001", "ucf_crime", "ucf/Normal/n1.mp4", "Normal", 10, 11, False, True),
        ("Fighting001_x264", "ucf_crime", "ucf/Fighting/f1.mp4", "Fighting", 10, 9, False, False),
        ("xd_001_label_A", "xd_violence", "xd/n1.mp4", "Normal", 10, 10, True, True),
        ("xd_002_label_B1-0-0", "xd_violence", "xd/f1.mp4", "Fighting", 10, 10, True, True),
    ]:
        save_embeddings(rng.standard_normal((n_t, 16)).astype(np.float16), "fake/m", vid, 2.0, cache_dir)
        # Keep train_kb kinematics around value ~2.0
        np.save(kin_dir / f"{vid}.npy", (2.0 + 0.1 * rng.standard_normal((kin_t, 4))).astype(np.float16))
        if has_aud:
            np.save(aud_dir / f"{vid}.npy", (1.0 + 0.2 * rng.standard_normal((n_t, 3))).astype(np.float16))
        if has_pc:
            np.save(pc_dir / f"{vid}.npy", rng.standard_normal((n_t, 8)).astype(np.float16))
        train_rows.append({"video_id": vid, "path": path, "dataset": ds, "split": "train_kb", "labels": lbl})

    # Val videos: extreme kin value ~1000.0 to prove train_kb-only standardization (zero leakage!)
    for vid, path in [("Normal_Val_001", "ucf/Normal/vn1.mp4"), ("Fighting_Val_001", "ucf/Fighting/vf1.mp4")]:
        save_embeddings(rng.standard_normal((10, 16)).astype(np.float16), "fake/m", vid, 2.0, cache_dir)
        np.save(kin_dir / f"{vid}.npy", np.full((10, 4), 1000.0, dtype=np.float16))
        val_rows.append({"video_id": vid, "path": path, "dataset": "ucf_crime", "split": "val_tune", "labels": ""})

    train_m = tmp_path / "train.csv"
    val_m = tmp_path / "val.csv"
    for p, rows in ((train_m, train_rows), (val_m, val_rows)):
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "labels"])
            w.writeheader()
            w.writerows(rows)

    # 1. Train legacy v6a checkpoint (aux_dim=0, person_crop_dim=0)
    v6_pt = tmp_path / "v6.pt"
    assert train_main([
        "--model", "fake/m", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", str(train_m), "--val-manifest", str(val_m),
        "--epochs", "1", "--batch-size", "2", "--hidden-dim", "16", "--out", str(v6_pt),
    ]) == 0

    # 2. Warm-start v8 checkpoint from v6a with aux + person crops
    v8_pt = tmp_path / "v8.pt"
    assert train_main([
        "--model", "fake/m", "--fps", "2", "--cache-dir", str(cache_dir),
        "--train-manifest", str(train_m), "--val-manifest", str(val_m),
        "--init-checkpoint", str(v6_pt),
        "--aux-feature-dirs", f"{kin_dir},{aud_dir}",
        "--person-crop-dir", str(pc_dir),
        "--epochs", "2", "--batch-size", "2", "--hidden-dim", "16", "--out", str(v8_pt),
    ]) == 0

    loaded_v8, cfg_v8 = load_mil_checkpoint(v8_pt, device="cpu")
    assert loaded_v8.aux_dim == 7  # 4 kin + 3 aud
    assert loaded_v8.person_crop_dim == 8
    assert cfg_v8["aux_dim"] == 7
    assert cfg_v8["person_crop_dim"] == 8
    assert len(cfg_v8["aux_mean"]) == 7
    assert len(cfg_v8["aux_std"]) == 7
    # Zero-leakage check: kin mean must be ~2.0 (train_kb only), NEVER polluted by val_tune's 1000.0
    assert all(abs(m - 2.0) < 0.5 for m in cfg_v8["aux_mean"][:4])
    assert all(abs(m - 1.0) < 0.5 for m in cfg_v8["aux_mean"][4:7])

    # 3. Warm-start guard: loading v8 ckpt into legacy model must fail (unexpected aux_/person_ keys)
    v6_model, _ = load_mil_checkpoint(v6_pt, device="cpu")
    v8_ckpt = torch.load(v8_pt, map_location="cpu", weights_only=False)
    with pytest.raises(RuntimeError):
        load_init_checkpoint_weights(v6_model, v8_ckpt)

    # 4. Evaluate v8 checkpoint with missing audio_cues and missing person_crops gracefully
    eval_rows = [
        {"video_id": "Normal_Val_001", "n_frames": 150, "fps": 30.0},
        {"video_id": "Fighting_Val_001", "n_frames": 150, "fps": 30.0},
    ]
    anns = {
        "Normal_Val_001": Annotation("Normal_Val_001", "Normal", ()),
        "Fighting_Val_001": Annotation("Fighting_Val_001", "Fighting", ((30, 90),)),
    }
    res = evaluate_temporal_mil(
        model=loaded_v8,
        rows=eval_rows,
        annotations=anns,
        model_id="fake/m",
        sample_fps=2.0,
        cache_dir=cache_dir,
        device="cpu",
        debias_beta=0.0,
        window_len=6,
        stride=3,
        n_bootstraps=10,
        aux_feature_dirs=[kin_dir, aud_dir],
        aux_dims=cfg_v8["aux_dims"],
        aux_mean=cfg_v8["aux_mean"],
        aux_std=cfg_v8["aux_std"],
        person_crop_dir=pc_dir,
        person_crop_dim=cfg_v8["person_crop_dim"],
    )
    assert res["n_videos"] == 2
    assert res["auc_micro"] is not None

    # Sliding-window score_embeddings_mil with aux & person feats
    probs = score_embeddings_mil(
        loaded_v8,
        np.ones((12, 16), dtype=np.float32),
        debias_beta=0.0,
        window_len=6,
        stride=3,
        aux_feats=np.ones((11, 7), dtype=np.float32),
        person_feats=np.ones((13, 8), dtype=np.float32),
    )
    assert probs.shape == (12,)
    assert np.all(np.isfinite(probs))


def test_resolve_and_infer_person_crops_nested_layout_and_binary_flag_preserved(tmp_path: Path):
    """Critical #1 + Important #1: nested cache_person_crops layout resolves cleanly & binary has_audio_flag is not collapsed."""
    from vad.models.temporal_mil import (
        fit_aux_standardization_stats,
        infer_feature_dir_dim,
        load_aligned_aux_features,
        resolve_aux_file,
    )

    # 1. Nested layout written by scripts/cache_person_crops.py: embeddings/<vid>.npy + kinematics/<vid>.npy
    pc_root = tmp_path / "person_crops"
    (pc_root / "embeddings").mkdir(parents=True)
    (pc_root / "kinematics").mkdir(parents=True)
    np.save(pc_root / "embeddings" / "vid_a.npy", np.ones((6, 16), dtype=np.float16))
    np.save(pc_root / "kinematics" / "vid_a.npy", np.ones((6, 4), dtype=np.float16))

    assert resolve_aux_file(pc_root, "vid_a", allow_kin_suffix=False) == pc_root / "embeddings" / "vid_a.npy"
    assert resolve_aux_file(pc_root, "vid_a", allow_kin_suffix=True) == pc_root / "kinematics" / "vid_a.npy"
    assert infer_feature_dir_dim(pc_root, ["vid_a"], allow_kin_suffix=False) == 16
    assert infer_feature_dir_dim(pc_root, ["vid_a"], allow_kin_suffix=True) == 4
    # Even without video_ids, glob fallback must distinguish embeddings vs kinematics and skip *_kin.npy when False
    assert infer_feature_dir_dim(pc_root, None, allow_kin_suffix=False) == 16
    assert infer_feature_dir_dim(pc_root, None, allow_kin_suffix=True) == 4

    # 2. Binary has_audio_flag (all 1.0 in XD train_kb) must stay 1.0 after standardization, NOT collapse to 0.0
    aud_dir = tmp_path / "audio_cues"
    aud_dir.mkdir()
    aud = np.zeros((6, 8), dtype=np.float32)
    aud[:, 0] = np.linspace(1.0, 2.0, 6)
    aud[:, 7] = 1.0  # has_audio_flag
    np.save(aud_dir / "xd_1.npy", aud)

    mean, std = fit_aux_standardization_stats(["xd_1", "ucf_silent"], [aud_dir], [8])
    assert mean[7] == 0.0 and std[7] == 1.0
    xd_loaded = load_aligned_aux_features("xd_1", 6, [aud_dir], [8], mean, std)
    ucf_loaded = load_aligned_aux_features("ucf_silent", 6, [aud_dir], [8], mean, std)
    assert np.allclose(xd_loaded[:, 7], 1.0)
    assert np.allclose(ucf_loaded[:, 7], 0.0)

