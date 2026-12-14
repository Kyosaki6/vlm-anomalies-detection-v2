# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
import numpy as np
import torch

from scripts.eval_temporal_mil import main as eval_c1_main
from vad.embed.cache import save_embeddings
from vad.models.temporal_mil import TemporalMILModel


def test_eval_temporal_mil_xd_violence_reports_ap_and_auc_with_native_fps(tmp_path):
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(42)
    # 24 fps videos: 240 frames = 10s -> 20 embeddings at 2 fps
    save_embeddings(rng.standard_normal((20, 16)).astype(np.float16), "fake/model", "v_norm_label_A", 2.0, cache_dir)
    save_embeddings(rng.standard_normal((20, 16)).astype(np.float16), "fake/model", "v_fight_label_B1-0-0", 2.0, cache_dir)

    manifest = tmp_path / "xd_test.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["video_id", "path", "dataset", "split", "n_frames", "fps", "labels"])
        w.writeheader()
        w.writerow({"video_id": "v_norm_label_A", "path": "xd/v_norm_label_A.mp4", "dataset": "xd_violence", "split": "test", "n_frames": 240, "fps": 24.0, "labels": "Normal"})
        w.writerow({"video_id": "v_fight_label_B1-0-0", "path": "xd/v_fight_label_B1-0-0.mp4", "dataset": "xd_violence", "split": "test", "n_frames": 240, "fps": 24.0, "labels": "Fighting"})

    ann = tmp_path / "annotations.txt"
    ann.write_text("v_fight_label_B1-0-0 48 120\n", encoding="utf-8")

    ckpt = tmp_path / "joint.pt"
    model = TemporalMILModel(in_dim=16, hidden_dim=32, num_layers=1, num_heads=2, dropout=0.1)
    torch.save({
        "state_dict": model.state_dict(),
        "config": {
            "in_dim": 16, "hidden_dim": 32, "num_layers": 1, "num_heads": 2, "dropout": 0.1,
            "model_id": "fake/model", "fps": 2.0,
            "debias_beta": 0.5, "debias_beta_by_dataset": {"ucf_crime": 0.5, "xd_violence": 0.0},
        },
    }, ckpt)

    out_json = tmp_path / "eval_xd.json"
    rc = eval_c1_main([
        "--checkpoint", str(ckpt), "--manifest", str(manifest),
        "--annotations", str(ann), "--dataset", "xd_violence",
        "--cache-dir", str(cache_dir), "--n-bootstraps", "50", "--out", str(out_json),
    ])
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8-sig"))
    assert 0.0 <= res["frame_level_ap"] <= 1.0
    assert len(res["ap_ci_95"]) == 2
    assert 0.0 <= res["frame_level_auc"] <= 1.0
    assert res["n_videos"] == 2


def test_eval_c3_soft_vlm_raises_on_unannotated_violent_xd_video(tmp_path):
    import pytest
    from scripts.eval_c3_soft_vlm import evaluate_c3_soft_vlm
    from scripts.eval_temporal_mil import EvalInputError
    from vad.graph.graphrag import SurveillanceGraphRAG
    from vad.rag.store import MultimodalRAGStore, PastEventRecord
    from vad.verify.qwen3_soft import Qwen3SoftVerifier

    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(7)
    save_embeddings(rng.standard_normal((20, 16)).astype(np.float16), "fake/model", "v_fight_label_B1-0-0", 2.0, cache_dir)
    model = TemporalMILModel(in_dim=16, hidden_dim=32, num_layers=1, num_heads=2, dropout=0.1)
    abn = rng.standard_normal((2, 16)).astype(np.float32)
    norm = rng.standard_normal((2, 16)).astype(np.float32)
    recs = [PastEventRecord("p0", "train_v0", "Fighting", 0.0, 6.0, 0.9, 0), PastEventRecord("p1", "train_v1", "Fighting", 0.0, 6.0, 0.9, 1)]
    rag = MultimodalRAGStore.build(abn, recs, norm)
    graphrag = SurveillanceGraphRAG()
    verifier = Qwen3SoftVerifier(logit_runner=lambda s, u, f: (1.0, 0.0), prompt_domain="general")
    test_rows = [{"video_id": "v_fight_label_B1-0-0", "path": "xd/v_fight_label_B1-0-0.mp4", "n_frames": 240, "fps": 24.0}]

    with pytest.raises(EvalInputError, match="missing from annotations"):
        evaluate_c3_soft_vlm(
            model=model, rag_store=rag, graphrag=graphrag, verifier=verifier,
            test_rows=test_rows, video_paths={"v_fight_label_B1-0-0": "xd/v_fight_label_B1-0-0.mp4"},
            annotations={}, model_id="fake/model", sample_fps=2.0, cache_dir=cache_dir,
            verdict_cache_path=tmp_path / "v.jsonl", dataset="xd_violence", n_bootstraps=10,
        )
