# LoRA Train Log (T3)

| Field | Value |
|---|---|
| commit | 2ca833d |
| config | r=16, alpha=32, dropout=0.05 |
| steps | 1449 |
| loss | 0.0689 |
| peak_memory | 12826 MiB |
| wall_time | 881.1s |
| abstain_rate | 0.3920 |
| adapter | /home/gx10/vlm-adapter-retrain |

The box checkout has no `.git`, so `rev-parse` wrote `unknown`. The hash above is the local HEAD the train code was checked against: `scripts/train_lora.py` and `vad/train/citation.py` matched byte for byte, and both the train step and the grade step call `prompt_text`. The 2026-11-26 adapter at `/home/gx10/vlm-adapter` was not overwritten.
