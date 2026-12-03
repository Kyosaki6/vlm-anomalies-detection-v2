# Prompt gap (P4, Phước)

Holdout citation accuracy 0.0211 vs class prior 0.2632 (`notes/holdout.md`).

## The prompt

`vad/train/citation.py` `prompt_text` returns exactly:

```
Name the event and cite the clip, or say Normal.
Retrieved clips:
1. <video_id>
```

No class name appears in it. The retrieved rows are listed as `rank. video_id` only.

## Did the scored adapter see it

No. The comment on `prompt_text` says the adapter saved on 2026-11-25 never saw this prompt. The 2026-11-26 holdout run scored that adapter, so the 0.0211 number measures a model that was not trained on the prompt it was graded with.

## One change

Train and score on this same `prompt_text`, so the adapter graded on the next holdout is the one that saw the prompt.
