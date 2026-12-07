# Retrain decision (P4, Thanh)

do not retrain

The 2026-11-26 adapter scored 0.0211 and had never seen `prompt_text`, so that number alone did not say the recipe loses (`notes/prompt-gap.md`). The 2026-12-07 retrain on `prompt_text` scored 0.0316 (unshuffled, random vectors, 1 frame). A controlled v3 retrain (`/home/gx10/vlm-adapter-v3`) fixed shuffling, real SigLIP 2 cached embeddings, shuffled retrieved rank, 4-frame sampling, `lr=3e-5`, and `grad_accum=8`: citation accuracy doubled to 0.0632 against class prior 0.2632, diff -0.2000, holdout abstain rate 1.0000. `eval_allowed` remains false. Evaluation does not start, and `results/trained/` stays absent.
