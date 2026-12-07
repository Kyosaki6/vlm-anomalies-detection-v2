# Retrain decision (P4, Thanh)

do not retrain

The 2026-11-26 adapter scored 0.0211 and had never seen `prompt_text`, so that number alone did not say the recipe loses (`notes/prompt-gap.md`). The 2026-12-07 retrain used `prompt_text` at both the train step and the grade step. Citation accuracy 0.0316 against class prior 0.2632, diff -0.2316, holdout abstain rate 0.9242. `eval_allowed` is false. The recipe loses. Evaluation does not start, and `results/trained/` stays absent.
