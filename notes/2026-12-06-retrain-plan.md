# retrain - Work Plan

## TL;DR (For humans)

**Who this is for and what changes for them:** Thanh retrains, Thịnh launches the GPU job and is the only one who may run the 290-video evaluation. The last trained run scored 2% where guessing the most common class scores 26%, and the report currently says the evaluation was not run. This plan is how that cell gets a real number, or a second recorded refusal.

**What you'll get:** One new trained adapter, graded on the same prompt it was trained on. A new holdout note. The 290-video evaluation runs only if that note clears the bar it failed last time, and the report cell updates from the file the evaluation writes.

**Why this approach:** The code already trains and grades on the same prompt. The adapter that was scored never saw that prompt: it was trained on a one-line question and graded on a question that appends the retrieved clips. Retraining on the old prompt would repeat the miss, so the change is the data the adapter sees, not the scoring code.

**What it will NOT do:**
- It will not run the evaluation on the adapter that already failed.
- It will not start a GPU job. The launch still waits on a same-day go.
- It will not change the frozen baseline numbers, the threshold, or the submitted report chapters.
- It will not add a class name to the prompt. The class has to come from the frames.

**Effort:** Large
**Risk:** Medium - the retrained adapter can still fail to beat the class prior. That is an acceptable outcome and the plan records it rather than lowering the bar.
**Decisions to sanity-check:** one retrain, same prompt at train and grade time, no class names in the prompt, and the evaluation stays shut until the new holdout clears.

Your next move: run it with `$ulw-execute`, or ask for a high-accuracy review first. Full detail follows.

---

> TL;DR (machine): Large, medium risk. Five todos, one owner for the launch. Retrain on `prompt_text`, rescore the holdout, open the 290-video eval only when `eval_allowed` is true. No edit to A4c, A6, tau, `SCHEMA_VERSION`, or `report/01`..`report/06`. Baseline pytest count: 836 passed.

## Why this is the next step

`notes/holdout.md` records citation accuracy 0.0211 against a class prior of 0.2632, and `scripts/eval_trained.py` exits 4 on that note. `notes/prompt-gap.md` shows the cause: the adapter scored on 2026-11-26 was trained on `Name the event and cite the clip, or say Normal.` and graded on `prompt_text`, which appends the `Retrieved clips:` list. `notes/retrain-decision.md` says do not retrain on that setup.

`vad/train/citation.py:18` and `scripts/train_lora.py:275` and `:325` already call the same `prompt_text`. The fix is a new adapter trained after that change, not an edit to the prompt.

## Scope
### Affected user and ideal state
**Affected user:** Thanh, who owns the train loop and the decision to retrain. Thịnh, who holds the GPU account and the eval gate. The reader of `report/04b-trained.md`, who today sees `not run` for the trained configuration.

| Row | Statement | Reason |
| --- | --- | --- |
| IS-1 | the new adapter is trained on `prompt_text`, the same string the grader sends | the 2026-11-25 adapter was graded on a format it never trained on |
| IS-2 | the prompt still contains no class name and no `golden` marker | a class name in the prompt turns the citation task into label reading |
| IS-3 | the new holdout uses ids the adapter did not train on, disjoint from `manifests/ucf_test.csv` | a holdout the adapter saw cannot catch a prior-only model |
| IS-4 | the 290-video eval runs only when the new note clears the class prior by more than 0.01 | the stop rule already lives in `eval_allowed` and must not be bypassed |
| IS-5 | a passing run writes `results/trained/R3.json` and the report cell renders from it | the cell is typed by hand today only because no file exists |
| IS-6 | a failing rerun updates `notes/holdout.md`, leaves the cell at `not run`, and launches nothing further | a second miss is a result, not a prompt to lower the margin |
| IS-7 | A4c, A6, tau, and `SCHEMA_VERSION` are unchanged | all four are frozen |
| GAP-1 | no adapter on this machine was trained on `prompt_text` | `notes/prompt-gap.md` |
| GAP-2 | `notes/holdout.md` describes the failed adapter, so the gate stays shut | `eval_allowed` returns false |
| GAP-3 | the report has no path from `R3.json` to the R3 cell | `render_section` takes the holdout dict and prints `not run` |

### Must have
- A retrain whose train step and grade step both call `prompt_text`.
- A new `notes/lora-train.md` naming the commit, the config, the step count, the final loss, the peak memory, and the wall time.
- A rewritten `notes/holdout.md` from the new adapter, with `citation_accuracy`, `class_prior`, and the holdout ids.
- The eval gate left as it is: exit 4 below the margin, `NotImplementedError` above it when no scorer is injected.
- One report change: the R3 cell reads `results/trained/R3.json` when that file exists and keeps the current `not run` text otherwise.

### Must NOT have (guardrails, anti-slop, scope boundaries)
- No eval on the 2026-11-25 adapter.
- No class name, no `golden`, no `event_class` added to `prompt_text`.
- No change to `CLEAR_MARGIN`, tau, `results/ablation_A4c.json`, `results/ablation_A6.json`, or `SCHEMA_VERSION`.
- No edit to `report/01` through `report/06` or `report/refs.md`.
- No launch without a same-day go in `notes/gb10-gate.md`. No second GPU job. No 4-bit fallback.
- No peft or bitsandbytes import at module level. No invented AUC.

## Verification strategy
> Zero human intervention for everything except the GPU launch, which a person starts.
- Test decision: tests-after, pytest. The retrain itself is checked by the note it writes, not by a GPU test in CI.
- Evidence: `.omo/evidence/task-<N>-retrain.txt`.
- Full suite gate: `python -m pytest -q` stays green. Baseline 836 passed.

## Execution strategy
### Parallel execution waves
> Todos in one wave do not write the same file.

- Wave 1: todo 1. Code only, CPU, no launch.
- Wave 2: todo 2. GPU, after a same-day go. One job.
- Wave 3: todo 3. CPU scoring of the holdout outputs todo 2 wrote.
- Wave 4: todo 4, then todo 5. Todo 5 runs only when todo 4 says the gate is open.

### Dependency matrix
| Todo | Owner | Writes | Depends on | Blocks |
| --- | --- | --- | --- | --- |
| 1 | Thịnh | `vad/report/trained.py`, `tests/vad_suite/test_report_trained.py` | none | 5 |
| 2 | Thanh, launched by Thịnh | `notes/lora-train.md`, the adapter dir | a same-day go | 3 |
| 3 | Thịnh | `notes/holdout.md` | 2 | 4 |
| 4 | Thịnh | nothing, a recorded reading of `eval_allowed` | 3 | 5 |
| 5 | Thịnh | `results/trained/R3.json`, `report/04b-trained.md` | 1, 4 | none |

## Todos
> Implementation + Test = ONE todo. Never separate.

- [ ] 1. Thịnh, `vad/report/trained.py`: render the R3 cell from `results/trained/R3.json` when the file exists, else keep the current `not run` line

  What to do: `render_section` gains an optional `trained` mapping. When it is present and carries `auc_micro`, `ci_lo`, `ci_hi`, the R3 cell uses the same percentage format as A4c and A6. When it is absent, the cell stays `not run (citation accuracy x%, class prior y%)` and still requires both holdout numbers. The caller that writes `report/04b-trained.md` passes the file only if it exists.
  Must NOT do: do not invent a CI. Do not read the file inside `render_section`. Do not render a cell from the 2026-11-25 adapter.
  Closes: GAP-3
  Parallelization: Wave 1 | Blocked by: none | Blocks: 5
  References: `vad/report/trained.py:36` (`render_section`), `report/04b-trained.md:12` (the current R3 line), `results/ablation_A6.json:21` (the field names).
  Acceptance criteria: `python -m pytest -q tests/vad_suite/test_report_trained.py` exits 0. With no trained mapping, the rendered text is byte-for-byte the current `report/04b-trained.md`. With a mapping, the R3 cell shows the formatted AUC and CI and does not contain `not run`. A mapping missing `auc_micro` raises `ValueError`.
  QA scenarios: happy - the current file still matches the renderer with no trained mapping. failure - a trained mapping without `ci_lo` raises. Evidence: `.omo/evidence/task-1-retrain.txt`.
  Commit: Y | feat(report): render the R3 cell from the trained result file
  Recommended task executor category: quick - one optional argument, three cases.

- [ ] 2. Thanh, `scripts/train_lora.py`: retrain on `prompt_text` and write `notes/lora-train.md`

  What to do: confirm the train step at `scripts/train_lora.py:275` and the grade step at `:325` both call `prompt_text`, then run one train on the GB10. The note names the commit, the config, the step count, the final loss, the peak memory, the wall time, and the adapter directory. The holdout ids are excluded before the first step.
  Must NOT do: do not edit `prompt_text`. Do not add a class name to the prompt. Do not launch without a same-day go in `notes/gb10-gate.md`. Do not start a second GPU job. Do not train on a holdout id.
  Closes: GAP-1
  Parallelization: Wave 2 | Blocked by: a same-day go | Blocks: 3
  References: `vad/train/citation.py:18` (`prompt_text`), `notes/prompt-gap.md:44` (the one recommended change), `notes/gb10-gate.md` (the go line), `notes/lora-train.md` (the note this replaces).
  Acceptance criteria: `notes/lora-train.md` names the commit and the adapter path, and a test asserts the train step and the grade step call the same function. `python -m pytest -q` stays green.
  QA scenarios: happy - one note, one adapter, both steps on `prompt_text`. failure - a launch with a stale go exits before loading the model. Evidence: `.omo/evidence/task-2-retrain.txt`.
  Commit: Y | docs(train): record the retrain on the shared prompt
  Recommended task executor category: deep-low - the run is one command, and the failure that matters is training on the holdout or the old prompt.

- [ ] 3. Thịnh, `notes/holdout.md`: rescore the new adapter and replace the note

  What to do: run the citation scoring on the holdout ids, using `prompt_text` for the grader. Rewrite the note with `citation_accuracy`, `class_prior`, `diff`, `holdout_abstain_rate`, the verdict line, and the holdout ids. State that none of the ids are in `manifests/ucf_test.csv`.
  Must NOT do: do not lower `CLEAR_MARGIN`. Do not drop the ids that score badly. Do not score the 2026-11-25 adapter again and present it as the rerun.
  Closes: GAP-2
  Parallelization: Wave 3 | Blocked by: 2 | Blocks: 4
  References: `vad/train/citation.py:47` (`score_holdout`), `vad/train/verdict.py:53` (`eval_allowed`), `notes/holdout.md` (the note being replaced).
  Acceptance criteria: `python -m pytest -q tests/vad_suite/test_verdict.py` exits 0. The note parses, both numbers are finite, and the disjointness check passes.
  QA scenarios: happy - the note parses and names its ids. failure - an overlapping test id fails the disjointness check. Evidence: `.omo/evidence/task-3-retrain.txt`.
  Commit: Y | docs(train): record the retrained holdout
  Recommended task executor category: quick - one scoring run, one note.

- [ ] 4. Thịnh, no file: read `eval_allowed` on the new note and record the branch

  What to do: run `eval_allowed("notes/holdout.md")`. Record true or false in the evidence file. False ends the plan here: the report cell stays `not run`, no eval is launched, and `notes/retrain-decision.md` is updated to say the recipe loses. True continues to todo 5.
  Must NOT do: do not override a false. Do not edit `verdict.py` to make it true.
  Closes: GAP-2
  Parallelization: Wave 4 | Blocked by: 3 | Blocks: 5
  References: `vad/train/verdict.py:14` (`CLEAR_MARGIN`), `notes/retrain-decision.md` (what a second miss updates).
  Acceptance criteria: the evidence file contains the return value and the two numbers. On false, `results/trained/` still does not exist.
  QA scenarios: happy - true, and todo 5 starts. failure - false, and nothing is written under `results/trained/`. Evidence: `.omo/evidence/task-4-retrain.txt`.
  Commit: N | the note from todo 3 already carries the numbers
  Recommended task executor category: quick - one function call, one recorded branch.

- [ ] 5. Thịnh, `scripts/eval_trained.py`: run the 290-video eval and regenerate the report section

  What to do: only when todo 4 recorded true. Run the eval with the retrained adapter, write `results/trained/R3.json`, then regenerate `report/04b-trained.md` through `render_section` with that file as the trained mapping. The A4c and A6 cells stay on their frozen JSON.
  Must NOT do: do not run this todo when todo 4 recorded false. Do not type a number by hand. Do not point `scripts/audit_report_numbers.py` at the new file. Do not add `04b-trained.md` to the pandoc command.
  Closes: GAP-3
  Parallelization: Wave 4 | Blocked by: 1, 4 | Blocks: none
  References: `scripts/eval_trained.py:85` (the gate), `vad/report/trained.py` (todo 1), `report/04b-trained.md`.
  Acceptance criteria: `python -m pytest -q tests/vad_suite/test_eval_trained.py tests/vad_suite/test_report_trained.py` exits 0. `R3.json` carries the six metrics, and `report/04b-trained.md` equals the renderer output with the R3 cell taken from that file.
  QA scenarios: happy - the cell matches `R3.json`. failure - the old note still exits 4 and writes nothing, proven by running against a copy of the 2026-11-26 note. Evidence: `.omo/evidence/task-5-retrain.txt`.
  Commit: Y | docs(report): fill the R3 cell from the trained eval
  Recommended task executor category: deep-low - the failure that matters is an eval that runs after the note said no.

## Final verification wave
> Run after all todos close. Not part of implementation.
- [ ] F1. Plan compliance audit
- [ ] F2. Code quality review
- [ ] F3. Real manual QA: recompute the A4c and A6 cells from their JSON, read the R3 cell from `R3.json`, confirm `eval_allowed` agrees with the note
- [ ] F4. Ideal-state fidelity against the IS rows

## Commit strategy

One commit per todo that writes a file. Todo 4 writes nothing.

1. `feat(report): render the R3 cell from the trained result file` — todo 1.
2. `docs(train): record the retrain on the shared prompt` — todo 2.
3. `docs(train): record the retrained holdout` — todo 3.
4. `docs(report): fill the R3 cell from the trained eval` — todo 5, only if todo 4 was true.

Each commit leaves `python -m pytest -q` green. None touches `report/04-thuc-nghiem.md`, the ablation JSON, tau, or `SCHEMA_VERSION`.

## Success criteria

| IS | Delivering todo(s) | Proving QA scenario | Evidence |
| --- | --- | --- | --- |
| IS-1 | 2 | train step and grade step call the same function | `.omo/evidence/task-2-retrain.txt` |
| IS-2 | 2 | `prompt_text` unchanged, no class name | `.omo/evidence/task-2-retrain.txt` |
| IS-3 | 3 | holdout ids disjoint from `manifests/ucf_test.csv` | `.omo/evidence/task-3-retrain.txt` |
| IS-4 | 4 | `eval_allowed` decides, and false writes nothing | `.omo/evidence/task-4-retrain.txt` |
| IS-5 | 1, 5 | R3 cell equals the renderer fed with `R3.json` | `.omo/evidence/task-5-retrain.txt` |
| IS-6 | 4 | a second miss updates the decision note and stops | `.omo/evidence/task-4-retrain.txt` |
| IS-7 | 5 | A4c and A6 cells still match their JSON | `.omo/evidence/task-5-retrain.txt` |
