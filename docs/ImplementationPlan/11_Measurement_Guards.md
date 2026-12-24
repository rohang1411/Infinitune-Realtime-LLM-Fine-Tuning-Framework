# Alarms that stop a bad measurement (2026-12-24)

Code: `infinitune/bench/guards.py`, used by the benchmark runner, the gate study, the load test and the run-all notebook. Tests: `tests/test_guards.py`.

## Why

Three measurements were wrong in December 2026, and every one of them was visible in a file before more GPU time was spent.

| what was recorded | what is true | where it could be seen |
|---|---|---|
| untuned Qwen2.5-0.5B on GSM8K: 5.3% (2026-12-06) | 35.7%, from the same saved outputs | the five samples in the result file show `[Question]` after the answer |
| untuned 1.5B 9.0%, 3B 6.5% (2026-12-24) | 63.0% and 67.0% | 57 points below the published scores |
| "LoRA paper not reproduced", BLEU 40.2 (2026-12-24) | measured on the cleaned corpus, not on the paper's data | the log says 33,525 training rows, the preset's own note says 42,061 |

Some of these were written down as warnings. A warning stopped nothing. An alarm ends the run.

## What is checked, in order

1. **Known answers.** The scorer must agree with 53 real GSM8K outputs that were read one by one, and must give the BLEU that the official E2E scorer gives on its own example files (72.03). No GPU, under a second. The 53 were read by Claude, not yet by a person.
2. **Data.** Every dataset split must have its published number of rows, and the evaluation rows must have the recorded hash. A split nobody has written a size for is refused. A comparison with a paper needs the paper's data.
3. **The untuned model first.** It is scored before anything is trained. A second scorer that shares no code with the first must agree, the right number must not sit unnoticed in the answer, one label must not take nearly all answers, answers must not be empty or cut off, and where a published score of the same model with the same number of examples exists, ours must match it: within 3 points, or the published score inside our 95% interval.
4. **Reading.** Real outputs with their scores go to `SAMPLES.md`. With `STOP_TO_READ = True` the run-all notebook stops once after its small checks until the printed code is typed into `SAMPLES_READ`. This stop is off by default since 2026-12-24, because the run has to go with one click. The outputs are then read afterwards, and before any number is quoted.
5. **The tuned model.** The same checks, and a gain of more than 20 points on GSM8K or a BLEU below 55 on the original E2E data stops the run until somebody has read the outputs.

Also: the gate study stops when its first model is not clearly a working sentiment model (lower end of the 95% interval below 0.75); the load test stops when answers have another length than requested, and says "not possible" when one request on an idle server already takes longer than the limit.

## The limits, and what they do to all saved outputs

The limits were chosen on 2026-12-24 **after** seeing the saved outputs of earlier runs. They decide whether a number may be used; they are not pass rules of any test, and none of those rules changed.

| check | limit | wrong runs | sound runs |
|---|---|---|---|
| two scorers disagree | more than 2% of rows | 31%, 31%, 55%, 61% | 0% with the corrected scorer, all 12 GSM8K output sets |
| right number present but scored wrong | more than 20% of rows | 38%, 38%, 59%, 65% | below the limit in all 12 |
| untuned with examples minus without | more than 20 points | 28, 30, 52, 71 | -2.4 to +10 |
| one label on a balanced set | more than 90% | IMDb prompted baseline, seed 43 (99%) and 44 (95%) | tuned models |
| E2E BLEU of the two scorers | more than 0.5 points apart | - | no alarm on 10 saved runs |

## What this blocks today

- **GSM8K presets for 0.5B and 1.5B stop before training.** Our 4-example prompt gives 36.8% on 1,319 problems where the Qwen report says 41.6%, and 60.7% on 300 problems where it says 68.5%. The scorer is right; the prompt is weaker. The prompt has to reproduce the published score first.
- **IMDb seeds 43 and 44 stop**, because the prompted baseline gives one label to nearly every review.

## Accepting an alarm

Only with a reason: `ACCEPTED_ALARMS = {"gsm8k/Qwen2.5-0.5B/published": "why this number can be used"}` in the notebook, or the same JSON in `INFINITUNE_ACCEPT_ALARMS`. The reason is stored in the result, its report and `SUMMARY.md`. The checks on the data (step 2, row counts) and the known answers (step 1) cannot be accepted; the code has to be corrected.

## What the alarms cannot do

- The two GSM8K scorers were written by the same author on the same outputs. They can share a blind spot. That is why a person reads outputs too.
- With 300 problems the 95% interval is about 5 points wide on each side, so the comparison with a published score misses smaller errors.
- Models and tasks without a published score on file are not compared; the report says so.
- `gate_curve` picks a label by probability and writes no text, so there is nothing to read; `loadtest` and `alpaca_judge` write no `SAMPLES.md` yet.
