# 03. Metrics, rules and data

## 1. Words

**Test** (what is asked) → **configuration** (settings that differ from the preset, without the seed) → **run** (configuration and one seed, one ledger entry) → **row** (one test item in that run).

## 2. Bundle additions

`build_bundle()` gains one key. `SCHEMA_VERSION` becomes 2. Existing keys stay until phase 9.

```jsonc
"tests": [{
  "id": "imdb", "group": "quality", "kind": "eval",            // eval | gate | stream | delivery | speed
  "name": "Movie review sentiment", "dataset": "IMDb", "question": "Is this review positive or negative?",
  "model": "DistilGPT-2, 82M parameters",
  "metric": {"key": "accuracy", "label": "Accuracy", "format": "percent", "higher_is_better": true, "proxy": false, "scale_max": 1},
  "verdict": {"key": "matched_by_simple", "one_run": false, "why": "machine-readable reason, shown in Advanced"},
  "summary": "…filled sentence…",
  "points": [{"title": "…", "text": "…"}],                      // at most 3
  "bars": [{"role": "prompt", "label": "Prompted, 4 examples", "value": 0.5313, "n_runs": 3, "src": [12, 13, 14]}],
  "n_items": 1000, "eval_sha": "6f8e10a81d1131b0", "scorer_version": 2,
  "configs": [{"key": "default", "label": "Default", "diff": {}, "runs": ["54d5b2e3faf61d20"]}],
  "runs": {"54d5b2e3faf61d20": {"seed": 44, "tuned": [0.916, 0.897, 0.932], "prompted": [0.524, 0.493, 0.555], "zero_shot": [0.0, 0.0, 0.004],
           "simple": null, "minutes": 7.0, "peak_gpu_gb": 1.96, "hardware": "Tesla T4", "code": "522e1dc", "has_rows": true, "config": {}, "src": 14}},
  "limits": ["…what this test cannot show…"], "newest_result": "2026-12-06"
}]
```

(The values above illustrate the shape. Take real ones from the files.)

Definitions live in a new file, `infinitune/results/tests.yaml`. It holds names, questions, metric presentation, which baseline is the main one, sentence templates per verdict and limits. **It holds no results.** Sketch:

```yaml
tests:
  - id: imdb
    kind: eval
    group: quality
    match: {task: imdb}
    name: Movie review sentiment
    question: Is this review positive or negative?
    main_baseline: base_fewshot            # falls back to base
    simple_baseline: {table: classical_baselines, where: {dataset: IMDb, test_set: eval_1000, train_rows: 16000}}
    metric: {key: accuracy, label: Accuracy, format: percent, scale_max: 1}
    summary:
      matched_by_simple: "Fine-tuning took the model from {prompted} to {tuned} correct. A classic word-count classifier scores {simple}, about the same, …"
      clear_gain: "…"
    points: […]
    limits: ["Does not show that this task needs a language model."]
```

A verdict with no template for that test uses a generic sentence built from the numbers. A ledger `task` with no entry here gets a generic one: name = task id, the ledger's `primary_metric`, no simple baseline.
A user's `results_registry.yaml` may add a `tests:` list, merged by id like the other lists.

Only full-size runs of the newest protocol are used for `tests` (`quick: false`, `protocol: v2`). Quick runs and first-protocol runs stay visible on the Data page.
Note the metric key: Alpaca's `primary_metric` is `neg_loss` (higher is better) while its stored metric is `heldout_loss` (lower is better). Show `heldout_loss`; row scores are the negative loss.

## 3. Verdict rules

Evaluated in Python, in this order. "Clear" means the 95% interval of the paired difference excludes zero.

**eval tests**, on runs of the default configuration, tuned against `main_baseline`, using `paired_vs_fewshot` (or `paired_comparison` when there is no few-shot):

1. No runs, or no paired interval → `not_measured`.
2. `metric.proxy: true` → `proxy_only`.
3. Every run clearly worse → `clear_loss`.
4. Not every run clearly better → `no_clear_change`.
5. A simple baseline exists, and for at least one run the interval of tuned minus simple does not lie above zero → `matched_by_simple`.
6. Otherwise → `clear_gain`.

`one_run` is true when there is one run. With one run, step 6 still gives `clear_gain`, and the label says "one run".

**gate**: `checks_passed` text "Works" when no update with 25% or more damaged labels was accepted, and at least half of the clean ones were, at the pre-set margin (0.03); else `no_clear_change`. Show "Works on one test run" while there is one confirmation study.
**stream**: `design_not_supported` when no registered hypothesis holds; "Some predictions held" (`no_clear_change` style) when some do; `clear_gain` when all do. Never derive it from the ranking of policies.
**delivery**: `checks_passed` when every check of every non-smoke run passed; else `clear_loss` with the text "Some checks failed".
**speed**: `about_equal` when the ratio to the reference is between 0.90 and 1.10 in every setting; else "Faster" or "Slower". Fewer than three timed rounds adds "two timed rounds" to the sentence.

Expected today: imdb `matched_by_simple`, e2e `clear_gain`, gsm8k `no_clear_change`, alpaca `proxy_only`, gate works (one run), stream `design_not_supported`, delivery `checks_passed` (one run), speed `about_equal`. These eight are a test in phase 1.

## 4. Comparing configurations

**May two runs be compared?** They share a comparison key: `(task, primary metric, config.eval_rows_sha, config.scorer_version, protocol)`. If not, show both values and "Not the same test, so no difference is shown", with the field that differs.

| Level | When | What is shown |
|---|---|---|
| Rows | Both sides have saved rows | Difference, 95% interval, counts of better and worse, link to those rows |
| Totals only | Same key, rows missing | Difference without an interval, and "no saved answers for this run" |
| None | Keys differ | Two values and the reason |

**Calculation (rows).** For each side, average the row score over that configuration's runs that have rows. Take the difference for each row, `d_i`. Report `mean(d)` and `mean(d) ± 1.96 · sd(d) / √n`, with `n − 1` in the standard deviation. A row is better or worse when `|d_i|` passes a threshold: 0 for right-or-wrong scores, 0.05 for ROUGE-L, 0.05 for loss.

This normal interval was compared with the ledger's stored bootstrap intervals on all 18 runs that have both; ends agree within 0.003. Example, E2E seed 44: 0.1420 to 0.1698 here, 0.1411 to 0.1702 stored. Use the stored interval for tuned against prompted, and the calculation only for pairs the reader picks.

**What the interval covers:** which test rows were drawn. It does **not** cover training luck. Always print: "Ranges are for the choice of test items. They do not include training luck." With one run on either side, add: "One of these has a single run."
Draw each run as its own dot, so that the spread between seeds is visible. Do not draw a standard deviation bar for three runs.

**Which seeds.** Ablations were run with seed 42, and the default's seed 42 has no saved rows, so the row difference uses default seeds 43 and 44. Say so in the row's tooltip. When a default seed-42 run with rows arrives, prefer matching seeds on both sides.

**Many comparisons.** With three or more configurations compared with a baseline, adjust the p-values with Holm's method over all configurations of that test that have rows (not only those picked). In the difference cell show "clear" only if the adjusted value is under 0.05; otherwise "could be chance". The interval itself stays unadjusted, and the note says so.

**Settings table.** List only settings whose values differ within the selection. "Show all settings" reveals the rest.

## 5. Metrics per test

| Test | Main | Also in Advanced | Leave out, and why |
|---|---|---|---|
| imdb | Accuracy | Share of answers in the right format; confusion table; accuracy by length | Macro F1 and MCC: classes are balanced, so they repeat accuracy. Keep them on Data |
| e2e | ROUGE-L against several references | Slot error rate (section 7), BLEU, by number of facts | Exact match |
| gsm8k | Correct final number | Fixed and broken counts; share with no final number; smallest change noticed | Loss |
| alpaca | Held-out loss, marked as indirect | Loss per run; judged win rate once test 10 has run | Perplexity: the same number in another scale |
| gate | Accepted share by damage level | Accuracy change with interval for each update; margin sweep | Average accuracy of accepted updates |
| stream | Average accuracy of the model in use, next unseen batch | Worst check; accuracy on old data; accepted harmful, refused good; steps without an update | One merged score |
| delivery | Requests answered, checks passed | Response time p50, p95, p99; time from approval to first answer | Requests per second: this was not a load test |
| speed | Tokens per second against HF Trainer | Peak memory; seconds per step; same result check | Speed-up across different hardware |

**Smallest change this test could notice** (80% power, two-sided 5%): `2.8 · sd(d) / √n`, from tuned minus prompted rows. GSM8K gives 7.7 points for both seeds. Show it only where the verdict is `no_clear_change`.

**Harmful and good updates (stream):** every table of these counts carries the note "Harm is judged against the version each policy was using, so the totals differ."

## 6. Known-good numbers for tests

From the committed files on 2026-12-23. Tolerance 0.0005 unless said.

| Test | Tuned, seeds 42 / 43 / 44 | Prompted, same seeds |
|---|---|---|
| imdb | .919 / .918 / .916 | .565 / .505 / .524 |
| e2e | .5138 / .5167 / .5164 | .3153 / .3905 / .3606 |
| gsm8k | .3433 / .3767 / .3733 | .3400 / .3567 / .3333 |
| alpaca (loss) | 1.3702 / 1.3815 / 1.3759 | 1.5512 in all (no examples given) |

Row differences from the default (mean of seeds 43 and 44):

| Test | Configuration | Difference | 95% interval | Better / worse | Holm p |
|---|---|---|---|---|---|
| imdb | learning_rate=0.0001 | −0.0140 | −0.0247 to −0.0033 | 19 / 32 | .041 |
| imdb | learning_rate=0.001 | +0.0120 | +0.0017 to +0.0223 | 32 / 17 | .067 |
| imdb | lora_r=4 | −0.0100 | −0.0198 to −0.0002 | 18 / 28 | .091 |
| imdb | lora_r=64 | +0.0050 | −0.0046 to +0.0146 | 26 / 19 | .307 |
| imdb | max_steps=300 | −0.0230 | −0.0345 to −0.0115 | 14 / 42 | <.001 |
| e2e | label_masking=False | −0.0062 | −0.0132 to +0.0009 | 63 / 73 | .339 |
| e2e | learning_rate=0.0001 | −0.0243 | −0.0345 to −0.0140 | 68 / 125 | <.001 |
| e2e | learning_rate=0.001 | −0.0023 | −0.0088 to +0.0043 | 58 / 58 | .983 |
| e2e | lora_r=4 | −0.0093 | −0.0164 to −0.0022 | 51 / 77 | .051 |
| e2e | lora_r=64 | −0.0011 | −0.0073 to +0.0051 | 45 / 45 | .983 |
| e2e | max_steps=1200 | −0.0031 | −0.0089 to +0.0028 | 40 / 46 | .897 |
| e2e | max_steps=300 | −0.0147 | −0.0238 to −0.0057 | 60 / 91 | .009 |

Holm values were worked out from rounded intervals: allow 0.005 for them. Better / worse counts used scores rounded to three decimals: allow 2 for e2e.

Other fixed points: imdb rank 64 minus rank 4, +0.0150 (0.0038 to 0.0262). gsm8k prompted to tuned: 37 fixed and 31 broken (seed 43), 40 and 28 (seed 44). imdb seed 43 confusion: 456 / 44 / 38 / 462. imdb seed 43 by length: 90.2% of 428, 93.7% of 363, 91.9% of 209.
Stream, average accuracy over seeds 42 to 44 of `main_run`: no check 64.9%, strict 67.2%, simple 71.5%. Damage windows, steps: 1200–1400, 1900–2100, 2500–2700.

## 7. Slot errors for E2E (new, runs on a CPU over saved answers)

Published measure: `(missing + wrong + added) / slots in the input` ([Dušek et al., 2019](https://arxiv.org/abs/1911.03905)). Write `infinitune/eval/e2e_slots.py`:

- One set of patterns per attribute and value: `name`, `near`, `eatType`, `food`, `area`, `priceRange`, `customer rating`, `familyFriendly`. Handle digits and words ("five star", "5 out of 5"), and "family friendly", "kid friendly", "child friendly", "not for families".
- Look for negation in the same clause for `familyFriendly`.
- Output for each answer: missing, wrong and added, by attribute.
- **Check it before showing it:** label 60 answers by hand (30 tuned, 30 prompted, random with seed 0), save them as `tests/fixtures/e2e_slots_labelled.jsonl`, and require at least 95% agreement on slot decisions. Also run it on the human reference texts: it should report few errors there, and that rate is the measure's own noise. Show it beside the result.
- Until it passes, the section says "being checked" and shows no number. Do not show the old `slot_value_rate` in its place.

The labelling is done by an agent reading each answer, then checked by Rohan. The file records who labelled each row.

## 8. Row-level data

New module `infinitune/results/rows.py`. It finds `predictions.jsonl` beside each used ledger entry; the general exclusion in `readers.py` stays.

```jsonc
// GET /api/results/rows?test=imdb                   scores only, loaded when a test opens in Advanced
{"test": "imdb", "eval_sha": "…", "n": 1000, "tags": {"length": [0, 1, 2]},
 "runs": {"<entry_id>": {"tuned": [1, 0], "prompted": [0, 0]}}}
// GET /api/results/examples?test=imdb&run=<id>&vs=prompted&group=fixed&page=0      at most 20 per page
{"total": 458, "items": [{"row": 595, "input": "…", "expected": "…", "answers": [{"label": "Fine-tuned", "text": "…", "score": 1}]}]}
```

- `vs` is `prompted` or another run's id. `group` is `fixed`, `broken`, `both_wrong`, `both_right`; for graded scores: `helped`, `hurt`, `both_weak`, `both_strong`, cut at the median tuned score.
- Check that every run of a test has the same `reference` in the same order. If not, leave that run out and add a warning.
- Order inside a group is a fixed shuffle with seed 0, so that nobody picks examples. Say so on the page.
- Keep parsed scores in memory under the results fingerprint. Read texts from disk when asked.
- `run` and `test` are looked up in the bundle. Never build a file path from them.
- Offline file: all scores, plus the first 12 examples of each group for each test's default run. Say "12 of 458 shown in this offline copy".
- IMDb, GSM8K, E2E and Alpaca texts are public datasets that are already in the repository. Text from uploaded files is shown to the local user only and is not added to an export unless they export it.

## 9. Changes to existing extractors

- `stream_windows` table: from `injection_schedules` in `prep_manifest.json`: experiment, run, seed, kind, start_step, end_step. Match by seed (`main_seed42`).
- `stream_arms`: add `duplicate_of`, set when transport is `kafka` and the same experiment, seed and arm exists in-process with equal decisions.
- `live_latency` table: from `client.jsonl`: run, n, p50, p95, p99, and the values around each version change.
- `finetune_runs`: add `config_key`, `config_diff`, `eval_sha`, `scorer_version`, `has_rows`.
