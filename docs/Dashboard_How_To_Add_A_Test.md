# Add a test to the results dashboard

A test is one page of the dashboard: a question, a few bars, a verdict and the details behind it. The page is made from result files. No number is typed anywhere.

**Most tests need no code.** A benchmark of a new task appears by itself once its `result.json` is in the results folder, with the task's id as its name and a general sentence. To give it proper words, add one entry: to `infinitune/results/tests.yaml` if it belongs to the project, or to a `results_registry.yaml` next to the results if it is yours.

## Worked example

The numbers below are made up to show the shape of the files. Put both files in an empty folder, outside `reports/`.

`result.json`, as `infinitune bench run` writes it (only the fields the dashboard needs):

```json
{
  "preset": "tickets-distilgpt2",
  "task": "tickets",
  "status": "ok",
  "seed": 42,
  "model": "distilgpt2",
  "n_eval_rows": 500,
  "evaluation": {
    "primary_metric": "accuracy",
    "tuned": {"accuracy": {"status": "ok", "value": 0.84, "ci95": [0.81, 0.87]}},
    "base_fewshot": {"accuracy": {"status": "ok", "value": 0.41, "ci95": [0.37, 0.45]}},
    "paired_comparison_vs_fewshot": {"delta_tuned_minus_base": 0.43, "ci95": [0.38, 0.48], "n": 500, "higher_is_better": true}
  }
}
```

`results_registry.yaml`:

```yaml
tests:
  - id: tickets
    kind: eval                       # a fine-tuned model against a prompted one
    group: quality
    match: {task: tickets}           # which runs belong to this test
    short: Tickets                   # the tab
    name: Support ticket routing
    dataset: Example tickets
    question: Which team should this ticket go to?
    model: DistilGPT-2, 82M parameters
    metric: {key: accuracy, label: Accuracy, format: percent, higher_is_better: true, scale_max: 1}
    main_baseline: base_fewshot
    baseline_label: Prompted
    summary:                         # one sentence per verdict; {names} are filled from the files
      clear_gain: "Fine-tuning took the model from {prompted} to {tuned} of tickets sent to the right team."
    points:
      - {title: The prompted model was weaker., text: "With examples in the prompt it scored {prompted_min} to {prompted_max}.", when: [clear_gain]}
    limits:
      - Says nothing about tickets written in other languages.
```

Then:

```bash
python -m infinitune.cli ui --results /path/to/that/folder
```

The Overview gains a "Support ticket routing" row marked "Clear gain, one run", and Tests gains a "Tickets" tab. An open page picks up changed files within a few seconds. `python -m infinitune.cli results summary /path/to/that/folder` prints the same verdict as text.

## The rules an entry follows

- **The verdict is computed, never written.** For `eval` it comes from the paired comparison of each run with the baseline, and from `simple_baseline` if one is named. Words go under `summary`, by verdict; the verdicts are listed at the top of `tests.yaml`.
- **A sentence with a number that nothing computes is left out**, not shown with a gap. The names you can use are the ones filled in `build_eval` (`infinitune/results/tests_view.py`): `prompted`, `tuned`, `simple`, `prompted_min`, `prompted_max`, `simple_min`, `simple_max`, `n_runs_many`, `spread`, `min_gain` and the others there.
- **Settings are only compared on the same test items.** A run that differs in model, dataset or number of test rows is shown but not compared.
- **A published score** goes under `references:` with its source.
- To stop saying a thing is missing, or to plan a run, see `infinitune/results/next_tests.yaml`.

## A new kind of test

`eval`, `gate`, `stream`, `clean_stream`, `delivery`, `speed`, `repro` and `serving` exist. A test with `hide_until_measured: true` stays off the page until a result can be judged; until then only "Next tests" names it. A `gate` test with a `curve` block takes its words from that block once the graded-damage study (`gate_curve`) is loaded, and the earlier studies stay in its details. A new kind needs a `build_<kind>` function in `tests_view.py` that returns the verdict, the bars and the values, and its Advanced sections in one of the `infinitune/service/static/results-*.js` files (`ITR.addSection`). A new file format needs a reader in `extractors.py`; until then its table is listed on Data, where it can be drawn and downloaded.
