# 09. Results dashboard redesign: start here

Status: **built and merged: all ten phases, 0 to 9** (plan written 2026-12-23 against `main` at `a49a43b`, merged the same day). The checks that still need a person are listed under the status table.

This folder is the full plan for rebuilding the `/results` page. It is split so that an agent reads only what its phase needs.

| File | What it holds | Read it when |
|---|---|---|
| `README.md` | Goal, decisions, phase order, rules, status table | Always, first |
| [`01_findings.md`](01_findings.md) | What is wrong today, what labs do, where each decision comes from | You want the reason behind a rule |
| [`02_design_spec.md`](02_design_spec.md) | Screens, layout, tokens, charts, wording, motion, accessibility | Any phase that touches the page |
| [`03_metrics_and_data_spec.md`](03_metrics_and_data_spec.md) | Metrics per test, verdict rules, comparison maths, data shapes, known-good numbers | Any phase that touches data or numbers |
| [`04_phases.md`](04_phases.md) | Ten phases, each with files, steps, checks and "done when" | Read your phase in full |
| [`05_next_tests.md`](05_next_tests.md) | Future experiments: question, cost, decision rule | Phase 8, or when choosing what to run |
| [`mockup/mockup.html`](mockup/mockup.html) | Working mock-up of the main screens on the real result files. Open it in a browser | Before writing any page code |

## Goal

A person with no ML background understands what was tested and what came out in under a minute. A frontier-lab reviewer can go from any
claim to the interval, the configuration, the individual answers and the source file without leaving the page.

## What Rohan asked for, and where it is handled

| # | Request | Answer | Phase |
|---|---|---|---|
| 1 | Minimal, modern look | One column of ruled rows, no cards, one accent, five text sizes | 3, 4 |
| 2 | Quick and Advanced modes | One switch in the header, kept in the URL. Quick: verdict, one chart, three points, one example. Advanced: everything | 3 to 7 |
| 3 | Measure and present like a frontier lab | Verdicts computed from intervals, strong simple baselines, paired comparisons, answers you can read | 1, 2, 5, 6 |
| 4 | One page for all, or one test at a time, each on its own metrics | `Tests` has a tab per test plus "All on one page". Every test type has its own modules | 4, 6, 7 |
| 5 | Not cluttered; right graphs and animation | At most one chart per question. Motion only explains a change | 4, 9 |
| 6 | Research how labs present results | `01_findings.md`, section 3 | done |
| 7 | Future tests section | `Next tests` page fed by a file; an entry closes itself when its result lands | 8 |
| 8 | Same task, different configurations: view one or compare several | `Configurations` section inside each test, with a baseline and row-by-row differences | 2, 5 |
| 9 | Things not mentioned | Section "Added beyond the request" below | all |

## Decisions already made (do not reopen them inside a phase)

1. **Four places only:** Overview, Tests, Next tests, Data. Comparing configurations lives inside a test, not on its own page: the question
   "which settings are better?" only makes sense for one test.
2. **Plain JavaScript, no framework, no build step.** The page has a strict content security policy, ships inside a Python package and must export to a
   single offline HTML file. Eight screens do not justify a toolchain.
3. **Numbers and verdicts are computed in Python** (`tests_view.py`), so they are unit-tested. The page only draws them. The one exception is the
   difference between two configurations the reader picks, which must also work offline; it is JavaScript and is tested against Python's answers.
4. **No number is typed into a text file.** Sentences are templates filled from computed facts, as in today's registry.
5. **Verdicts can be negative.** The page says "No clear change" and "The planned design did not win" as plainly as "Clear gain".
6. **Build beside the old page.** New page at `/results-next` until phase 9, then swap. `main` works after every phase.
7. **Present mode goes away.** Quick mode does its job. Upload, folder loading, live refresh and the offline export stay.

## Phase order

```
0 Fix wrong figures ─┬─ 1 Test summaries and verdicts ─┬─ 4 Overview and Quick ─┐
                     ├─ 2 Row-level data ──────────────┼─ 5 Configurations ─────┤
                     └─ 3 Page shell and charts ───────┘   6 Advanced: models ───┼─ 9 Polish, switch over, delete old
                                                           7 Advanced: stream ───┤
                                                           8 Next tests, Data ───┘
```

Phases 1, 2 and 3 can run in parallel after 0. Phase 4 needs 1 and 3. Phase 5 needs 2 and 3. Phase 6 needs 2, 3 and 5. Phases 7 and 8 need 1 and 3.
Each phase is one pull request. Running the new experiments in `05_next_tests.md` is separate and does not block any phase.

| Phase | Status | PR | Notes for the next agent |
|---|---|---|---|
| 0 Fix wrong figures | done, merged | #29 | See "Notes from phase 0" below |
| 1 Test summaries and verdicts | done, merged | #31 | `bundle["tests"]` also has `short`, `caption`, `src` and per bar `text`. Run settings are in `finetune_runs.settings`. Speed judges `infinitune_autocast` |
| 2 Row-level data | done, merged; slot errors (step 6) came later in #40 | #32 | `rows.RowStore`; offline copy has `bundle["rows"][test]` with `scores`, `run`, `examples`. Scores also carry `failure` (gsm8k) and `confusion` (imdb) |
| 3 Page shell and charts | done, merged | #33 | `ITR.views[place](state)` draws a screen; `ITR.charts.figure({draw, table})`. `#/dev/charts` is the page to photograph |
| 4 Overview and Quick | done, merged | #34 | `ITR.addSection({id, title, order, applies, draw})` adds an Advanced section |
| 5 Configurations | done, merged | #35 | Holm p for e2e `label_masking=False` is 0.344 from the unrounded rows; the spec's 0.339 came from rounded intervals (the test reproduces both). Comparison maths: `ITR.stats.compare(scores, seeds, runIds, baseRunIds)` |
| 6 Advanced: model quality tests | done, merged | #36 | E2E "Which facts go missing" is filled by #40 (`eval/e2e_slots.py`: 374 of 378 decisions match 60 hand labels, 368 on the first run; labels by an AI agent, not yet checked by a person); GSM8K by number of steps is not shown (no reference solutions saved). Sections use `ITR.addSection`; the answer reader keeps run, vs, group and row in the address |
| 7 Advanced: stream, gate, delivery, speed | done, merged | #37 | Plain words for policies, predictions and delivery checks are in `tests.yaml` under `text:`. Sections are in `results-system.js`. `truncation`, `metric_check` and `gate_sim` go to the Data page; `stream_tradeoff` and `stream_why` are dropped. `C.table(head, rows, words, stack)` stacks wide tables on a phone |
| 8 Next tests and Data | done, merged | #38 | `/api/results` now sends only the tables in `bundle.PAGE_TABLES` (634 KB); add a table there when a page starts drawing it. `?full=1` is what the old page asks for, and `/api/results/table?name=` gives one table. B1, B3, B5, B6 and the ideas have no `done_when`, so they never move to Done by themselves |
| 9 Polish and switch over | done, merged | #39 | `/results` is the new page and `/results-next` redirects to it. Not verified: Safari, Firefox, a screen reader. Step 8 (five people, one minute each) is Rohan's. `charts:` and `facts:` from a user `results_registry.yaml` are drawn on Data, Tables. See `docs/Dashboard_How_To_Add_A_Test.md` |

### Still to be checked by a person

- The six plain-language sentences for the registered predictions (`tests.yaml`, `text:`, phase 7).
- The 60 restaurant answer labels behind "Which facts go missing" (`tests/fixtures/e2e_slots_labelled.jsonl`, written by an AI agent).
- The page in Safari, in Firefox and with a screen reader.
- Phase 9 step 8: five people, one minute each.

Not shown because the data was never saved: GSM8K accuracy by number of solution steps (no reference solutions).

### Notes from phase 0

- `stream_windows` also holds seeds 46 and 47 of the confirmation run: the prep manifest planned them, they were never run.
- `stream_arms.duplicate_of` names the run a Kafka row repeats (4 rows: arms A to D of seed 42). "Same decisions" is judged on the
  counts and the served accuracy, because the main run ships no per-step decision file. E1 and E2 only ran through Kafka and are not marked.
- `01_findings.md` says 19 full runs have saved answers. The files hold 20 (the 11,800 rows it gives match).
- `finetune_runs.has_rows` comes from the paths of `predictions*.jsonl` seen while loading (`discover(..., row_files=...)`); the files are still not read.
- `bundle["skipped"]` lists folders not read (`benchmark_runs`). The new Data page (phase 8) must show it, as the Sources view does now.
- Registry keys added for the current page: `bands` (shaded windows from a table), `fold` (rows left out of a table), `{delta_label}` in `x_label`,
  `metric_meta.*.delta_label`. They can go with the old page in phase 9.
- The gain axis was also wrong on the ablation chart; both are fixed.

## Rules for every agent

1. Read this file, your phase in `04_phases.md`, and the spec sections it names. Open the mock-up. Then read the code you will change: line numbers move.
2. Check that the phases yours depends on are merged. If not, stop and say so.
3. **Never invent, round up or hard-code a result.** If a value is missing, show "not measured". If a number in this plan disagrees with the files, the files win; report the difference.
4. Do not change files under `reports/`. They are evidence.
5. Do not change the wording of pre-registered hypotheses or their pass or fail.
6. No inline `style=` or `<script>` code in the served page: the content security policy blocks it. Set colours and sizes through classes or `element.style` in script.
7. Text from result files goes in through `textContent` or the escape helper. Model outputs contain HTML.
8. Static files sit directly in `infinitune/service/static/` with a flat name. `/static/{name}` serves one path segment and the package data pattern is `service/static/*`, so subfolders are neither served nor shipped.
9. Before you open the PR: run `python tools/lint_fabrication.py` and `python -m pytest tests/test_results_*.py -q`, take screenshots at 1280 and 390 px in light and dark, **look at them**, and attach them to the PR.
10. Update the status table above in the same PR, with anything the next agent must know.
11. If a step cannot be done as written, do the smallest sensible thing, and record it in the status table. Do not widen the phase.

## Added beyond the request

- **Eight things the current page or its data get wrong or show misleadingly** (`01_findings.md` §2), most fixed first in phase 0. The largest: the shading for damaged data covers the whole second part of the stream chart, while damage was in three short windows.
- **Read the answers.** Saved model outputs exist for 19 full runs and the page never showed them.
- **A strong simple baseline next to every headline**, because IMDb's +38.6 points looks different beside a word-count classifier that also gets 91%.
- **Verdict rules**, so that the label changes by itself when new results arrive, and nobody has to remember to edit it.
- **Correction for many comparisons.** With 12 ablation comparisons, some differences look real by chance.
- **"How small a change could this test notice?"** shown beside null results.
- **Links that keep state**, so a comparison can be sent to someone.
- **Offline copy, phone layout, dark mode, keyboard and screen reader use, print.**
- **What we do not claim** stays on the page.

## Risks

| Risk | What we do about it |
|---|---|
| New result files change shape and the page breaks | Unknown files still load as plain tables on the Data page; a test with missing data renders "not measured", never an error (phase 1 fixtures) |
| Row-level data makes the page slow (about 24 MB of text) | Scores load with the test, texts only on demand, capped sample offline; budgets in `02_design_spec.md` section 9 |
| Comparing runs that are not comparable | A comparison key; mismatches show values but no difference (`03`, section 4) |
| Default seed-42 runs have no saved answers | Row comparisons use seeds 43 and 44 and say so; cheap rerun listed in `05` |
| Quick mode oversimplifies | Each Quick sentence has an exact Advanced counterpart; verdict rules are written down and tested |
| Someone reads intervals as covering training luck | Fixed sentence under every comparison; seeds always drawn as separate dots |
| Old page removed before the new one covers it | Parity checklist in phase 9 must be ticked first |
| Loading takes minutes on Rohan's laptop because of 1.6 GB of untracked runs | Phase 0 skips `benchmark_runs/` by default and says so on the Data page |
| Colours carry the meaning alone | Every coloured mark has a text label; verdicts have an icon and words |

## Commands

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"      # Windows: .venv\Scripts\activate
python -m infinitune.cli ui --results reports                                # prints the address with its token
python -m infinitune.cli results build reports --out /tmp/results.html        # offline copy
python -m pytest tests/test_results_*.py -q
```

Rebuild the mock-up only if you need to (it is a reference, not production code). `extract.py` takes the repo root, a bundle saved as JSON and an output path (`data.json`); `build.py` takes the path of the Inter font file.
