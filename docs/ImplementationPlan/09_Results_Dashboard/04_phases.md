# 04. Phases

Every phase: branch from current `main`, one pull request, page usable afterwards. Read the README rules first. "Spec 02 §4" means section 4 of `02_design_spec.md`.

New page files (all flat in `infinitune/service/static/`):

| File | Holds | Phase |
|---|---|---|
| `results2.html` → `results.html` | Shell | 3, renamed in 9 |
| `results2.css` → `results.css` | Tokens and all styles | 3, renamed in 9 |
| `results-core.js` | Route parsing, state, formatting, safe element builder, data loading, live refresh | 3 |
| `results-stats.js` | Paired difference, Holm. No page access, so Node can test it | 3 (empty shell), 5 |
| `results-charts.js` | Chart functions | 3, then as needed |
| `results-pages.js` | Overview, test page, all on one page | 4 |
| `results-compare.js` | Configurations section | 5 |
| `results-quality.js` | Advanced sections for the four model tests, answer reader | 6 |
| `results-system.js` | Advanced sections for gate, stream, delivery, speed | 7 |
| `results-data.js` | Next tests, Data | 8 |

Each file is a classic script that adds to one global, `ITR`. No ES modules: the offline export inlines `<script src="/static/…">` tags and modules would not resolve there.

---

## Phase 0. Fix wrong figures on the current page

**Goal:** nothing on the current page misleads while the new one is built.
**Read:** `01_findings.md` §2, `03` §9. **Files:** `extractors.py`, `registry.yaml`, `readers.py`, `results.js`, `pyproject.toml`, `tests/test_results_dashboard.py`.

1. Add the `stream_windows` table. Change the stream chart's shading to use it. Keep `damaged_span` in the data; rename its label to "damage or its rollback distance".
2. Correct the axis label of the gain chart for E2E to ROUGE-L. Take labels from `metric_meta`, so that it cannot happen for another metric.
3. Mark the Kafka run's repeated arms with `duplicate_of` and leave them out of the arm table by default, with the note "Same decisions as the main run, delivered through Kafka".
4. Add the denominator note under every harmful / good table (`03` §5).
5. IMDb headline: tone neutral, and the word-count result in the title line, not only the subtitle.
6. Exclude `benchmark_runs/**` by default, with one entry in `warnings`-like `skipped` list: folder, file count, size, and how to include it. An explicit path given on the command line is never excluded.
7. Remove panels in which every value is zero; say it in the caption instead.
8. Add `results/*.yaml` to the package data in `pyproject.toml`. The built wheel lacks `registry.yaml` today, so an installed copy has no working results page. Build a wheel and list it to confirm.
9. Add `config_key`, `config_diff`, `eval_sha`, `scorer_version` and `has_rows` to `finetune_runs`. Key: overrides without `seed`, sorted by name, joined by commas, or `default`. Phases 1 and 2 both need these fields.

**Checks:** new tests: windows equal (1200, 1400), (1900, 2100), (2500, 2700) for each main seed; no duplicate arms in the default selection; a temporary folder with `benchmark_runs/x.json` is skipped, and is read when that folder is the root. All existing tests pass. `/results` screenshots before and after.
**Done when:** the shaded areas line up with the drops in the "no gate" line.

---

## Phase 1. Test summaries and verdicts (Python)

**Goal:** `bundle["tests"]` as in `03` §2, with verdicts from `03` §3.
**Files:** new `infinitune/results/tests_view.py`, new `infinitune/results/tests.yaml`, `bundle.py`, new `tests/test_results_tests_view.py`.

1. Write `tests.yaml` for the eight tests. Use the mock-up's names and questions. Write templates for every verdict each test could get, not only today's.
2. Write `build_tests(tables, facts, registry)`. One function per kind. Pure functions, no file reading.
3. Fill templates with the formatter that facts use. An unknown placeholder raises in tests and shows "not measured" in production.
4. Add the generic entry for unknown tasks and the merge for user files.
5. Build a wheel and check that `tests.yaml` is inside (phase 0 added the pattern).

**Checks:**
- The eight expected verdicts (`03` §3) and the table of values (`03` §6) on the repository data.
- One small made-up fixture for every verdict branch, with `fixture` in its name (they live in `tests/`, not in `infinitune/`).
- Removing any single table from the bundle never raises. It gives `not_measured`.
- No digits in `tests.yaml` sentences, except in names ("GSM8K", "GPT-2", "LoRA rank"), enforced by a test with an allow-list.
- Quick sentences: at most 45 words, none of the words banned in `02` §8.

**Done when:** `python -m infinitune.cli results summary reports` prints the eight tests with verdict and sentence.

---

## Phase 2. Row-level data and error analysis (Python)

**Goal:** scores, tags and examples as in `03` §8; slot errors as in §7.
**Files:** new `infinitune/results/rows.py`, `infinitune/service/app.py`, `static_export.py`, new `infinitune/eval/e2e_slots.py`, new `tests/test_results_rows.py`, `tests/test_e2e_slots.py`.

1. Row reader with the reference check, cache and warnings. Works for folders and for zips.
2. Tags: imdb length (under 150, 150 to 299, 300 or more words); e2e number of slots; gsm8k number of steps in the reference solution if the file has it, otherwise leave the tag out.
3. gsm8k failure types: no `####` number; arithmetic slip (a `<<a=b>>` step whose value is wrong); otherwise "wrong method or reading". Evaluate the arithmetic with a small parser for `+ - * / ( )` and numbers. **Never `eval`.**
4. imdb confusion table per run and system, including "other" for answers that are neither word.
5. The two endpoints, behind the same token as the rest. Unknown ids: 404 in the existing error shape.
6. Slot errors with hand-labelled check. This may be its own PR; the rest of the phase does not wait.
7. Add scores and capped examples to the export.

**Checks:** fixed points in `03` §6 (37/31, 40/28, 456/44/38/462, three length groups). A changed reference in one row removes that run and adds a warning. `../` in `run` gives 404. The parser rejects names and long input. The response for imdb is under 250 KB. Export under 5 MB.
**Done when:** both endpoints answer for all four tests, and Alpaca's examples answer with an empty list and a reason, not an error.

---

## Phase 3. Page shell, tokens, charts

**Goal:** an empty but finished frame at `/results-next`.
**Files:** `results2.html`, `results2.css`, `results-core.js`, `results-stats.js`, `results-charts.js`, `inter-latin.woff2`, `inter-LICENSE.txt`, `app.py` (route), `static_export.py`, tests.
**Read:** `02` §2, 3, 6, 7, 9, 10; mock-up `page.css`.

1. Route `/results-next` with the same token handling as `/results`. Check that the policy allows `font-src 'self'` through `default-src`.
2. Export: let `render_static` take the page name; inline the font as a `data:` address in the exported CSS. The served page keeps the file. A data address is fine in the export because it has no policy header.
3. Tokens, five type sizes, theme from the system setting, saved choice, no flash of the wrong theme (set it in a small first script file, not inline).
4. Router and state with a round trip: `parse(format(state))` equals `state`. Works at `file://`.
5. `h(tag, props, …children)` that only creates text nodes from strings. No `innerHTML` in the new files; a test looks for it.
6. Charts: bars, interval dots, lines, 2×2 table, dot strip. Redraw on container resize. Tooltip on hover, focus and tap. `asTable()` for each.
7. A hidden address, `#/dev/charts`, that draws every chart with fixture data: normal, one value, no value, long names, negative values. It is the page to photograph.

**Checks:** existing policy tests extended to the new page; `node --check` on each script; Node tests for the router and formatters (skip when Node is absent, as the current test does); chart page screenshots at 1280 and 390 px in both themes, with no overlapping text.
**Done when:** the frame loads in the browser and as an exported file, with an empty console.

---

## Phase 4. Overview, Quick test pages, all on one page

**Goal:** a visitor can use the whole site in Quick mode.
**Files:** `results-pages.js`, CSS. **Read:** `02` §4, 7, 8; mock-up.

1. Overview from `bundle.tests`. Groups with no tests are left out.
2. Test page in Quick. The example is the first of the `fixed` or `helped` group in the fixed shuffle; its label is "One example that training fixed, chosen at random". Next to it a link: "See ones it broke".
3. All on one page. Advanced sections stay closed and draw when opened.
4. "How this was measured" and limits in Advanced for every kind.
5. States: loading, empty, partial, error.

**Checks:** heights at 1280 px: Overview at most 2,900 px, each Quick test page at most 1,800 px. Overview at most 600 words. No banned words in the rendered Quick text (Playwright, run locally; add to CI only if the browser is already available there). Bars start at zero. The summary on screen equals the bundle's.
**Done when:** Rohan has seen Overview and two Quick pages, and has no blocking comment. This is the one planned review stop. Continue with 5 to 8 while waiting.

---

## Phase 5. Configurations: view one, compare several

**Goal:** request 8. **Files:** `results-stats.js`, `results-compare.js`. **Read:** `03` §4, 6; `02` §7.

1. `ITR.stats.paired(a, b, threshold)` and `ITR.stats.holm(ps)`; normal distribution function with error under 1e-7.
2. Chips for every configuration of the test. One selected: its own summary, with settings and runs. Two to four: comparison. At four, other chips are disabled with the reason in their tooltip.
3. Baseline: `default` if selected, else the first picked. "Use as baseline" in each row's menu.
4. Table: configuration, interval dots with a shared axis, average, difference with interval and "clear" or "could be chance", better / worse, runs, minutes, memory. On a phone each configuration becomes a block, not a wide table.
5. Clicking better / worse opens the answers with that pair and group.
6. Settings that differ, training loss overlay, link that keeps the selection.
7. Default selection when nothing is picked: `default` alone in Advanced, with a line that says how many others can be added.
8. "Compare all" for a test: every configuration's difference from the baseline in one interval-dot chart, sorted by setting and not by result.

**Checks:** Node test against all 12 rows in `03` §6. A pair without rows shows a difference and no interval. A pair with a different `eval_sha` shows no difference. Colours stay when another configuration is removed. Addresses restore the exact view.
**Done when:** the 12 rows match and a copied address opens the same comparison offline.

---

## Phase 6. Advanced sections for the four model tests

**Files:** `results-quality.js`. **Read:** `02` §5, `03` §5, 7, 8.

1. The sections of `02` §5 for imdb, e2e, gsm8k and alpaca. A section without data is left out; if it is planned, one line says so.
2. Answer reader: groups with counts, 10 at a time, search in the loaded page, one row's answers from every run side by side, row number in the address. Highlight what differs from the expected text for E2E (missing slot values) and the final number for GSM8K. Texts keep their line breaks.
3. gsm8k: a two by two count of prompted right or wrong against tuned right or wrong, before any chart. Then "This test could only notice changes of about 7.7 points", computed.
4. alpaca: a visible "What this does not show" section.
5. Published reference values where they exist, in the text and never as a bar beside ours: LoRA paper (GPT-2 medium, BLEU 70.4, ROUGE-L 71.8), Qwen2.5-0.5B GSM8K 41.6. State that the protocol differs. Store them in `tests.yaml` under `references:` with a source link; they are the only numbers allowed there.

**Checks:** a model output containing `<img src=x onerror=…>` appears as text. Counts agree with phase 2. Nothing is drawn for closed sections.
**Done when:** a reviewer can go from "91.8%" to a wrong answer and its source file in three clicks.

---

## Phase 7. Advanced sections for stream, gate, delivery, speed

**Files:** `results-system.js`, `tests.yaml`. **Read:** `02` §5, 8; `03` §5, 9; `docs/ImplementationPlan/PREREG-gate-stream*.md`.

1. Stream accuracy over time: one panel per run, policies A, C and D, damage windows shaded and named by kind. A run picker switches between the first experiment and the confirmation; they are never averaged together.
2. "Did it forget?": accuracy on the old test set, same x axis. The strict check stays near .84 because it kept the first model; the no-check model ends near .65 to .72. Say both.
3. Accepted and refused: per policy, harmful accepted of harmful offered and good refused of good offered, with the denominator note.
4. Predictions: plain sentence, then the registered wording, then measured values per seed, then "Did not hold". Plain sentences are new text: have Rohan confirm that they mean the same.
5. Drift: accuracy by year for the model trained on 2012 and for the one trained on recent data.
6. Gate: one dot per update with its interval and the margin line. Confirmation study first, earlier margin-0 studies behind a button with the reason they refused everything.
7. Delivery: checks V0 to V7b in plain words with the technical text on request; version timeline; response time strip with p50, p95 and p99; the sentence "This run had one swap, so swap cost is not measured".
8. Speed: each timed round as a dot, ratio to the reference, memory; what made the stream run faster, labelled "same result" only when the adapter distance is 0; memory estimate against measurement.

**Checks:** values equal the current page for the same facts. Smoke runs are not counted in delivery. The registered wording is byte-identical to the data.
**Done when:** every chart on the old page for these four topics is present, or listed in the PR with the reason it was dropped.

---

## Phase 8. Next tests and Data

**Files:** new `infinitune/results/next_tests.yaml`, `results-data.js`, `tests_view.py`. **Read:** `05_next_tests.md`.

1. `next_tests.yaml`: id, question, why it matters, what it changes on this page, hardware, time estimate, command or campaign, status (`ready`, `to_build`, `idea`), depends on, `done_when` (a table and filter). When `done_when` matches loaded results the entry moves to "Done" with a link to its test. Statuses otherwise never change by themselves.
2. Page: groups "Ready to run", "Needs building first", "Ideas", "Done". Ready entries have a copy button for the command.
3. "What we do not claim" from the registry's `not_claimable`, and `not_run` folded into the entries above so that nothing is listed twice.
4. Data, tab Runs: sortable, filterable table of ledger runs including quick and old-protocol ones, with an Open link to the test and configuration. Tab Tables: today's Explore, tables loaded on demand. Tab Files: sources, checksums, warnings, skipped folders, upload, folder, reset.
5. Move raw tables out of `/api/results` into `/api/results/table?name=`. The export keeps the tables that the pages use and drops the generic ones above 200 KB, naming them.
6. CSV and JSON download for each table, made in the browser.

**Checks:** a fixture result of the right kind moves an entry to Done. Upload, folder and reset tests pass against the new page. `/api/results` under 1 MB.
**Done when:** nothing in the old Runs, Explore and Sources views is unreachable.

---

## Phase 9. Polish, switch over, remove the old page

1. Motion as in `02` §9, reduced motion, live refresh that keeps scroll, selection and open sections and shows "New results loaded" quietly.
2. Accessibility pass (`02` §10) with the keyboard only, then with a screen reader if available. Run axe through Playwright locally; no serious findings.
3. Phone, 200% zoom, print, forced colours, Safari and Firefox.
4. Parity list. Each item is present or dropped with a reason: headline facts; 22 charts by id (`ft_vs_baselines`, `ft_gain`, `ft_ablations`, `ft_curves`, `gate_decisions`, `gate_rates`, `gate_margin_sweep`, `gate_sim`, `drift_probe`, `stream_served`, `stream_tradeoff`, `stream_why`, `stream_hypotheses`, `stream_table`, `live_checks`, `live_versions`, `speed`, `throughput_tps`, `throughput_mem`, `memory_fit`, `truncation`, `metric_check`); insights; not run; not claimed; user registry; upload, folder, reset; live refresh; export; token.
5. Swap: `/results` serves the new page, `/results-next` redirects there, old `#story` style addresses go to Overview. Rename files. Delete the old scripts and unused registry sections. Check that `charts.js` is not used by the main app before deleting it.
6. User registries written for the old page (`charts`, `facts`) still work: their charts appear on a generic test page or on Data.
7. Docs: README lines, context document section 4.17, how to add a test (one page, with a worked example), this folder's status table. Rebuild the offline copy.
8. Five people, one minute each with Overview, then three questions: What was tested? What worked? What did not? At least four should answer all three. Rohan finds the people. Fix what they stumble on.

**Done when:** the full test suite passes on all CI jobs, budgets in `02` §9 are measured and written in the PR, and Rohan has approved the swap.
