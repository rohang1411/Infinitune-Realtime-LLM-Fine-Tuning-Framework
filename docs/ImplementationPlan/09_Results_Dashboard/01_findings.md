# 01. Findings: today's page, the data, and how others do it

## 1. Today's page, measured

Measured on the offline export at 1440 px wide.

| | Today | Mock-up, Overview (1280 px) |
|---|---|---|
| Height | 13,278 px | 2,765 px |
| Words on screen | about 4,460 | about 530 |
| Charts | 33 | 8 small bar groups |
| Different font sizes | 24 | 8, to be cut to the 5 in the spec |
| Text elements under 12 px | 573 | 0 |
| Height on a phone (390 px) | 23,553 px, with a 320 px sticky header | about 4,700 px |

Why it looks bad:

1. Everything has the same weight: 8 equal number cards with coloured edges, then cards of dense text, then 22 chart cards. There is no first thing to read.
2. No separation between "what happened" and "how do you know". A newcomer meets intervals and arm names on the first screen.
3. Labels are internal names: "Colab T4 session F…", "A_no_gate", "arm C".
4. Labels collide in the main chart and the memory chart. Two panels contain only zeros.
5. Filters redraw everything at once, so you cannot see what changed.

## 2. Things that are wrong or misleading

W1 to W5 and W8 are fixed in phase 0 on the current page. W6 and W7 are handled by the new design (phases 1, 2 and 6).

| # | Problem | Evidence |
|---|---|---|
| W1 | **Damaged-data shading covers 17 of 21 checks.** `damaged_span` comes from `tainted_span`, which extends each window by the longest rollback distance, so three windows merge into one. The real windows are steps 1200–1400, 1900–2100 and 2500–2700. The ungated model's accuracy drops exactly there (seed 42: .73, .26, .40 at steps 1200, 1300, 1400) | `infinitune/streaming/analysis.py`, `tainted_windows`; `injection_schedules` in each `data/prep_manifest.json` |
| W2 | E2E gain axis says "accuracy in points"; the metric is ROUGE-L | `ft_gain` chart in `registry.yaml` |
| W3 | The Kafka run repeats seed 42 of the main run, and appears as if it were another run in the arm table | `stream_arms`: `kafka_run` 42 A, B, C, D equal `main_run` 42 |
| W4 | "Harmful updates promoted" has a different denominator for each arm, because harm is measured against the version that arm was serving. Without that note, 0 of 19 and 14 of 14 look like the same candidates | `arm_metrics` in `analysis.py` |
| W5 | IMDb +38.6 points is a green headline although a word-count classifier reaches 90.9% to 91.3% on the same reviews, and no interval separates the two | `classical_vs_tuned` table |
| W6 | The Alpaca result is a loss. It shows fit to the data's wording, not better answers | `07_Credibility_Tests.md`, test 10 |
| W7 | E2E slot check counts `familyFriendly` as missing in 121 of 221 cases because it looks for the literal words "yes" or "no" | `slot_value_rate` in `infinitune/bench/tasks.py` |
| W8 | **An installed copy of InfiniTune has no results page.** `infinitune/results/registry.yaml` is not in the built wheel, because the package data list names only `catalogs/*.yaml` and `service/static/*`. It works today only from a checkout or an editable install | Built a wheel from `a49a43b` and listed it |

## 3. How others present results, and what we take

| Source | What they do | What we take |
|---|---|---|
| [Anthropic, statistical approach to evals](https://www.anthropic.com/engineering/statistical-approach-to-model-evals) ([paper](https://arxiv.org/abs/2411.00640)) | Report the standard error, compare models on paired question-level differences, plan the sample size | Paired differences with 95% intervals; "smallest change this test could notice" |
| [Epoch AI benchmark hub](https://epoch.ai/benchmarks) | Short intro, one main chart, clear sub-pages, per-question logs, FAQ on error bars | Four places, one chart per question, answers one click away |
| [Artificial Analysis](https://artificialanalysis.ai) | Repeats one small chart format; says "higher is better" under the title; values on the bars | The same row layout for every test; direction stated; values printed |
| [Thinking Machines, LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) | Narrow text, few figures, captions that state the finding, ordered colour for rank | Findings as headings, ordered shades for ordered settings such as rank |
| Anthropic research pages | Large type, warm off-white, hairlines in place of boxes, lots of space | The visual base of the mock-up |
| [METR time horizons](https://metr.org/time-horizons/) | Raw data download, limitations and FAQ beside the chart | Source file and limits on every test |
| [Braintrust](https://docs.braintrust.dev/evaluate/compare-experiments), LangSmith, W&B compare views | One baseline, rows matched by input, clickable counts of better and worse, difference next to the value | The Configurations section |
| [Inspect log viewer](https://inspect.aisi.org.uk/log-viewer.html) | Sample list, filter by score, static bundle | "Read the answers", and offline support |
| [Nielsen Norman, progressive disclosure](https://www.nngroup.com/articles/progressive-disclosure/) | Two levels at most, clearly labelled | Quick and Advanced, and no third level |
| [Heer and Robertson, animated transitions](https://idl.uw.edu/papers/animated-transitions) | Animation helps when it links two states of the same data | Bars and dots move when the selection changes; nothing moves for decoration |

Nobody uses all of this in one place. Labs publish either a short article (easy to read, hard to inspect) or a log viewer (the reverse). The Quick and Advanced switch joins the two over the same data.

## 4. Data we have but do not show

- `reports/ledger/artifacts/<entry_id>/telemetry/predictions.jsonl` holds every answer for 19 full-size runs, 11,800 rows. Keys: `row`, `reference`, `tuned`, `base`, `base_fewshot`; each system has `score`, `output_raw`, `output_cut`. Alpaca has scores only, and no few-shot.
- **Missing** for the four default seed-42 runs and all first-protocol runs.
- All runs of a task use the same test rows (`config.eval_rows_sha`), so any two runs with saved rows can be compared row by row.
- 35 of 40 ledger rows carry the full `config`, so differences between configurations can be listed automatically.
- Kafka `client.jsonl` has `latency_ms` for each answer. Median 256 ms, 95th percentile 526 ms over 2,105 requests. One swap only, so nothing can be said about swap cost.

What the rows show:

- **IMDb:** the prompted model gives almost one answer. With seed 43 it says "positive" 989 times of 1,000; with seed 44 it says "negative" 946 times. 46 reviews are wrong in all 7 runs.
- **GSM8K:** training fixed 37 and broke 31 questions (seed 43), fixed 40 and broke 28 (seed 44). With 300 questions only a gain near 7.7 points would be noticed 80% of the time. The prompted base scores 33% to 36%; Qwen's report says 41.6%, so the scorer is under review (test 2b).
- **E2E:** gains hold in every seed (+.199, +.126, +.156 ROUGE-L), but the prompted base moves by .075 between seeds because the example set changes.
- **Ablations:** after correcting for many comparisons, four of twelve differ clearly from the default: 300 steps and learning rate 1e-4, on both IMDb and E2E, all worse. See `03`, section 6.
