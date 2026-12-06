# Change log: what was changed, and what it did to the numbers

Only entries with a measured before/after are listed with numbers; each links to the file the numbers come from. Add a line here whenever a change is made
that could move a result, then ingest the next run with `infinitune bench ingest <zip> --label "<this change>"` so `RESULTS.md` shows the effect.

| date | change | effect (measured) | evidence |
|---|---|---|---|
| 2026-12-03 | v1 evaluators truncated long IMDb prompts on the right and dropped the task cue | the v1 re-score of run10 (0.8265) is reproduced exactly by right truncation; with left truncation the same adapter scores 0.9055 on 4,000 test rows | `reports/measured/run10_truncation_check.json` |
| 2026-12-03 | response-only (completion-only) loss in the executor | memory/speed comparison on distilgpt2, CPU | `reports/measured/executor_response_only_on.json`, `executor_response_only_off.json` |
| 2026-12-03 | padded-length term added to the memory estimator | median error 3.3% on 6 CPU cases (not an independent test) | `reports/measured/probe_estimate.json`, `probe_estimate_before_padded_seq.json` |
| 2026-12-03 | BLEU, chrF, BERTScore implemented | identical to sacreBLEU (BLEU, chrF); BERTScore within 1e-8 of `bert-score` for one encoder | `reports/measured/text_metric_crosscheck.json` |
| 2026-12-03 | promotion gate simulated | false promotion at most about 5% on ties and regressions; power low at small n | `reports/measured/gate_operating_characteristics.json` |
| 2026-12-05 | first full-size runs on a Colab T4 (fp16 + GradScaler), code `0952b5c` | first GPU numbers: see `RESULTS.md`; fit estimator over-predicted peak GPU memory by 1.5-2.9x | `reports/ledger/runs.jsonl`, `reports/measured/colab_t4_2026-12-05/` |
| 2026-12-05 | GSM8K scorer cut at a run-on "Question:" | effect on the base score NOT yet measured (GSM8K not re-run) | `infinitune/bench/tasks.py` |
| 2026-12-05 | protocol v2: few-shot base baseline, run-on output cutting, config and environment capture, seed and ablation support | NOT yet measured on a GPU; the first run to use it will show in RESULTS.md with 'what differed' | `infinitune/bench/` |
| 2026-12-06 | first run of protocol v2 on a T4 (code `56b16db`): few-shot base baseline, run-on output cutting, full config capture | IMDb tuned 0.9190 and E2E tuned ROUGE-L 0.5138 reproduce the first run exactly (same seed, same data); GSM8K zero-shot base 0.0133 -> 0.0533 once run-on text is cut; tuned GSM8K 0.3500 -> 0.3433 (cutting affects some tuned outputs too); GSM8K tuned vs 4-shot base: +0.0033, CI [-0.050, +0.057] (no difference); Alpaca tuned loss 1.3795 -> 1.3702 because the seed-42 training rows changed | `reports/RESULTS.md`, `reports/raw/` |
