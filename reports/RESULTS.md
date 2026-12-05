# Benchmark results

Generated from `reports/ledger/runs.jsonl` by `infinitune bench ledger`; do not edit by hand. Every row links to the original result file kept in the ledger.
Numbers come from the result files as recorded. One run per row; intervals are 95% over evaluation-sample noise only (not training variance) unless a row says otherwise.
For loss metrics (Alpaca) the paired difference is on the negated loss, so a positive value means the tuned model is better. QUICK rows are 30-step smoke runs, not results.

## Latest full-size result per preset

| preset | hardware | n | primary metric | tuned | base | paired diff [95% CI] | wall min | peak GPU GB | code | label |
|---|---|---|---|---|---|---|---|---|---|---|
| alpaca-qwen0.5b | Tesla T4 | 300 | heldout_loss | 1.3795 [1.3053, 1.4537] | 1.5512 | +0.1717 [+0.1462, +0.2026] | 6.0 | 9.662 | `0952b5c` | First Colab T4 run |
| e2e-gpt2-medium | Tesla T4 | 400 | rouge_l | 0.5138 [0.4989, 0.5287] | 0.1873 | +0.3265 [+0.3116, +0.3409] | 7.8 | 5.731 | `0952b5c` | First Colab T4 run |
| gsm8k-qwen0.5b | Tesla T4 | 300 | numeric_answer_accuracy | 0.3500 [0.2982, 0.4056] | 0.0133 | +0.3367 [+0.2800, +0.3900] | 18.6 | 9.647 | `0952b5c` | First Colab T4 run |
| imdb-distilgpt2 | Tesla T4 | 1000 | accuracy | 0.9190 [0.9004, 0.9344] | 0.0000 | +0.9190 [+0.9020, +0.9360] | 6.7 | 1.959 | `0952b5c` | First Colab T4 run |

## History (oldest first; 'change' is the tuned primary metric versus the previous run of the same preset on the same hardware)

### alpaca-qwen0.5b

| entry | when ingested | kind | status | hardware | seed | tuned | base | change | tok/s | wall min | code | label / tags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [493ff28a6802a3ba](ledger/artifacts/493ff28a6802a3ba/result.json) | 2026-12-05 | full | ok | Tesla T4 | 42 | 1.3795 | 1.5512 | - | 1272 | 6.0 | `0952b5c` | First Colab T4 run #colab-t4 #first-run |

### e2e-gpt2-medium

| entry | when ingested | kind | status | hardware | seed | tuned | base | change | tok/s | wall min | code | label / tags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [26a5a13b0f335b95](ledger/artifacts/26a5a13b0f335b95/result.json) | 2026-12-05 | full | ok | Tesla T4 | 42 | 0.5138 | 0.1873 | - | 2667 | 7.8 | `0952b5c` | First Colab T4 run #colab-t4 #first-run |

### gsm8k-qwen0.5b

| entry | when ingested | kind | status | hardware | seed | tuned | base | change | tok/s | wall min | code | label / tags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [71b013d718771c85](ledger/artifacts/71b013d718771c85/result.json) | 2026-12-05 | full | ok | Tesla T4 | 42 | 0.3500 | 0.0133 | - | 2012 | 18.6 | `0952b5c` | First Colab T4 run #colab-t4 #first-run |

### imdb-distilgpt2

| entry | when ingested | kind | status | hardware | seed | tuned | base | change | tok/s | wall min | code | label / tags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [d855e694727407d7](ledger/artifacts/d855e694727407d7/result.json) | 2026-12-05 | full | ok | Tesla T4 | 42 | 0.9190 | 0.0000 | - | 12978 | 6.7 | `0952b5c` | First Colab T4 run #colab-t4 #first-run |

### imdb-distilgpt2:quick

| entry | when ingested | kind | status | hardware | seed | tuned | base | change | tok/s | wall min | code | label / tags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [86a5916cbd34b526](ledger/artifacts/86a5916cbd34b526/result.json) | 2026-12-05 | QUICK (smoke, not a result) | ok | Tesla T4 | 42 | 0.5500 | 0.0000 | - | 9523 | 0.4 | `0952b5c` | First Colab T4 run #colab-t4 #first-run |

