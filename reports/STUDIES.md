# Studies: promotion gate on real fine-tunes, training speed and memory, serving and load tests

Generated from `reports/studies/index.jsonl` by `infinitune bench ingest`; do not edit by hand. Each section links to the original result file (per-cycle decisions, per-round measurements, the full config and environment).

## Promotion-gate cycles: 2026-12-09 Colab T4 session F: first real promotion-gate cycles (16 cycles, IMDb + DistilGPT-2 + LoRA) [3d9262c1ea751445](studies/3d9262c1ea751445/gate_result.json)

Hardware Tesla T4; code `14f6651f9e945d9fe269191e592887844142e29b`; status ok; wall 1071 s.

distilgpt2 + LoRA on IMDb; 1440 fresh rows per cycle, 500 trusted test reviews; first model promoted over base: True.

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta |
|---|---|---|---|---|---|---|---|
| no damage | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.866 | 0.880 | -0.014 |
| 10% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.849 | 0.880 | -0.031 |
| 25% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.775 | 0.881 | -0.105 |
| 50% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.530 | 0.881 | -0.351 |
| only 15 training steps | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.305 | 0.880 | -0.575 |

## Promotion-gate cycles: 2026-12-10 Colab T4 session G: gate cycles rerun with per-example scores and margin sweep (same seed 42 as session F) [da5247aa9d276dca](studies/da5247aa9d276dca/gate_result.json)

Hardware Tesla T4; code `67f262d1d24dad4164094caa183cc383ef700588`; status ok; wall 990 s.

distilgpt2 + LoRA on IMDb; 1440 fresh rows per cycle, 500 trusted test reviews; first model promoted over base: True.

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta |
|---|---|---|---|---|---|---|---|
| no damage | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.867 | 0.880 | -0.013 |
| 10% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.851 | 0.880 | -0.029 |
| 25% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.782 | 0.881 | -0.098 |
| 50% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.535 | 0.881 | -0.346 |
| only 15 training steps | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.303 | 0.880 | -0.577 |

Same trained candidates, other non-inferiority margins (offline re-decisions on the recorded per-example scores; the run used 0.0):

| damage | cycles | margin 0.0 | margin 0.01 | margin 0.02 | margin 0.03 | margin 0.05 |
|---|---|---|---|---|---|---|
| no damage | 3 | 0 promoted | 0 promoted | 1 promoted | 2 promoted | 2 promoted |
| 10% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 2 promoted |
| 25% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| 50% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| only 15 training steps | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |

## Promotion-gate cycles: 2026-12-11 Colab T4 session H: gate confirmation, margin 0.03 fixed in advance, seed 43, 5 cycles per level [381cc023a73650fe](studies/381cc023a73650fe/gate_result.json)

Hardware Tesla T4; code `a9e10dd57799485d63677cb933184c53df8d2e3e`; status ok; wall 1848 s.

distilgpt2 + LoRA on IMDb; 1440 fresh rows per cycle, 500 trusted test reviews; first model promoted over base: True.

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta |
|---|---|---|---|---|---|---|---|
| no damage | 5 | 4 | 1 | 0.80 [0.38, 0.96] | 0.864 | 0.870 | -0.006 |
| 10% of labels flipped | 5 | 1 | 4 | 0.20 [0.04, 0.62] | 0.849 | 0.870 | -0.022 |
| 25% of labels flipped | 5 | 0 | 5 | 0.00 [0.00, 0.43] | 0.794 | 0.870 | -0.076 |
| 50% of labels flipped | 5 | 0 | 5 | 0.00 [0.00, 0.43] | 0.512 | 0.870 | -0.358 |
| only 15 training steps | 5 | 0 | 5 | 0.00 [0.00, 0.43] | 0.536 | 0.871 | -0.335 |

Same trained candidates, other non-inferiority margins (offline re-decisions on the recorded per-example scores; the run used 0.03):

| damage | cycles | margin 0.0 | margin 0.01 | margin 0.02 | margin 0.03 | margin 0.05 |
|---|---|---|---|---|---|---|
| no damage | 5 | 0 promoted | 0 promoted | 2 promoted | 4 promoted | 5 promoted |
| 10% of labels flipped | 5 | 0 promoted | 0 promoted | 0 promoted | 1 promoted | 3 promoted |
| 25% of labels flipped | 5 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| 50% of labels flipped | 5 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| only 15 training steps | 5 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |

## Training speed and memory vs plain HF Trainer: 2026-12-11 Colab T4 session I: training speed and memory vs plain HF Trainer (60 steps, 2 alternating rounds) [a013e957618e75d5](studies/a013e957618e75d5/throughput_result.json)

Hardware Tesla T4; code `83fb92367df6ff85fa01b39a257ba6bf3c6358f9`; status ok; wall 496 s.

60 optimiser steps, 2 alternating round(s); same weights, rows and adapter, only the training loop differs.

| preset | model | batch x accum | system | tokens/s (median) | peak GPU GB | speed ratio | memory ratio |
|---|---|---|---|---|---|---|---|
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | hf_trainer | 2785 | 5.75 |  |  |
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | infinitune | 2909 | 5.32 | 1.04 | 0.92 |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | hf_trainer | 2222 | 8.67 |  |  |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | infinitune | 1993 | 9.57 | 0.90 | 1.10 |

## Training speed and memory vs plain HF Trainer: 2026-12-12 Colab T4 session J: training speed with a third system, the executor with autocast on [84afa2cef82ca911](studies/84afa2cef82ca911/throughput_result.json)

Hardware Tesla T4; code `bee373808b0b59d7e80b07b8bc33923a949a189f`; status ok; wall 665 s.

60 optimiser steps, 2 alternating round(s); same weights, rows and adapter, only the training loop differs.

| preset | model | batch x accum | system | tokens/s (median) | peak GPU GB | speed ratio | memory ratio |
|---|---|---|---|---|---|---|---|
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | hf_trainer | 2808 | 5.75 |  |  |
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | infinitune | 2998 | 5.32 | 1.07 | 0.92 |
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | infinitune_autocast | 2912 | 5.91 | 1.04 | 1.03 |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | hf_trainer | 2434 | 8.67 |  |  |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | infinitune | 2258 | 9.57 | 0.93 | 1.10 |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | infinitune_autocast | 2592 | 8.56 | 1.07 | 0.99 |

## Classical baselines (TF-IDF + logistic regression) against the tuned runs: 2026-12-23 CPU: IMDb bag-of-words baseline on the tuned runs' 1,000 reviews (test 2a) [6047dad83a332f4e](studies/6047dad83a332f4e/baselines_result.json)

Hardware CPU; code `d630a7381abbec063578676ead8b260ddc8b0657`; status ok; wall 347 s.

No automatic verdict; read the table with the report.

| system and test set | n | accuracy | macro-F1 |
|---|---|---|---|
| IMDb lr_random_16000_rows_draw42 on eval_1000 | 1000 | 0.913 | 0.913 |
| IMDb lr_random_16000_rows_draw42 on full_test | 25000 | 0.900 | 0.900 |
| IMDb lr_random_16000_rows_draw43 on eval_1000 | 1000 | 0.909 | 0.909 |
| IMDb lr_random_16000_rows_draw43 on full_test | 25000 | 0.901 | 0.901 |
| IMDb lr_random_16000_rows_draw44 on eval_1000 | 1000 | 0.911 | 0.911 |
| IMDb lr_random_16000_rows_draw44 on full_test | 25000 | 0.901 | 0.901 |
| IMDb lr_all_25000_rows on eval_1000 | 1000 | 0.921 | 0.921 |
| IMDb lr_all_25000_rows on full_test | 25000 | 0.906 | 0.906 |

Full report: `report.md` next to the result file.

## Test 8 check: can HuffPost support anchor-only damage: 2026-12-23 CPU: anchor-only damage check from the saved HuffPost held-out sets (test 8 step 1) [9b5c2684f47a2e8f](studies/9b5c2684f47a2e8f/anchor_check_result.json)

Hardware CPU; code `d630a7381abbec063578676ead8b260ddc8b0657`; status ok; wall 1 s.

Verdict: **NOT POSSIBLE ON THIS DATA**.

| damaged category | anchor share | fresh share | monitor share | anchor / fresh | verdict |
|---|---|---|---|---|---|
| TRAVEL | 0.413 | 0.169 | 0.164 | 2.4 | NOT POSSIBLE ON THIS DATA |

Full report: `report.md` next to the result file.
