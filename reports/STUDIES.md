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

## Alpaca tuned vs base, pairwise judge with position swap: 2026-12-24 run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out [4ef74e053954a4b9](studies/4ef74e053954a4b9/alpaca_judge_result.json)

Hardware NVIDIA L4; code `26b1557442b5f6b12b61acb2cf2945c79f145477`; status ok; wall 540 s.

Verdict: **BASE BETTER**.

| prompts | tuned wins | base wins | ties | inconsistent | tuned share of decisive [95% CI] | position consistency | verdict |
|---|---|---|---|---|---|---|---|
| 200 | 54 | 80 | 17 | 49 | 0.403 [0.324, 0.488] | 0.76 | BASE BETTER |

Full report: `report.md` next to the result file.

## Classical baselines (TF-IDF + logistic regression) against the tuned runs: 2026-12-24 run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out [d6cd7a533d0beb15](studies/d6cd7a533d0beb15/baselines_result.json)

Hardware NVIDIA L4; code `26b1557442b5f6b12b61acb2cf2945c79f145477`; status ok; wall 548 s.

No automatic verdict; read the table with the report.

| system and test set | n | accuracy | macro-F1 |
|---|---|---|---|
| IMDb lr_same_16000_rows on eval_1000 | 1000 | 0.912 | 0.912 |
| IMDb lr_same_16000_rows on full_test | 25000 | 0.899 | 0.899 |
| IMDb lr_all_25000_rows on eval_1000 | 1000 | 0.921 | 0.921 |
| IMDb lr_all_25000_rows on full_test | 25000 | 0.906 | 0.906 |
| HuffPost P1_trained_on_2012 on 2012 | 600 | 0.738 | 0.644 |
| HuffPost P1_trained_on_2012 on 2017 | 600 | 0.345 | 0.339 |
| HuffPost P2_trained_on_2016 on 2012 | 600 | 0.398 | 0.381 |
| HuffPost P2_trained_on_2016 on 2017 | 600 | 0.600 | 0.487 |

Full report: `report.md` next to the result file.

## Adapter propagation latency over many promotions: 2026-12-24 run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out [2f811bdb52effcba](studies/2f811bdb52effcba/propagation_result.json)

Hardware NVIDIA L4; code `26b1557442b5f6b12b61acb2cf2945c79f145477`; status ok; wall 1 s.

Verdict: **PASS**.

| phase (seconds) | p50 | p95 | max |
|---|---|---|---|
| transport | 8.74 | 8.87 | 8.92 |
| load | 1.39 | 1.68 | 1.89 |
| end to end | 10.15 | 10.44 | 10.64 |

Full report: `report.md` next to the result file.

## Continual learning on a clean stream: frozen, yearly, continual, gated: 2026-12-24 run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out [26db22aa93c4b313](studies/26db22aa93c4b313/clean_stream_result.json)

Hardware NVIDIA L4; code `26b1557442b5f6b12b61acb2cf2945c79f145477`; status ok; wall 4 s.

Verdict: **K1 DOES NOT HOLD**.

| arm | per seed | mean | promotions per seed |
|---|---|---|---|
| A_no_gate | 75.1 / 75.6 / 75.5 | 75.4 | 23 / 23 / 23 |
| C_two_set | 69.1 / 67.6 / 66.9 | 67.9 | 1 / 1 / 1 |
| D_fresh_only | 72.6 / 74.0 / 73.5 | 73.4 | 5 / 7 / 8 |
| S_frozen | 69.1 / 67.6 / 66.9 | 67.9 | 1 / 1 / 1 |
| Y_yearly | 72.9 / 73.5 / 72.9 | 73.1 | 5 / 5 / 5 |

Full report: `report.md` next to the result file.

## Fit checker memory estimate against measured peaks (held-out configs): 2026-12-24 run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out [894655ef725559d9](studies/894655ef725559d9/fit_accuracy_result.json)

Hardware NVIDIA L4; code `26b1557442b5f6b12b61acb2cf2945c79f145477`; status ok; wall 304 s.

Verdict: **FAIL**.

| set | config | status | predicted GB | calibrated GB | measured GB | error raw | error calibrated |
|---|---|---|---|---|---|---|---|
| calibration | gpt2-medium fp16 seq256 mb4 r8 | ok | 3.34 | - | 3.88 | - | - |
| calibration | Qwen2.5-0.5B bf16 seq256 mb4 r8 | ok | 5.34 | - | 4.72 | - | - |
| calibration | Qwen2.5-0.5B bf16 seq512 mb2 r16 | ok | 4.11 | - | 3.38 | - | - |
| calibration | gpt2-medium fp16 seq512 mb8 r16 | ok | 7.36 | - | 11.38 | - | - |
| held_out | Qwen2.5-0.5B bf16 seq1024 mb4 r16 | ok | 9.58 | 9.81 | 8.00 | 0.198 | 0.226 |
| held_out | Qwen2.5-0.5B bf16 seq1024 mb8 r32 ckpt | ok | 4.56 | 4.67 | 3.31 | 0.381 | 0.414 |
| held_out | gpt2-medium fp16 seq768 mb4 r64 | ok | 6.14 | 6.28 | 8.89 | 0.310 | 0.294 |
| held_out | Qwen2.5-1.5B bf16 seq512 mb2 r16 | ok | 8.65 | 8.86 | 7.58 | 0.141 | 0.168 |
| held_out | Qwen2.5-1.5B bf16 seq1024 mb4 r16 ckpt | ok | 6.02 | 6.16 | 4.52 | 0.332 | 0.364 |
| held_out | distilgpt2 fp16 seq512 mb16 r8 | ok | 3.86 | 3.96 | 5.10 | 0.242 | 0.224 |
| oom | Qwen2.5-3B fp32 seq2048 mb16 r64 | error | 208.59 | - | - | - | - |

Full report: `report.md` next to the result file.

## GSM8K scorer calibration against lm-eval-harness: 2026-12-24 run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out [4b44f87277c2404c](studies/4b44f87277c2404c/gsm8k_calibration_result.json)

Hardware NVIDIA L4; code `26b1557442b5f6b12b61acb2cf2945c79f145477`; status ok; wall 1321 s.

No automatic verdict; read the table with the report.

| scoring | accuracy | n |
|---|---|---|
| project | 0.368 | 1319 |
| strict | 0.362 | 1319 |
| flexible | 0.368 | 1319 |
| oracle | 0.446 | 1319 |
| lm_eval strict-match | 0.345 | 1319 |
| lm_eval flexible-extract | 0.354 | 1319 |

Full report: `report.md` next to the result file.

## Cheap alternatives against the continual LoRA on the same test rows: 2026-12-31 Windows laptop: cheap alternatives against the recorded continual LoRA [e4c97aa50ac332e8](studies/e4c97aa50ac332e8/baseline_race_result.json)

Hardware CPU; code `270e7998459a6dd769d4fd60e91dd72f6685cfb6`; status ok; wall 6 s.

Verdict: **A1 DOES NOT HOLD; A2 HOLDS**.

| method | equal-category per seed | mean | plain per seed | mean | old news |
|---|---|---|---|---|---|
| LoRA, continual (recorded run) | 70.2 / 70.5 / 70.6 | 70.4 | 75.1 / 75.6 / 75.5 | 75.4 | 75.4 |
| embed_knn | 69.8 / 69.8 / 69.9 | 69.8 | 68.1 / 68.1 / 68.1 | 68.1 | 80.3 |
| embed_full | 68.0 / 68.0 / 68.0 | 68.0 | 67.7 / 67.7 / 67.7 | 67.7 | 77.9 |
| LoRA, pushed yearly (recorded run) | 68.0 / 67.5 / 67.1 | 67.5 | 72.9 / 73.5 / 72.9 | 73.1 | 75.6 |
| LoRA, frozen (recorded run) | 67.5 / 67.5 / 66.8 | 67.3 | 69.1 / 67.6 / 66.9 | 67.9 | 85.1 |
| tfidf_full | 61.7 / 61.8 / 61.7 | 61.7 | 64.5 / 64.4 / 64.4 | 64.4 | 76.6 |
| tfidf_decay | 60.4 / 60.4 / 60.6 | 60.4 | 63.1 / 63.1 / 63.2 | 63.1 | 72.2 |
| tfidf_yearly | 58.7 / 58.9 / 58.7 | 58.8 | 61.3 / 61.5 / 61.3 | 61.3 | 76.2 |
| tfidf_window | 55.2 / 55.4 / 55.3 | 55.3 | 60.0 / 59.9 / 59.8 | 59.9 | 58.0 |
| sgd_online | 54.9 / 54.7 / 54.7 | 54.8 | 62.5 / 62.6 / 62.6 | 62.6 | 50.1 |
| tfidf_frozen | 52.0 / 51.9 / 52.2 | 52.0 | 49.3 / 49.3 / 49.4 | 49.3 | 73.8 |
| recent_majority | 9.3 / 9.3 / 9.3 | 9.3 | 28.9 / 28.9 / 28.9 | 28.9 | 14.4 |

Full report: `report.md` next to the result file.

## The gate's burden of proof, re-judged on recorded candidates (post hoc): 2026-12-31 Post hoc: both burdens of proof on recorded candidates [21a42fd774558e58](studies/21a42fd774558e58/gate_rule_result.json)

Hardware CPU; code `eb50bea6f74716b3abc7b00fa737ade21233ffeb`; status ok; wall 49 s.

Verdict: **post hoc; no rule was fixed in advance**.

| rule | margin | updates refused | good updates refused | harmful updates promoted |
|---|---|---|---|---|
| prove_ok | 0.0 | 72 of 84 | 31 of 43 | 0 of 5 |
| refuse_worse | 0.0 | 27 of 84 | 10 of 43 | 0 of 5 |
| prove_ok | 0.01 | 63 of 84 | 24 of 43 | 0 of 5 |
| refuse_worse | 0.01 | 19 of 84 | 7 of 43 | 1 of 5 |
| prove_ok | 0.03 | 43 of 84 | 16 of 43 | 0 of 5 |
| refuse_worse | 0.03 | 9 of 84 | 2 of 43 | 3 of 5 |

Full report: `report.md` next to the result file.

## Fit checker memory estimate against measured peaks (held-out configs): 2026-12-31 Windows laptop: fit checker on CPU (failed F1) [332de906ff311629](studies/332de906ff311629/fit_accuracy_result.json)

Hardware CPU; code `934e81e64ccf4e942db959ac3ab3de578ac1d30c`; status ok; wall 980 s.

Verdict: **FAIL**.

| set | config | status | predicted GB | calibrated GB | measured GB | error raw | error calibrated |
|---|---|---|---|---|---|---|---|
| calibration | distilgpt2 fp32 seq128 mb4 r8 | ok | 1.41 | - | 1.59 | - | - |
| calibration | distilgpt2 fp32 seq256 mb8 r8 | ok | 3.18 | - | 4.02 | - | - |
| calibration | gpt2 fp32 seq256 mb4 r8 | ok | 2.69 | - | 3.59 | - | - |
| calibration | gpt2 fp32 seq128 mb8 r16 | ok | 2.72 | - | 3.35 | - | - |
| held_out | distilgpt2 fp32 seq512 mb8 r16 | ok | 3.47 | 4.34 | 6.19 | 0.438 | 0.298 |
| held_out | gpt2 fp32 seq512 mb4 r32 ckpt | ok | 1.66 | 2.07 | 1.95 | 0.150 | 0.063 |
| held_out | gpt2 fp32 seq384 mb8 r64 | ok | 4.82 | 6.02 | 8.50 | 0.433 | 0.291 |
| held_out | Qwen2.5-0.5B fp32 seq256 mb2 r8 | ok | 5.59 | 6.99 | 5.52 | 0.012 | 0.265 |
| held_out | Qwen2.5-0.5B fp32 seq256 mb4 r16 ckpt | ok | 5.08 | 6.35 | 4.94 | 0.030 | 0.287 |
| held_out | distilgpt2 fp32 seq1024 mb4 r8 ckpt | ok | 1.53 | 1.92 | 2.07 | 0.260 | 0.075 |

Full report: `report.md` next to the result file.
