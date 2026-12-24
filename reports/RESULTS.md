# Benchmark results

Generated from `reports/ledger/runs.jsonl` by `infinitune bench ledger`; do not edit by hand. Every history row links to the original result file kept in the ledger.
Numbers come from the result files as recorded, except in runs listed under Corrections. One run per row; intervals are 95% over evaluation-sample noise only (not training variance) unless a row says otherwise.
For loss metrics (Alpaca) the paired difference is on the negated loss, so a positive value means the tuned model is better. QUICK rows are 30-step smoke runs, not results.

## Latest full-size result per preset (default settings, seed 42)

| preset | hardware | n | primary metric | tuned | base (zero-shot) | base (k examples) | tuned - base [95% CI] | tuned - base+examples [95% CI] | wall min | peak GPU GB | label |
|---|---|---|---|---|---|---|---|---|---|---|---|
| alpaca-qwen0.5b | NVIDIA L4 | 300 | heldout_loss | 1.3715 [1.2982, 1.4447] | 1.5521 | - | +0.1806 [+0.1544, +0.2109] | - | 5.6 | 8.625 | run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out |
| e2e-gpt2-medium | Tesla T4 | 400 | rouge_l | 0.5138 [0.4989, 0.5287] | 0.2334 | 0.3153 [0.3056, 0.3250] | +0.2803 [+0.2637, +0.2962] | +0.1985 [+0.1820, +0.2143] | 9.3 | 5.716 | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) |
| gsm8k-qwen0.5b | Tesla T4 | 300 | numeric_answer_accuracy | 0.3433 [0.2919, 0.3987] | 0.3567 | 0.3400 [0.2887, 0.3953] | - | +0.0033 [-0.0500, +0.0567] | 21.4 | 9.654 | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) |
| imdb-distilgpt2 | Tesla T4 | 1000 | accuracy | 0.9190 [0.9004, 0.9344] | not a result (1) | 0.5650 [0.5341, 0.5954] | - | +0.3540 [+0.3190, +0.3900] | 6.9 | 1.959 | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) |
| gsm8k-qwen1.5b | NVIDIA L4 | 300 | numeric_answer_accuracy | 0.5700 [0.5134, 0.6248] | 0.6300 | 0.6067 [0.5504, 0.6603] | -0.0600 [-0.1101, -0.0067] | -0.0367 [-0.0867, +0.0133] | 31.7 | 5.365 | run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out |
| gsm8k-qwen3b-qlora | NVIDIA L4 | 200 | numeric_answer_accuracy | 0.6600 [0.5919, 0.7221] | 0.6700 | 0.7700 [0.7069, 0.8229] | -0.0100 [-0.0650, +0.0500] | -0.1100 [-0.1750, -0.0400] | 36.7 | 5.362 | run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out |

(1) The untuned model without examples does not write a label word at all, so its accuracy of 0 counts formatting and not sentiment. No difference is computed from it. With 2 examples it does write labels, but it gives the same label to nearly every review in seeds 43 and 44, so that column is a weak baseline too. The fair baseline is TF-IDF with logistic regression on the same reviews, which is as good as the tuned model (docs/ImplementationPlan/07_Credibility_Tests.md, test 2a).

## Seed summary (same settings, different training seed; the evaluation rows are identical in every run)

| preset | hardware | metric | seeds | which | mean | sd | min | max |
|---|---|---|---|---|---|---|---|---|
| alpaca-qwen0.5b | Tesla T4 | heldout_loss | 3 | [42, 43, 44] | 1.3759 | 0.0057 | 1.3702 | 1.3815 |
| e2e-gpt2-medium | Tesla T4 | rouge_l | 3 | [42, 43, 44] | 0.5156 | 0.0016 | 0.5138 | 0.5167 |
| gsm8k-qwen0.5b | Tesla T4 | numeric_answer_accuracy | 3 | [42, 43, 44] | 0.3644 | 0.0184 | 0.3433 | 0.3767 |
| imdb-distilgpt2 | Tesla T4 | accuracy | 3 | [42, 43, 44] | 0.9177 | 0.0015 | 0.9160 | 0.9190 |

## Ablations (one setting changed from the default; compared with the default run on the same hardware)

| preset | hardware | change | seed | metric | this run | default run | difference | wall min | tok/s |
|---|---|---|---|---|---|---|---|---|---|
| e2e-gpt2-medium | Tesla T4 | label_masking=False | seed 42 | rouge_l | 0.5104 | 0.5138 | -0.0034 | 8.6 | 2785 |
| e2e-gpt2-medium | Tesla T4 | learning_rate=0.0001 | seed 42 | rouge_l | 0.4923 | 0.5138 | -0.0215 | 8.6 | 2789 |
| e2e-gpt2-medium | Tesla T4 | learning_rate=0.001 | seed 42 | rouge_l | 0.5143 | 0.5138 | +0.0005 | 8.6 | 2786 |
| e2e-gpt2-medium | Tesla T4 | lora_r=4 | seed 42 | rouge_l | 0.5073 | 0.5138 | -0.0065 | 8.9 | 2833 |
| e2e-gpt2-medium | Tesla T4 | lora_r=64 | seed 42 | rouge_l | 0.5155 | 0.5138 | +0.0017 | 9.3 | 2385 |
| e2e-gpt2-medium | Tesla T4 | max_steps=1200 | seed 42 | rouge_l | 0.5135 | 0.5138 | -0.0003 | 12.3 | 2808 |
| e2e-gpt2-medium | Tesla T4 | max_steps=300 | seed 42 | rouge_l | 0.5019 | 0.5138 | -0.0119 | 6.7 | 2749 |
| imdb-distilgpt2 | Tesla T4 | learning_rate=0.0001 | seed 42 | accuracy | 0.9030 | 0.9190 | -0.0160 | 6.9 | 12797 |
| imdb-distilgpt2 | Tesla T4 | learning_rate=0.001 | seed 42 | accuracy | 0.9290 | 0.9190 | +0.0100 | 6.9 | 12795 |
| imdb-distilgpt2 | Tesla T4 | lora_r=4 | seed 42 | accuracy | 0.9070 | 0.9190 | -0.0120 | 6.9 | 13180 |
| imdb-distilgpt2 | Tesla T4 | lora_r=64 | seed 42 | accuracy | 0.9220 | 0.9190 | +0.0030 | 7.4 | 11779 |
| imdb-distilgpt2 | Tesla T4 | max_steps=300 | seed 42 | accuracy | 0.8940 | 0.9190 | -0.0250 | 2.5 | 12663 |

## History (oldest first; 'what differed' compares with the previous run of the same preset and variant on the same hardware)

### alpaca-qwen0.5b

| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [493ff28a6802a3ba](ledger/artifacts/493ff28a6802a3ba/result.json) | 2026-12-05 | full | ok | Tesla T4 | alpaca-qwen0.5b | - | 1.3795 | 1.5512 | - | - | 1272 | 6.0 | `0952b5c` | first run | First Colab T4 run #colab-t4 #first-run |
| [d79021157c2c2b51](ledger/artifacts/d79021157c2c2b51/result.json) | 2026-12-06 | full | ok | Tesla T4 | alpaca-qwen0.5b | r=16 lr=0.0002 bs=4x4 steps=300 len=512 fp16 | 1.3702 | 1.5512 | - | -0.0093 | 1254 | 6.2 | `56b16db` | the earlier entry did not record its settings, so only the code can be compared; code 0952b5c -> 56b16db; gpu: None -> Tesla T4; torch: None -> 2.14.1+cu130; transformers: None -> 5.3.0; peft: None -> 0.18.1; datasets: None -> 4.8.2 | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) #colab-t4 #core #protocol-v2 |
| [50444770894211e1](ledger/artifacts/50444770894211e1/result.json) | 2026-12-06 | full | ok | Tesla T4 | alpaca-qwen0.5b__seed43 | r=16 lr=0.0002 bs=4x4 steps=300 len=512 fp16 | 1.3815 | 1.5512 | - | - | 1261 | 6.2 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [e1edc204d8db5c99](ledger/artifacts/e1edc204d8db5c99/result.json) | 2026-12-06 | full | ok | Tesla T4 | alpaca-qwen0.5b__seed44 | r=16 lr=0.0002 bs=4x4 steps=300 len=512 fp16 | 1.3759 | 1.5512 | - | - | 1282 | 5.8 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [4b0513e9167a9b5e](ledger/artifacts/4b0513e9167a9b5e/result.json) | 2026-12-24 | full | ok | NVIDIA L4 | alpaca-qwen0.5b | r=16 lr=0.0002 bs=4x4 steps=300 len=512 bf16 | 1.3715 | 1.5521 | - | - | 1381 | 5.6 | `26b1557` | first run | run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out #colab-l4 #run-all |

### e2e-gpt2-medium

| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [26a5a13b0f335b95](ledger/artifacts/26a5a13b0f335b95/result.json) | 2026-12-05 | full | ok | Tesla T4 | e2e-gpt2-medium | - | 0.5138 | 0.1873 | - | - | 2667 | 7.8 | `0952b5c` | first run | First Colab T4 run #colab-t4 #first-run |
| [0a0cdf366e3494bd](ledger/artifacts/0a0cdf366e3494bd/result.json) | 2026-12-06 | full | ok | Tesla T4 | e2e-gpt2-medium | r=16 lr=0.0003 bs=16x1 steps=600 len=160 fp16 | 0.5138 | 0.2334 | 0.3153 | +0.0000 | 2626 | 9.3 | `56b16db` | the earlier entry did not record its settings, so only the code can be compared; code 0952b5c -> 56b16db; gpu: None -> Tesla T4; torch: None -> 2.14.1+cu130; transformers: None -> 5.3.0; peft: None -> 0.18.1; datasets: None -> 4.8.2 | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) #colab-t4 #core #protocol-v2 |
| [cacebb207fbcfc67](ledger/artifacts/cacebb207fbcfc67/result.json) | 2026-12-06 | full | ok | Tesla T4 | e2e-gpt2-medium__seed43 | r=16 lr=0.0003 bs=16x1 steps=600 len=160 fp16 | 0.5167 | 0.2334 | 0.3905 | - | 2641 | 9.0 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [cdcfe0a59e556857](ledger/artifacts/cdcfe0a59e556857/result.json) | 2026-12-06 | full | ok | Tesla T4 | e2e-gpt2-medium__seed44 | r=16 lr=0.0003 bs=16x1 steps=600 len=160 fp16 | 0.5164 | 0.2334 | 0.3606 | - | 2639 | 9.0 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [987462177187f6d8](ledger/artifacts/987462177187f6d8/result.json) | 2026-12-07 | full | ok | Tesla T4 | e2e-gpt2-medium__label_masking=False | r=16 lr=0.0003 bs=16x1 steps=600 len=160 fp16 loss-on-prompt | 0.5104 | 0.2334 | 0.3153 | - | 2785 | 8.6 | `ebfaafa` | first run | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |
| [3c9ff626eeb3414b](ledger/artifacts/3c9ff626eeb3414b/result.json) | 2026-12-07 | full | ok | Tesla T4 | e2e-gpt2-medium__learning_rate=0.0001 | r=16 lr=0.0001 bs=16x1 steps=600 len=160 fp16 | 0.4923 | 0.2334 | 0.3153 | - | 2789 | 8.6 | `ebfaafa` | first run | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |
| [ae8eeb8fba3f867a](ledger/artifacts/ae8eeb8fba3f867a/result.json) | 2026-12-07 | full | ok | Tesla T4 | e2e-gpt2-medium__learning_rate=0.001 | r=16 lr=0.001 bs=16x1 steps=600 len=160 fp16 | 0.5143 | 0.2334 | 0.3153 | - | 2786 | 8.6 | `ebfaafa` | first run | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |
| [ac7d14213e0cea4d](ledger/artifacts/ac7d14213e0cea4d/result.json) | 2026-12-07 | full | ok | Tesla T4 | e2e-gpt2-medium__lora_r=4 | r=4 lr=0.0003 bs=16x1 steps=600 len=160 fp16 | 0.5073 | 0.2334 | 0.3153 | - | 2833 | 8.9 | `ebfaafa` | first run | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |
| [488a8c938dcf61a7](ledger/artifacts/488a8c938dcf61a7/result.json) | 2026-12-07 | full | ok | Tesla T4 | e2e-gpt2-medium__lora_r=64 | r=64 lr=0.0003 bs=16x1 steps=600 len=160 fp16 | 0.5155 | 0.2334 | 0.3153 | - | 2385 | 9.3 | `ebfaafa` | first run | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |
| [e63b8cc8f3dc3126](ledger/artifacts/e63b8cc8f3dc3126/result.json) | 2026-12-07 | full | ok | Tesla T4 | e2e-gpt2-medium__max_steps=1200 | r=16 lr=0.0003 bs=16x1 steps=1200 len=160 fp16 | 0.5135 | 0.2334 | 0.3153 | - | 2808 | 12.3 | `ebfaafa` | first run | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |
| [810b3e14a653620f](ledger/artifacts/810b3e14a653620f/result.json) | 2026-12-07 | full | ok | Tesla T4 | e2e-gpt2-medium__max_steps=300 | r=16 lr=0.0003 bs=16x1 steps=300 len=160 fp16 | 0.5019 | 0.2334 | 0.3153 | - | 2749 | 6.7 | `ebfaafa` | first run | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |

### gsm8k-qwen0.5b

| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [71b013d718771c85](ledger/artifacts/71b013d718771c85/result.json) | 2026-12-05 | full | ok | Tesla T4 | gsm8k-qwen0.5b | - | 0.3500 | 0.3567 | - | - | 2012 | 18.6 | `0952b5c` | first run | First Colab T4 run #colab-t4 #first-run |
| [6bf0eab93099ed74](ledger/artifacts/6bf0eab93099ed74/result.json) | 2026-12-06 | full | ok | Tesla T4 | gsm8k-qwen0.5b | r=16 lr=0.0002 bs=4x4 steps=400 len=512 fp16 | 0.3433 | 0.3567 | 0.3400 | -0.0067 | 2012 | 21.4 | `56b16db` | the earlier entry did not record its settings, so only the code can be compared; code 0952b5c -> 56b16db; gpu: None -> Tesla T4; torch: None -> 2.14.1+cu130; transformers: None -> 5.3.0; peft: None -> 0.18.1; datasets: None -> 4.8.2 | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) #colab-t4 #core #protocol-v2 |
| [0ec24718cbfcaf3f](ledger/artifacts/0ec24718cbfcaf3f/result.json) | 2026-12-06 | full | ok | Tesla T4 | gsm8k-qwen0.5b__seed43 | r=16 lr=0.0002 bs=4x4 steps=400 len=512 fp16 | 0.3767 | 0.3567 | 0.3567 | - | 2011 | 21.4 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [021f915f291d3f41](ledger/artifacts/021f915f291d3f41/result.json) | 2026-12-06 | full | ok | Tesla T4 | gsm8k-qwen0.5b__seed44 | r=16 lr=0.0002 bs=4x4 steps=400 len=512 fp16 | 0.3733 | 0.3567 | 0.3333 | - | 2016 | 21.0 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |

### imdb-distilgpt2

| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [d855e694727407d7](ledger/artifacts/d855e694727407d7/result.json) | 2026-12-05 | full | ok | Tesla T4 | imdb-distilgpt2 | - | 0.9190 | 0.0000 | - | - | 12978 | 6.7 | `0952b5c` | first run | First Colab T4 run #colab-t4 #first-run |
| [1dae5b4360450c41](ledger/artifacts/1dae5b4360450c41/result.json) | 2026-12-06 | full | ok | Tesla T4 | imdb-distilgpt2 | r=16 lr=0.0003 bs=8x2 steps=1000 len=512 fp16 | 0.9190 | 0.0000 | 0.5650 | +0.0000 | 12985 | 6.9 | `56b16db` | the earlier entry did not record its settings, so only the code can be compared; code 0952b5c -> 56b16db; gpu: None -> Tesla T4; torch: None -> 2.14.1+cu130; transformers: None -> 5.3.0; peft: None -> 0.18.1; datasets: None -> 4.8.2 | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) #colab-t4 #core #protocol-v2 |
| [e6a11e4b3d6f3e94](ledger/artifacts/e6a11e4b3d6f3e94/result.json) | 2026-12-06 | full | ok | Tesla T4 | imdb-distilgpt2__seed43 | r=16 lr=0.0003 bs=8x2 steps=1000 len=512 fp16 | 0.9180 | 0.0000 | 0.5050 | - | 12851 | 7.0 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [54d5b2e3faf61d20](ledger/artifacts/54d5b2e3faf61d20/result.json) | 2026-12-06 | full | ok | Tesla T4 | imdb-distilgpt2__seed44 | r=16 lr=0.0003 bs=8x2 steps=1000 len=512 fp16 | 0.9160 | 0.0000 | 0.5240 | - | 12737 | 7.0 | `522e1dc` | first run | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [1d085666118a1835](ledger/artifacts/1d085666118a1835/result.json) | 2026-12-08 | full | ok | Tesla T4 | imdb-distilgpt2__learning_rate=0.0001 | r=16 lr=0.0001 bs=8x2 steps=1000 len=512 fp16 | 0.9030 | 0.0000 | 0.5650 | - | 12797 | 6.9 | `c0ed36f` | first run | Colab T4 session D: ablations campaign completed, IMDb part (12 of 12 runs) #colab-t4 #ablations #protocol-v2 |
| [c7bfd8ad44c533ea](ledger/artifacts/c7bfd8ad44c533ea/result.json) | 2026-12-08 | full | ok | Tesla T4 | imdb-distilgpt2__learning_rate=0.001 | r=16 lr=0.001 bs=8x2 steps=1000 len=512 fp16 | 0.9290 | 0.0000 | 0.5650 | - | 12795 | 6.9 | `c0ed36f` | first run | Colab T4 session D: ablations campaign completed, IMDb part (12 of 12 runs) #colab-t4 #ablations #protocol-v2 |
| [3da01f62e0a5a237](ledger/artifacts/3da01f62e0a5a237/result.json) | 2026-12-08 | full | ok | Tesla T4 | imdb-distilgpt2__lora_r=4 | r=4 lr=0.0003 bs=8x2 steps=1000 len=512 fp16 | 0.9070 | 0.0000 | 0.5650 | - | 13180 | 6.9 | `c0ed36f` | first run | Colab T4 session D: ablations campaign completed, IMDb part (12 of 12 runs) #colab-t4 #ablations #protocol-v2 |
| [3a1dd2d8f28ac0ba](ledger/artifacts/3a1dd2d8f28ac0ba/result.json) | 2026-12-08 | full | ok | Tesla T4 | imdb-distilgpt2__lora_r=64 | r=64 lr=0.0003 bs=8x2 steps=1000 len=512 fp16 | 0.9220 | 0.0000 | 0.5650 | - | 11779 | 7.4 | `c0ed36f` | first run | Colab T4 session D: ablations campaign completed, IMDb part (12 of 12 runs) #colab-t4 #ablations #protocol-v2 |
| [56339c4fd3f5c799](ledger/artifacts/56339c4fd3f5c799/result.json) | 2026-12-08 | full | ok | Tesla T4 | imdb-distilgpt2__max_steps=300 | r=16 lr=0.0003 bs=8x2 steps=300 len=512 fp16 | 0.8940 | 0.0000 | 0.5650 | - | 12663 | 2.5 | `c0ed36f` | first run | Colab T4 session D: ablations campaign completed, IMDb part (12 of 12 runs) #colab-t4 #ablations #protocol-v2 |

### imdb-distilgpt2:quick

| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [86a5916cbd34b526](ledger/artifacts/86a5916cbd34b526/result.json) | 2026-12-05 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2:quick | - | 0.5500 | 0.0000 | - | - | 9523 | 0.4 | `0952b5c` | first run | First Colab T4 run #colab-t4 #first-run |
| [0d766ff4d39cb178](ledger/artifacts/0d766ff4d39cb178/result.json) | 2026-12-06 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | - | 10323 | 0.5 | `56b16db` | first run | Colab T4 session A: core campaign (protocol v2: few-shot baseline, cut outputs, full config) #colab-t4 #core #protocol-v2 |
| [950b97727e3bc7c7](ledger/artifacts/950b97727e3bc7c7/result.json) | 2026-12-06 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 10288 | 0.5 | `522e1dc` | code 56b16db -> 522e1dc | Colab T4 session B: seeds campaign, seeds 43 and 44 (protocol v2) #colab-t4 #seeds #protocol-v2 |
| [2974e4b3d4242fba](ledger/artifacts/2974e4b3d4242fba/result.json) | 2026-12-07 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 10483 | 0.5 | `ebfaafa` | code 522e1dc -> ebfaafa | Colab T4 session C: ablations campaign, E2E part (7 of 12 runs; Drive download) #colab-t4 #ablations #protocol-v2 |
| [fdf0aadaabf8bf8a](ledger/artifacts/fdf0aadaabf8bf8a/result.json) | 2026-12-08 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 9686 | 0.5 | `c0ed36f` | code ebfaafa -> c0ed36f | Colab T4 session D: ablations campaign completed, IMDb part (12 of 12 runs) #colab-t4 #ablations #protocol-v2 |
| [53a2924f563001bc](ledger/artifacts/53a2924f563001bc/result.json) | 2026-12-09 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 10488 | 0.4 | `2c668a5` | code c0ed36f -> 2c668a5 | Colab T4 session E: gate attempt that did not start (older notebook called an unknown campaign); no new results #colab-t4 #gate #failed-start |
| [f784334ab23fb6a2](ledger/artifacts/f784334ab23fb6a2/result.json) | 2026-12-09 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 10833 | 0.4 | `14f6651` | code 2c668a5 -> 14f6651 | Colab T4 session F: first real promotion-gate cycles (16 cycles, IMDb + DistilGPT-2 + LoRA) #colab-t4 #gate #studies |
| [89ffb2b9261375f8](ledger/artifacts/89ffb2b9261375f8/result.json) | 2026-12-09 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 9690 | 0.6 | `14f6651` | identical settings | Colab T4 session F: first real promotion-gate cycles (16 cycles, IMDb + DistilGPT-2 + LoRA) #colab-t4 #gate #studies |
| [0dec0c21ce52cca1](ledger/artifacts/0dec0c21ce52cca1/result.json) | 2026-12-10 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 10137 | 0.5 | `67f262d` | code 14f6651 -> 67f262d | Colab T4 session G: gate cycles rerun with per-example scores and margin sweep (same seed 42 as session F) #colab-t4 #gate #studies #margin-sweep |
| [8231b9931699dd0d](ledger/artifacts/8231b9931699dd0d/result.json) | 2026-12-11 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 8917 | 0.7 | `a9e10dd` | code 67f262d -> a9e10dd | Colab T4 session H: gate confirmation, margin 0.03 fixed in advance, seed 43, 5 cycles per level #colab-t4 #gate #studies #confirmation |
| [35c207c2cd8e92ae](ledger/artifacts/35c207c2cd8e92ae/result.json) | 2026-12-11 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 10820 | 0.6 | `83fb923` | code a9e10dd -> 83fb923 | Colab T4 session I: training speed and memory vs plain HF Trainer (60 steps, 2 alternating rounds) #colab-t4 #throughput #studies |
| [21b59320df723836](ledger/artifacts/21b59320df723836/result.json) | 2026-12-12 | QUICK (smoke, not a result) | ok | Tesla T4 | imdb-distilgpt2_quick | r=16 lr=0.0003 bs=4x1 steps=30 len=512 fp16 | 0.5500 | 0.0000 | 0.6250 | +0.0000 | 12075 | 0.5 | `bee3738` | code 83fb923 -> bee3738 | Colab T4 session J: training speed with a third system, the executor with autocast on #colab-t4 #throughput #studies #autocast |

### gsm8k-qwen1.5b

| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [e8a08f0a340d50a8](ledger/artifacts/e8a08f0a340d50a8/result.json) | 2026-12-24 | full | ok | NVIDIA L4 | gsm8k-qwen1.5b | r=16 lr=0.0002 bs=2x8 steps=300 len=512 bf16 | 0.5700 | 0.6300 | 0.6067 | - | 791 | 31.7 | `26b1557` | first run | run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out #colab-l4 #run-all |

### gsm8k-qwen3b-qlora

| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [14d37851adcc5616](ledger/artifacts/14d37851adcc5616/result.json) | 2026-12-24 | full | ok | NVIDIA L4 | gsm8k-qwen3b-qlora | r=16 lr=0.0002 bs=2x8 steps=200 len=512 nf4 | 0.6600 | 0.6700 | 0.7700 | - | 468 | 36.7 | `26b1557` | first run | run-all, first Colab L4 run (code 26b1557); invalid e2e_repro and flawed loadtest left out #colab-l4 #run-all |

## Corrections (the recorded files are unchanged; see `ledger/corrections.jsonl`)

run-all scale runs were scored with scorer version 2, which read a number from text the untuned model invented after its answer

- `71b013d718771c85` (gsm8k-qwen0.5b): this run kept only 5 answers; all of its untuned ones equal those of run 0ec24718cbfcaf3f, whose untuned score is used.
- `6bf0eab93099ed74` (gsm8k-qwen0.5b): this run kept only 5 answers; all of its untuned ones equal those of run 0ec24718cbfcaf3f, whose untuned score is used.
- `0ec24718cbfcaf3f` (gsm8k-qwen0.5b__seed43): scored again from the saved outputs of every question.
- `021f915f291d3f41` (gsm8k-qwen0.5b__seed44): scored again from the saved outputs of every question.
- `e8a08f0a340d50a8` (gsm8k-qwen1.5b): scored again from the saved outputs of every question.
- `14d37851adcc5616` (gsm8k-qwen3b-qlora): scored again from the saved outputs of every question.

