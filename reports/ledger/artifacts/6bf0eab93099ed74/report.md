# GSM8K math word problems, Qwen2.5-0.5B + LoRA

Variant `gsm8k-qwen0.5b` - model `Qwen/Qwen2.5-0.5B` - 300 held-out rows - seed 42

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| numeric_answer_accuracy | 0.3433 [0.2919, 0.3987] | 0.0533 [0.0331, 0.0849] | 0.3400 [0.2887, 0.3953] |
| no_answer_rate | 0.0000 | 0.0000 | 0.0000 |

Paired difference on `numeric_answer_accuracy` (tuned - base): +0.2900, 95% CI [+0.2367, +0.3433], n=300, exact McNemar p=1.68e-22

Paired difference on `numeric_answer_accuracy` (tuned - base with 4 examples): +0.0033, 95% CI [-0.0500, +0.0567], n=300, exact McNemar p=1

Training: 400 steps, loss 0.871 -> 0.354, 2012 tokens/s, 9.9 min, precision fp16, peak GPU 9.654 GB, peak RSS 3.211 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0002, batch 4 x accumulation 4, max length 512, loss on response only: True, config hash `b40923008138`, scorer v2.
Data: train rows `44a5a125c5db7bd4`, eval rows `990e73856382fcf0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 56b16db712506cdacfafa993991bb712774d8ca0.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
