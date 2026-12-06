# GSM8K math word problems, Qwen2.5-0.5B + LoRA

Variant `gsm8k-qwen0.5b__seed44` - model `Qwen/Qwen2.5-0.5B` - 300 held-out rows - seed 44

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| numeric_answer_accuracy | 0.3733 [0.3205, 0.4293] | 0.0533 [0.0331, 0.0849] | 0.3333 [0.2824, 0.3885] |
| no_answer_rate | 0.0000 | 0.0000 | 0.0000 |

Paired difference on `numeric_answer_accuracy` (tuned - base): +0.3200, 95% CI [+0.2667, +0.3767], n=300, exact McNemar p=2.63e-24

Paired difference on `numeric_answer_accuracy` (tuned - base with 4 examples): +0.0400, 95% CI [-0.0133, +0.0933], n=300, exact McNemar p=0.182

Training: 400 steps, loss 0.743 -> 0.350, 2016 tokens/s, 9.8 min, precision fp16, peak GPU 9.655 GB, peak RSS 3.177 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0002, batch 4 x accumulation 4, max length 512, loss on response only: True, config hash `fed177c664fc`, scorer v2.
Data: train rows `9c32cb185554d70a`, eval rows `990e73856382fcf0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 522e1dcb09d798524195c1fa3766f3b5a7a3703e.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
