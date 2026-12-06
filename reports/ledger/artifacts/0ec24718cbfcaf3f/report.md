# GSM8K math word problems, Qwen2.5-0.5B + LoRA

Variant `gsm8k-qwen0.5b__seed43` - model `Qwen/Qwen2.5-0.5B` - 300 held-out rows - seed 43

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| numeric_answer_accuracy | 0.3767 [0.3237, 0.4327] | 0.0533 [0.0331, 0.0849] | 0.3567 [0.3046, 0.4124] |
| no_answer_rate | 0.0000 | 0.0000 | 0.0033 |

Paired difference on `numeric_answer_accuracy` (tuned - base): +0.3233, 95% CI [+0.2667, +0.3800], n=300, exact McNemar p=2.45e-25

Paired difference on `numeric_answer_accuracy` (tuned - base with 4 examples): +0.0200, 95% CI [-0.0367, +0.0733], n=300, exact McNemar p=0.545

Training: 400 steps, loss 0.800 -> 0.370, 2011 tokens/s, 9.8 min, precision fp16, peak GPU 9.62 GB, peak RSS 2.984 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0002, batch 4 x accumulation 4, max length 512, loss on response only: True, config hash `f34af3cb54f8`, scorer v2.
Data: train rows `f17ebf7a0c3b594e`, eval rows `990e73856382fcf0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 522e1dcb09d798524195c1fa3766f3b5a7a3703e.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
