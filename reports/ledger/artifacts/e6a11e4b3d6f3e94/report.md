# IMDb sentiment, DistilGPT-2 + LoRA

Variant `imdb-distilgpt2__seed43` - model `distilgpt2` - 1000 held-out rows - seed 43

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| accuracy | 0.9180 [0.8994, 0.9334] | 0.0000 [0.0000, 0.0038] | 0.5050 [0.4741, 0.5359] |
| macro_f1 | 0.9180 [0.9015, 0.9339] | 0.0000 [0.0000, 0.0000] | 0.3494 [0.3298, 0.3681] |
| mcc | 0.8361 [0.8032, 0.8678] | 0.0000 [0.0000, 0.0000] | 0.0479 [-0.0171, 0.1002] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.9180, 95% CI [+0.9010, +0.9340], n=1000, exact McNemar p=9.03e-277

Paired difference on `accuracy` (tuned - base with 4 examples): +0.4130, 95% CI [+0.3790, +0.4480], n=1000, exact McNemar p=3.46e-87

Training: 1000 steps, loss 6.967 -> 0.091, 12851 tokens/s, 5.6 min, precision fp16, peak GPU 1.959 GB, peak RSS 2.364 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 8 x accumulation 2, max length 512, loss on response only: True, config hash `df3162e56b0a`, scorer v2.
Data: train rows `358b6c11471a973d`, eval rows `6f8e10a81d1131b0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 522e1dcb09d798524195c1fa3766f3b5a7a3703e.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
