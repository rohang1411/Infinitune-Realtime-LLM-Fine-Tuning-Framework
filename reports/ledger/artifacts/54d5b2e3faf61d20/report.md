# IMDb sentiment, DistilGPT-2 + LoRA

Variant `imdb-distilgpt2__seed44` - model `distilgpt2` - 1000 held-out rows - seed 44

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| accuracy | 0.9160 [0.8972, 0.9316] | 0.0000 [0.0000, 0.0038] | 0.5240 [0.4930, 0.5548] |
| macro_f1 | 0.9160 [0.8983, 0.9319] | 0.0000 [0.0000, 0.0000] | 0.4058 [0.3807, 0.4338] |
| mcc | 0.8321 [0.7974, 0.8641] | 0.0000 [0.0000, 0.0000] | 0.1062 [0.0475, 0.1613] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.9160, 95% CI [+0.8980, +0.9320], n=1000, exact McNemar p=3.61e-276

Paired difference on `accuracy` (tuned - base with 4 examples): +0.3920, 95% CI [+0.3550, +0.4270], n=1000, exact McNemar p=2.29e-80

Training: 1000 steps, loss 6.690 -> 0.141, 12737 tokens/s, 5.7 min, precision fp16, peak GPU 1.962 GB, peak RSS 2.931 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 8 x accumulation 2, max length 512, loss on response only: True, config hash `8517e3b3dce0`, scorer v2.
Data: train rows `ba62bfefe6f1e094`, eval rows `6f8e10a81d1131b0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 522e1dcb09d798524195c1fa3766f3b5a7a3703e.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
