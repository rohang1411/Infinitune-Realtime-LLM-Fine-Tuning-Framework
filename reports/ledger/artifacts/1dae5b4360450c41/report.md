# IMDb sentiment, DistilGPT-2 + LoRA

Variant `imdb-distilgpt2` - model `distilgpt2` - 1000 held-out rows - seed 42

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| accuracy | 0.9190 [0.9004, 0.9344] | 0.0000 [0.0000, 0.0038] | 0.5650 [0.5341, 0.5954] |
| macro_f1 | 0.9190 [0.9016, 0.9349] | 0.0000 [0.0000, 0.0000] | 0.5569 [0.5240, 0.5837] |
| mcc | 0.8386 [0.8037, 0.8704] | 0.0000 [0.0000, 0.0000] | 0.1350 [0.0707, 0.1898] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.9190, 95% CI [+0.9020, +0.9360], n=1000, exact McNemar p=4.51e-277

Paired difference on `accuracy` (tuned - base with 4 examples): +0.3540, 95% CI [+0.3190, +0.3900], n=1000, exact McNemar p=3.04e-74

Training: 1000 steps, loss 6.596 -> 0.150, 12985 tokens/s, 5.6 min, precision fp16, peak GPU 1.959 GB, peak RSS 2.371 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 8 x accumulation 2, max length 512, loss on response only: True, config hash `0e70586fbd1f`, scorer v2.
Data: train rows `f35cbdd749a270e9`, eval rows `6f8e10a81d1131b0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 56b16db712506cdacfafa993991bb712774d8ca0.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
