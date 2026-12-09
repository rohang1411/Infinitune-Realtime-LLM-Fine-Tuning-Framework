# IMDb sentiment, DistilGPT-2 + LoRA (quick)

Variant `imdb-distilgpt2_quick` (QUICK smoke run: not a result) - model `distilgpt2` - 40 held-out rows - seed 42

| metric | tuned | base (no adapter, no examples) | base with 2 examples |
|---|---|---|---|
| accuracy | 0.5500 [0.3983, 0.6929] | 0.0000 [0.0000, 0.0876] | 0.6250 [0.4703, 0.7578] |
| macro_f1 | 0.4357 [0.3162, 0.5770] | 0.0000 [0.0000, 0.0000] | 0.6050 [0.4524, 0.7701] |
| mcc | 0.2294 [0.0000, 0.3920] | 0.0000 [0.0000, 0.0000] | 0.2799 [0.0000, 0.5876] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.5500, 95% CI [+0.4000, +0.7000], n=40, exact McNemar p=4.77e-07

Paired difference on `accuracy` (tuned - base with 2 examples): -0.0750, 95% CI [-0.2500, +0.0750], n=40, exact McNemar p=0.549

Training: 30 steps, loss 6.666 -> 0.392, 10488 tokens/s, 0.1 min, precision fp16, peak GPU 1.083 GB, peak RSS 2.103 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 4 x accumulation 1, max length 512, loss on response only: True, config hash `df6b5e0c77d0`, scorer v2.
Data: train rows `1f61eb3ede59bf17`, eval rows `bf481df0b9ae9118` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 2c668a55da9818847091906f7c53bbf14782281d.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
