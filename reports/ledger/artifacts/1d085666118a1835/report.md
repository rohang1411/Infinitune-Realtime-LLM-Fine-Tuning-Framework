# IMDb sentiment, DistilGPT-2 + LoRA

Variant `imdb-distilgpt2__learning_rate=0.0001` - model `distilgpt2` - 1000 held-out rows - seed 42 - overrides {'learning_rate': 0.0001}

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| accuracy | 0.9030 [0.8831, 0.9198] | 0.0000 [0.0000, 0.0038] | 0.5650 [0.5341, 0.5954] |
| macro_f1 | 0.9029 [0.8842, 0.9210] | 0.0000 [0.0000, 0.0000] | 0.5569 [0.5240, 0.5837] |
| mcc | 0.8069 [0.7702, 0.8428] | 0.0000 [0.0000, 0.0000] | 0.1350 [0.0707, 0.1898] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.9030, 95% CI [+0.8850, +0.9210], n=1000, exact McNemar p=2.96e-272

Paired difference on `accuracy` (tuned - base with 4 examples): +0.3380, 95% CI [+0.3030, +0.3730], n=1000, exact McNemar p=6.46e-68

Training: 1000 steps, loss 6.596 -> 0.107, 12797 tokens/s, 5.7 min, precision fp16, peak GPU 1.962 GB, peak RSS 2.416 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0001, batch 8 x accumulation 2, max length 512, loss on response only: True, config hash `e536e69d8518`, scorer v2.
Data: train rows `f35cbdd749a270e9`, eval rows `6f8e10a81d1131b0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code c0ed36f2ac63597a180ada905cfbf4613181c7e3.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
