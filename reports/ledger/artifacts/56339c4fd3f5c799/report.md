# IMDb sentiment, DistilGPT-2 + LoRA

Variant `imdb-distilgpt2__max_steps=300` - model `distilgpt2` - 1000 held-out rows - seed 42 - overrides {'max_steps': 300}

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| accuracy | 0.8940 [0.8734, 0.9116] | 0.0000 [0.0000, 0.0038] | 0.5650 [0.5341, 0.5954] |
| macro_f1 | 0.8940 [0.8761, 0.9109] | 0.0000 [0.0000, 0.0000] | 0.5569 [0.5240, 0.5837] |
| mcc | 0.7881 [0.7528, 0.8220] | 0.0000 [0.0000, 0.0000] | 0.1350 [0.0707, 0.1898] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.8940, 95% CI [+0.8750, +0.9130], n=1000, exact McNemar p=1.51e-269

Paired difference on `accuracy` (tuned - base with 4 examples): +0.3290, 95% CI [+0.2940, +0.3650], n=1000, exact McNemar p=1.85e-61

Training: 300 steps, loss 6.696 -> 0.109, 12663 tokens/s, 1.7 min, precision fp16, peak GPU 1.962 GB, peak RSS 2.393 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 8 x accumulation 2, max length 512, loss on response only: True, config hash `7db8b6fbb600`, scorer v2.
Data: train rows `77237dc74a9d04b1`, eval rows `6f8e10a81d1131b0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code c0ed36f2ac63597a180ada905cfbf4613181c7e3.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
