# IMDb sentiment, DistilGPT-2 + LoRA

Variant `imdb-distilgpt2__lora_r=4` - model `distilgpt2` - 1000 held-out rows - seed 42 - overrides {'lora_r': 4}

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| accuracy | 0.9070 [0.8874, 0.9235] | 0.0000 [0.0000, 0.0038] | 0.5650 [0.5341, 0.5954] |
| macro_f1 | 0.9070 [0.8879, 0.9239] | 0.0000 [0.0000, 0.0000] | 0.5569 [0.5240, 0.5837] |
| mcc | 0.8146 [0.7775, 0.8483] | 0.0000 [0.0000, 0.0000] | 0.1350 [0.0707, 0.1898] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.9070, 95% CI [+0.8880, +0.9240], n=1000, exact McNemar p=1.85e-273

Paired difference on `accuracy` (tuned - base with 4 examples): +0.3420, 95% CI [+0.3060, +0.3770], n=1000, exact McNemar p=8.59e-70

Training: 1000 steps, loss 6.596 -> 0.157, 13180 tokens/s, 5.5 min, precision fp16, peak GPU 1.94 GB, peak RSS 2.347 GB.
Config: LoRA r=4 alpha=8 dropout=0.05, lr 0.0003, batch 8 x accumulation 2, max length 512, loss on response only: True, config hash `4b6978c66e26`, scorer v2.
Data: train rows `f35cbdd749a270e9`, eval rows `6f8e10a81d1131b0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code c0ed36f2ac63597a180ada905cfbf4613181c7e3.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
