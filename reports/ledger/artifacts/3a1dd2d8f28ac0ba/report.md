# IMDb sentiment, DistilGPT-2 + LoRA

Variant `imdb-distilgpt2__lora_r=64` - model `distilgpt2` - 1000 held-out rows - seed 42 - overrides {'lora_r': 64}

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| accuracy | 0.9220 [0.9037, 0.9371] | 0.0000 [0.0000, 0.0038] | 0.5650 [0.5341, 0.5954] |
| macro_f1 | 0.9220 [0.9030, 0.9379] | 0.0000 [0.0000, 0.0000] | 0.5569 [0.5240, 0.5837] |
| mcc | 0.8442 [0.8061, 0.8759] | 0.0000 [0.0000, 0.0000] | 0.1350 [0.0707, 0.1898] |
| off_format_rate | 0.0000 | 1.0000 | 0.0000 |

Paired difference on `accuracy` (tuned - base): +0.9220, 95% CI [+0.9040, +0.9380], n=1000, exact McNemar p=5.64e-278

Paired difference on `accuracy` (tuned - base with 4 examples): +0.3570, 95% CI [+0.3230, +0.3930], n=1000, exact McNemar p=1.5e-74

Training: 1000 steps, loss 6.596 -> 0.106, 11779 tokens/s, 6.2 min, precision fp16, peak GPU 2.038 GB, peak RSS 2.402 GB.
Config: LoRA r=64 alpha=128 dropout=0.05, lr 0.0003, batch 8 x accumulation 2, max length 512, loss on response only: True, config hash `cb839e844625`, scorer v2.
Data: train rows `f35cbdd749a270e9`, eval rows `6f8e10a81d1131b0` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code c0ed36f2ac63597a180ada905cfbf4613181c7e3.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
