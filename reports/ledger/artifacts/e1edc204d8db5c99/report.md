# Alpaca instruction following, Qwen2.5-0.5B + LoRA

Variant `alpaca-qwen0.5b__seed44` - model `Qwen/Qwen2.5-0.5B` - 300 held-out rows - seed 44

| metric | tuned | base (no adapter, no examples) |
|---|---|---|
| heldout_loss | 1.3759 [1.3013, 1.4505] | 1.5512 [1.4733, 1.6292] |
| perplexity | 3.9586 | 4.7173 |

Paired difference on `neg_loss` (tuned - base): +0.1754, 95% CI [+0.1518, +0.2017], n=300

Training: 300 steps, loss 1.400 -> 1.235, 1282 tokens/s, 4.9 min, precision fp16, peak GPU 8.443 GB, peak RSS 3.184 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0002, batch 4 x accumulation 4, max length 512, loss on response only: True, config hash `750e8913cc21`, scorer v2.
Data: train rows `9e39cc3198f11b63`, eval rows `c0027ab4ff514d68` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 522e1dcb09d798524195c1fa3766f3b5a7a3703e.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
