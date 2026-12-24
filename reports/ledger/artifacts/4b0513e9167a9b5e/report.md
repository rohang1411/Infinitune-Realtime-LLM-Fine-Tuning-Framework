# Alpaca instruction following, Qwen2.5-0.5B + LoRA

Variant `alpaca-qwen0.5b` - model `Qwen/Qwen2.5-0.5B` - 300 held-out rows - seed 42

| metric | tuned | base (no adapter, no examples) |
|---|---|---|
| heldout_loss | 1.3715 [1.2982, 1.4447] | 1.5521 [1.4743, 1.6299] |
| perplexity | 3.9411 | 4.7212 |

Paired difference on `neg_loss` (tuned - base): +0.1806, 95% CI [+0.1544, +0.2109], n=300

Training: 300 steps, loss 1.275 -> 1.291, 1381 tokens/s, 4.6 min, precision bf16, peak GPU 8.625 GB, peak RSS 2.362 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0002, batch 4 x accumulation 4, max length 512, loss on response only: True, config hash `38fc5dec81fc`, scorer v2.
Data: train rows `d37ac1862cea61e0`, eval rows `c0027ab4ff514d68` (hashes of the exact rows).
Hardware: NVIDIA L4 (compute capability 8.9, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.18, Colab: True. Code 26b1557442b5f6b12b61acb2cf2945c79f145477.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
