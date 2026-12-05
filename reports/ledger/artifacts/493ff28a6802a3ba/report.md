# Alpaca instruction following, Qwen2.5-0.5B + LoRA

Preset `alpaca-qwen0.5b` - model `Qwen/Qwen2.5-0.5B` - 300 held-out rows - seed 42

| metric | tuned | base (no adapter) |
|---|---|---|
| heldout_loss | 1.3795 [1.3053, 1.4537] | 1.5512 [1.4733, 1.6292] |
| perplexity | 3.9729 | 4.7173 |

Paired difference on `neg_loss` (tuned - base): +0.1717, 95% CI [+0.1462, +0.2026], n=300

Training: 300 steps, loss 1.851 -> 1.311, 1272 tokens/s, 5.0 min, precision fp16, peak GPU 9.662 GB, peak RSS 2.881 GB.
Hardware: {"os": "Linux", "os_release": "6.6.159+", "machine": "x86_64", "python": "3.13.16", "cpu_count": 2, "ram_gb": 12.7, "torch": "2.14.1+cu130", "cuda": true, "gpu": "Tesla T4", "mps": false}. Code 0952b5ce8441f046b6e4ff05fae3028d3aca0ede.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance. Interval values are 95%; numbers are produced by this run only.
