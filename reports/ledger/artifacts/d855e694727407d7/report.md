# IMDb sentiment, DistilGPT-2 + LoRA

Preset `imdb-distilgpt2` - model `distilgpt2` - 1000 held-out rows - seed 42

| metric | tuned | base (no adapter) |
|---|---|---|
| accuracy | 0.9190 [0.9004, 0.9344] | 0.0000 [0.0000, 0.0038] |
| macro_f1 | 0.9190 [0.9016, 0.9349] | 0.0000 [0.0000, 0.0000] |
| mcc | 0.8386 [0.8037, 0.8704] | 0.0000 [0.0000, 0.0000] |
| off_format_rate | 0.0000 | 1.0000 |

Paired difference on `accuracy` (tuned - base): +0.9190, 95% CI [+0.9020, +0.9360], n=1000, exact McNemar p=4.51e-277

Training: 1000 steps, loss 6.596 -> 0.150, 12978 tokens/s, 5.6 min, precision fp16, peak GPU 1.959 GB, peak RSS 2.356 GB.
Hardware: {"os": "Linux", "os_release": "6.6.159+", "machine": "x86_64", "python": "3.13.16", "cpu_count": 2, "ram_gb": 12.7, "torch": "2.14.1+cu130", "cuda": true, "gpu": "Tesla T4", "mps": false}. Code 0952b5ce8441f046b6e4ff05fae3028d3aca0ede.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance. Interval values are 95%; numbers are produced by this run only.
