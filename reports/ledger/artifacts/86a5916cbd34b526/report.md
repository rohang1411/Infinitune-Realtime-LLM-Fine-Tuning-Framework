# IMDb sentiment, DistilGPT-2 + LoRA (quick)

Preset `imdb-distilgpt2:quick` (QUICK smoke run: not a result) - model `distilgpt2` - 40 held-out rows - seed 42

| metric | tuned | base (no adapter) |
|---|---|---|
| accuracy | 0.5500 [0.3983, 0.6929] | 0.0000 [0.0000, 0.0876] |
| macro_f1 | 0.4357 [0.3162, 0.5770] | 0.0000 [0.0000, 0.0000] |
| mcc | 0.2294 [0.0000, 0.3920] | 0.0000 [0.0000, 0.0000] |
| off_format_rate | 0.0000 | 1.0000 |

Paired difference on `accuracy` (tuned - base): +0.5500, 95% CI [+0.4000, +0.7000], n=40, exact McNemar p=4.77e-07

Training: 30 steps, loss 6.666 -> 0.394, 9523 tokens/s, 0.1 min, precision fp16, peak GPU 1.083 GB, peak RSS 2.099 GB.
Hardware: {"os": "Linux", "os_release": "6.6.159+", "machine": "x86_64", "python": "3.13.16", "cpu_count": 2, "ram_gb": 12.7, "torch": "2.14.1+cu130", "cuda": true, "gpu": "Tesla T4", "mps": false}. Code 0952b5ce8441f046b6e4ff05fae3028d3aca0ede.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance. Interval values are 95%; numbers are produced by this run only.
