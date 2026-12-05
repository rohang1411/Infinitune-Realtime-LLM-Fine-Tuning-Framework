# GSM8K math word problems, Qwen2.5-0.5B + LoRA

Preset `gsm8k-qwen0.5b` - model `Qwen/Qwen2.5-0.5B` - 300 held-out rows - seed 42

| metric | tuned | base (no adapter) |
|---|---|---|
| numeric_answer_accuracy | 0.3500 [0.2982, 0.4056] | 0.0133 [0.0052, 0.0338] |
| no_answer_rate | 0.0000 | 0.0000 |

Paired difference on `numeric_answer_accuracy` (tuned - base): +0.3367, 95% CI [+0.2800, +0.3900], n=300, exact McNemar p=2.74e-28

Training: 400 steps, loss 0.871 -> 0.354, 2012 tokens/s, 9.9 min, precision fp16, peak GPU 9.647 GB, peak RSS 2.946 GB.
Hardware: {"os": "Linux", "os_release": "6.6.159+", "machine": "x86_64", "python": "3.13.16", "cpu_count": 2, "ram_gb": 12.7, "torch": "2.14.1+cu130", "cuda": true, "gpu": "Tesla T4", "mps": false}. Code 0952b5ce8441f046b6e4ff05fae3028d3aca0ede.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance. Interval values are 95%; numbers are produced by this run only.
