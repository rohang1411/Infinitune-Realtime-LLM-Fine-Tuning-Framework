# E2E NLG restaurant descriptions, GPT-2 medium + LoRA

Preset `e2e-gpt2-medium` - model `gpt2-medium` - 400 held-out rows - seed 42

| metric | tuned | base (no adapter) |
|---|---|---|
| bleu_single_ref | 32.1389 [30.2397, 33.9425] | 3.4356 [3.0895, 3.8103] |
| rouge_l | 0.5138 [0.4989, 0.5287] | 0.1873 [0.1800, 0.1947] |
| chrf | 61.0267 [59.6094, 62.1522] | 28.3408 [27.5810, 29.1369] |
| slot_value_present_rate | 0.9140 | 0.3397 |
| bleu_multi_ref_sacrebleu | 44.1712 | 4.4890 |

Paired difference on `rouge_l` (tuned - base): +0.3265, 95% CI [+0.3116, +0.3409], n=400

Training: 600 steps, loss 3.148 -> 1.087, 2667 tokens/s, 3.8 min, precision fp16, peak GPU 5.731 GB, peak RSS 2.535 GB.
Hardware: {"os": "Linux", "os_release": "6.6.159+", "machine": "x86_64", "python": "3.13.16", "cpu_count": 2, "ram_gb": 12.7, "torch": "2.14.1+cu130", "cuda": true, "gpu": "Tesla T4", "mps": false}. Code 0952b5ce8441f046b6e4ff05fae3028d3aca0ede.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance. Interval values are 95%; numbers are produced by this run only.
