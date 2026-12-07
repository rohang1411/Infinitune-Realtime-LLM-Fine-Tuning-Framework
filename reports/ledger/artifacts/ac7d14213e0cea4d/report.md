# E2E NLG restaurant descriptions, GPT-2 medium + LoRA

Variant `e2e-gpt2-medium__lora_r=4` - model `gpt2-medium` - 400 held-out rows - seed 42 - overrides {'lora_r': 4}

| metric | tuned | base (no adapter, no examples) | base with 3 examples |
|---|---|---|---|
| bleu_single_ref | 31.2218 [29.6679, 32.8734] | 5.6823 [5.0235, 6.3356] | 10.2240 [9.4313, 11.0461] |
| rouge_l | 0.5073 [0.4934, 0.5213] | 0.2334 [0.2228, 0.2441] | 0.3153 [0.3056, 0.3250] |
| chrf | 59.0085 [57.7120, 60.1129] | 26.9018 [26.0554, 27.8844] | 37.3890 [36.5294, 38.1398] |
| slot_value_present_rate | 0.8850 | 0.2613 | 0.3987 |
| bleu_multi_ref_sacrebleu | 43.3812 | 7.2494 | 14.8976 |

Paired difference on `rouge_l` (tuned - base): +0.2739, 95% CI [+0.2580, +0.2899], n=400

Paired difference on `rouge_l` (tuned - base with 3 examples): +0.1920, 95% CI [+0.1772, +0.2069], n=400

Training: 600 steps, loss 3.148 -> 1.147, 2833 tokens/s, 3.6 min, precision fp16, peak GPU 5.666 GB, peak RSS 2.532 GB.
Config: LoRA r=4 alpha=8 dropout=0.05, lr 0.0003, batch 16 x accumulation 1, max length 160, loss on response only: True, config hash `2c73bfc3e6e9`, scorer v2.
Data: train rows `dbd0f2fdf50e84ca`, eval rows `146c14e07db1f567` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code ebfaafa1d972b7e3adbb8caafc00156865610a2d.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
