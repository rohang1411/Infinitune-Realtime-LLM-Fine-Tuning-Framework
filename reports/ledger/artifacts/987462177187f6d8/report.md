# E2E NLG restaurant descriptions, GPT-2 medium + LoRA

Variant `e2e-gpt2-medium__label_masking=False` - model `gpt2-medium` - 400 held-out rows - seed 42 - overrides {'label_masking': False}

| metric | tuned | base (no adapter, no examples) | base with 3 examples |
|---|---|---|---|
| bleu_single_ref | 31.1451 [29.2451, 32.6541] | 5.6823 [5.0235, 6.3356] | 10.2240 [9.4313, 11.0461] |
| rouge_l | 0.5104 [0.4959, 0.5248] | 0.2334 [0.2228, 0.2441] | 0.3153 [0.3056, 0.3250] |
| chrf | 58.6843 [57.3590, 59.7378] | 26.9018 [26.0554, 27.8844] | 37.3890 [36.5294, 38.1398] |
| slot_value_present_rate | 0.8824 | 0.2613 | 0.3987 |
| bleu_multi_ref_sacrebleu | 43.3930 | 7.2494 | 14.8976 |

Paired difference on `rouge_l` (tuned - base): +0.2769, 95% CI [+0.2606, +0.2937], n=400

Paired difference on `rouge_l` (tuned - base with 3 examples): +0.1951, 95% CI [+0.1794, +0.2108], n=400

Training: 600 steps, loss 4.414 -> 0.688, 2785 tokens/s, 3.6 min, precision fp16, peak GPU 5.73 GB, peak RSS 2.626 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 16 x accumulation 1, max length 160, loss on response only: False, config hash `19448cbdca89`, scorer v2.
Data: train rows `dbd0f2fdf50e84ca`, eval rows `146c14e07db1f567` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code ebfaafa1d972b7e3adbb8caafc00156865610a2d.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
