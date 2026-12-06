# E2E NLG restaurant descriptions, GPT-2 medium + LoRA

Variant `e2e-gpt2-medium__seed43` - model `gpt2-medium` - 400 held-out rows - seed 43

| metric | tuned | base (no adapter, no examples) | base with 3 examples |
|---|---|---|---|
| bleu_single_ref | 32.4823 [30.4974, 34.3068] | 5.6823 [5.0235, 6.3356] | 11.7606 [10.7476, 12.7197] |
| rouge_l | 0.5167 [0.5013, 0.5321] | 0.2334 [0.2228, 0.2441] | 0.3905 [0.3785, 0.4025] |
| chrf | 61.4571 [60.1117, 62.6857] | 26.9018 [26.0554, 27.8844] | 34.8957 [33.9435, 35.6747] |
| slot_value_present_rate | 0.9191 | 0.2613 | 0.4876 |
| bleu_multi_ref_sacrebleu | 44.7723 | 7.2494 | 16.9934 |

Paired difference on `rouge_l` (tuned - base): +0.2832, 95% CI [+0.2660, +0.2998], n=400

Paired difference on `rouge_l` (tuned - base with 3 examples): +0.1262, 95% CI [+0.1108, +0.1413], n=400

Training: 600 steps, loss 3.234 -> 1.221, 2641 tokens/s, 3.8 min, precision fp16, peak GPU 6.142 GB, peak RSS 2.888 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 16 x accumulation 1, max length 160, loss on response only: True, config hash `f17789c672d5`, scorer v2.
Data: train rows `116947941f195370`, eval rows `146c14e07db1f567` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 522e1dcb09d798524195c1fa3766f3b5a7a3703e.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
