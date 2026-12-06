# E2E NLG restaurant descriptions, GPT-2 medium + LoRA

Variant `e2e-gpt2-medium__seed44` - model `gpt2-medium` - 400 held-out rows - seed 44

| metric | tuned | base (no adapter, no examples) | base with 3 examples |
|---|---|---|---|
| bleu_single_ref | 32.5159 [30.6244, 34.2170] | 5.6823 [5.0235, 6.3356] | 16.2178 [15.1457, 17.2115] |
| rouge_l | 0.5164 [0.5010, 0.5319] | 0.2334 [0.2228, 0.2441] | 0.3606 [0.3497, 0.3715] |
| chrf | 61.7157 [60.4475, 62.9907] | 26.9018 [26.0554, 27.8844] | 39.3711 [38.4682, 40.3408] |
| slot_value_present_rate | 0.9195 | 0.2613 | 0.5440 |
| bleu_multi_ref_sacrebleu | 44.7917 | 7.2494 | 22.0015 |

Paired difference on `rouge_l` (tuned - base): +0.2830, 95% CI [+0.2655, +0.2992], n=400

Paired difference on `rouge_l` (tuned - base with 3 examples): +0.1559, 95% CI [+0.1411, +0.1702], n=400

Training: 600 steps, loss 3.112 -> 1.543, 2639 tokens/s, 3.8 min, precision fp16, peak GPU 6.102 GB, peak RSS 3.019 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 16 x accumulation 1, max length 160, loss on response only: True, config hash `f82fff084c30`, scorer v2.
Data: train rows `2e734312277a1101`, eval rows `146c14e07db1f567` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code 522e1dcb09d798524195c1fa3766f3b5a7a3703e.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
