# E2E NLG restaurant descriptions, GPT-2 medium + LoRA

Variant `e2e-gpt2-medium__max_steps=300` - model `gpt2-medium` - 400 held-out rows - seed 42 - overrides {'max_steps': 300}

| metric | tuned | base (no adapter, no examples) | base with 3 examples |
|---|---|---|---|
| bleu_single_ref | 29.3870 [27.6427, 31.0000] | 5.6823 [5.0235, 6.3356] | 10.2240 [9.4313, 11.0461] |
| rouge_l | 0.5019 [0.4878, 0.5159] | 0.2334 [0.2228, 0.2441] | 0.3153 [0.3056, 0.3250] |
| chrf | 56.9308 [55.7426, 58.0596] | 26.9018 [26.0554, 27.8844] | 37.3890 [36.5294, 38.1398] |
| slot_value_present_rate | 0.8441 | 0.2613 | 0.3987 |
| bleu_multi_ref_sacrebleu | 41.6937 | 7.2494 | 14.8976 |

Paired difference on `rouge_l` (tuned - base): +0.2684, 95% CI [+0.2519, +0.2854], n=400

Paired difference on `rouge_l` (tuned - base with 3 examples): +0.1865, 95% CI [+0.1719, +0.2009], n=400

Training: 300 steps, loss 3.091 -> 1.403, 2749 tokens/s, 1.8 min, precision fp16, peak GPU 5.581 GB, peak RSS 2.653 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0003, batch 16 x accumulation 1, max length 160, loss on response only: True, config hash `aca39639fb8d`, scorer v2.
Data: train rows `d290a85dee0b3c75`, eval rows `146c14e07db1f567` (hashes of the exact rows).
Hardware: Tesla T4 (compute capability 7.5, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.16, Colab: True. Code ebfaafa1d972b7e3adbb8caafc00156865610a2d.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
