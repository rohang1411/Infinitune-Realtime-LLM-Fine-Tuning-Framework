# GSM8K math word problems, Qwen2.5-3B + QLoRA (4-bit)

Variant `gsm8k-qwen3b-qlora` - model `Qwen/Qwen2.5-3B` - 200 held-out rows - seed 42

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| numeric_answer_accuracy | 0.6600 [0.5919, 0.7221] | 0.0650 [0.0384, 0.1080] | 0.7700 [0.7069, 0.8229] |
| no_answer_rate | 0.0000 | 0.0000 | 0.0000 |

Paired difference on `numeric_answer_accuracy` (tuned - base): +0.5950, 95% CI [+0.5250, +0.6700], n=200, exact McNemar p=1.43e-33

Paired difference on `numeric_answer_accuracy` (tuned - base with 4 examples): -0.1100, 95% CI [-0.1750, -0.0400], n=200, exact McNemar p=0.0026

Training: 200 steps, loss 0.724 -> 0.308, 468 tokens/s, 21.1 min, precision nf4, peak GPU 5.362 GB, peak RSS 2.426 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0002, batch 2 x accumulation 8, max length 512, loss on response only: True, config hash `52b10732181c`, scorer v2.
Data: train rows `422adbdcc492e223`, eval rows `22031e6d9258de7e` (hashes of the exact rows).
Hardware: NVIDIA L4 (compute capability 8.9, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.18, Colab: True. Code 26b1557442b5f6b12b61acb2cf2945c79f145477.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
