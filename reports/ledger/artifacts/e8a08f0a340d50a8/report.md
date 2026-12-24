# GSM8K math word problems, Qwen2.5-1.5B + LoRA

Variant `gsm8k-qwen1.5b` - model `Qwen/Qwen2.5-1.5B` - 300 held-out rows - seed 42

| metric | tuned | base (no adapter, no examples) | base with 4 examples |
|---|---|---|---|
| numeric_answer_accuracy | 0.5700 [0.5134, 0.6248] | 0.0900 [0.0626, 0.1278] | 0.6067 [0.5504, 0.6603] |
| no_answer_rate | 0.0000 | 0.0000 | 0.0000 |

Paired difference on `numeric_answer_accuracy` (tuned - base): +0.4800, 95% CI [+0.4167, +0.5433], n=300, exact McNemar p=2.44e-36

Paired difference on `numeric_answer_accuracy` (tuned - base with 4 examples): -0.0367, 95% CI [-0.0867, +0.0133], n=300, exact McNemar p=0.177

Training: 300 steps, loss 0.615 -> 0.259, 791 tokens/s, 18.8 min, precision bf16, peak GPU 5.365 GB, peak RSS 2.28 GB.
Config: LoRA r=16 alpha=32 dropout=0.05, lr 0.0002, batch 2 x accumulation 8, max length 512, loss on response only: True, config hash `4372d9dc941b`, scorer v2.
Data: train rows `b0af1e7805e031bd`, eval rows `990e73856382fcf0` (hashes of the exact rows).
Hardware: NVIDIA L4 (compute capability 8.9, driver 580.82.07, CUDA 13.0), torch 2.14.1+cu130, transformers 5.3.0, peft 0.18.1, datasets 4.8.2, Python 3.13.18, Colab: True. Code 26b1557442b5f6b12b61acb2cf2945c79f145477.

Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). Interval values are 95%; numbers are produced by this run only.
