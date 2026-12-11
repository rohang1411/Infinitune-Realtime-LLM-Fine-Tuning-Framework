# Training speed and memory: InfiniTune executor vs plain HF Trainer + PEFT (ok)

60 optimiser steps, 2 alternating round(s), median reported. Hardware: Tesla T4. Same weights, same tokenised rows, same LoRA adapter, same batch size, accumulation, learning rate and precision; only the training loop differs.

| preset | model | batch x accum | system | tokens/s (median, range) | peak GPU GB | loss first -> last |
|---|---|---|---|---|---|---|
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | infinitune | 2909 (2792-3025) | 5.32 | 2.864 -> 1.597 |
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | hf_trainer | 2785 (2761-2808) | 5.75 | 3.085 -> 1.645 |
| e2e-gpt2-medium | | | **ratio** | 1.04x speed | 0.92x memory | |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | infinitune | 1993 (1988-1999) | 9.57 | 0.782 -> 0.413 |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | hf_trainer | 2222 (2220-2225) | 8.67 | 0.624 -> 0.458 |
| gsm8k-qwen0.5b | | | **ratio** | 0.90x speed | 1.10x memory | |

A ratio above 1 on speed means the executor processed more tokens per second; below 1 on memory means it used less. Values within the round-to-round range are not a difference.
