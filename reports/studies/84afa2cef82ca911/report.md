# Training speed and memory: InfiniTune executor vs plain HF Trainer + PEFT (ok)

60 optimiser steps, 2 alternating round(s), median reported. Hardware: Tesla T4. Same weights, same tokenised rows, same LoRA adapter, same batch size, accumulation, learning rate and precision; only the training loop differs.

| preset | model | batch x accum | system | tokens/s (median, range) | peak GPU GB | loss first -> last |
|---|---|---|---|---|---|---|
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | infinitune | 2998 (2928-3069) | 5.32 | 2.864 -> 1.597 |
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | infinitune_autocast | 2912 (2881-2943) | 5.91 | 2.865 -> 1.602 |
| e2e-gpt2-medium | gpt2-medium | 16 x 1 | hf_trainer | 2808 (2788-2827) | 5.75 | 3.085 -> 1.645 |
| e2e-gpt2-medium | | | **ratio** | 1.07x speed | 0.92x memory | |
| e2e-gpt2-medium | | | **ratio, autocast** | 1.04x speed | 1.03x memory | |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | infinitune | 2258 (2251-2264) | 9.57 | 0.782 -> 0.413 |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | infinitune_autocast | 2592 (2589-2595) | 8.56 | 0.782 -> 0.413 |
| gsm8k-qwen0.5b | Qwen/Qwen2.5-0.5B | 4 x 4 | hf_trainer | 2434 (2419-2449) | 8.67 | 0.624 -> 0.458 |
| gsm8k-qwen0.5b | | | **ratio** | 0.93x speed | 1.10x memory | |
| gsm8k-qwen0.5b | | | **ratio, autocast** | 1.07x speed | 0.99x memory | |

A ratio above 1 on speed means the executor processed more tokens per second; below 1 on memory means it used less. Values within the round-to-round range are not a difference. The loss columns are not the same statistic across systems (the executor reports its first step and last 10; the Trainer reports averages over logging windows).
