# Fit checker accuracy on cuda (fail)

Machine: NVIDIA L4 (Linux 6.6.159+). Calibration (fitted on the calibration set only): scale 1.024 from n=4.

Held-out median relative error: raw 0.276, calibrated 0.260.

| set | config | status | predicted GB | calibrated GB | measured GB | error raw | error calibrated |
|---|---|---|---|---|---|---|---|
| calibration | gpt2-medium fp16 seq256 mb4 r8 | ok | 3.34 | - | 3.88 | - | - |
| calibration | Qwen2.5-0.5B bf16 seq256 mb4 r8 | ok | 5.34 | - | 4.72 | - | - |
| calibration | Qwen2.5-0.5B bf16 seq512 mb2 r16 | ok | 4.11 | - | 3.38 | - | - |
| calibration | gpt2-medium fp16 seq512 mb8 r16 | ok | 7.36 | - | 11.38 | - | - |
| held_out | Qwen2.5-0.5B bf16 seq1024 mb4 r16 | ok | 9.58 | 9.81 | 8.00 | 0.198 | 0.226 |
| held_out | Qwen2.5-0.5B bf16 seq1024 mb8 r32 ckpt | ok | 4.56 | 4.67 | 3.31 | 0.381 | 0.414 |
| held_out | gpt2-medium fp16 seq768 mb4 r64 | ok | 6.14 | 6.28 | 8.89 | 0.310 | 0.294 |
| held_out | Qwen2.5-1.5B bf16 seq512 mb2 r16 | ok | 8.65 | 8.86 | 7.58 | 0.141 | 0.168 |
| held_out | Qwen2.5-1.5B bf16 seq1024 mb4 r16 ckpt | ok | 6.02 | 6.16 | 4.52 | 0.332 | 0.364 |
| held_out | distilgpt2 fp16 seq512 mb16 r8 | ok | 3.86 | 3.96 | 5.10 | 0.242 | 0.224 |
| oom | Qwen2.5-3B fp32 seq2048 mb16 r64 | error | 208.59 | - | - | - | - |

| Rule | Met | Value |
|---|---|---|
| F1 median relative error of the calibrated estimate on held-out configs <= 15% | NO | 0.2599 |
| F2 no config judged 'runs' failed with out-of-memory (and the over-memory config is not judged 'runs') | yes | 0 |
| F3 at least 5 of 6 held-out probes finished | yes | 6 |
