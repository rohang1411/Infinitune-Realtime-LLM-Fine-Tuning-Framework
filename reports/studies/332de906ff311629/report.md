# Fit checker accuracy on cpu (fail)

Machine: Intel64 Family 6 Model 170 Stepping 4, GenuineIntel (Windows 11). Calibration (fitted on the calibration set only): scale 1.250 from n=4.

Held-out median relative error: raw 0.205, calibrated 0.276.

| set | config | status | predicted GB | calibrated GB | measured GB | error raw | error calibrated |
|---|---|---|---|---|---|---|---|
| calibration | distilgpt2 fp32 seq128 mb4 r8 | ok | 1.41 | - | 1.59 | - | - |
| calibration | distilgpt2 fp32 seq256 mb8 r8 | ok | 3.18 | - | 4.02 | - | - |
| calibration | gpt2 fp32 seq256 mb4 r8 | ok | 2.69 | - | 3.59 | - | - |
| calibration | gpt2 fp32 seq128 mb8 r16 | ok | 2.72 | - | 3.35 | - | - |
| held_out | distilgpt2 fp32 seq512 mb8 r16 | ok | 3.47 | 4.34 | 6.19 | 0.438 | 0.298 |
| held_out | gpt2 fp32 seq512 mb4 r32 ckpt | ok | 1.66 | 2.07 | 1.95 | 0.150 | 0.063 |
| held_out | gpt2 fp32 seq384 mb8 r64 | ok | 4.82 | 6.02 | 8.50 | 0.433 | 0.291 |
| held_out | Qwen2.5-0.5B fp32 seq256 mb2 r8 | ok | 5.59 | 6.99 | 5.52 | 0.012 | 0.265 |
| held_out | Qwen2.5-0.5B fp32 seq256 mb4 r16 ckpt | ok | 5.08 | 6.35 | 4.94 | 0.030 | 0.287 |
| held_out | distilgpt2 fp32 seq1024 mb4 r8 ckpt | ok | 1.53 | 1.92 | 2.07 | 0.260 | 0.075 |

| Rule | Met | Value |
|---|---|---|
| F1 median relative error of the calibrated estimate on held-out configs <= 15% | NO | 0.2759 |
| F2 no config judged 'runs' failed with out-of-memory (and the over-memory config is not judged 'runs') | yes | 0 |
| F3 at least 5 of 6 held-out probes finished | yes | 6 |
