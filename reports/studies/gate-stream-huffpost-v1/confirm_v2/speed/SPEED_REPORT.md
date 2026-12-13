# Speed probe

Hardware: `{"cuda": true, "gpu": "NVIDIA L4", "gpu_memory_gb": 22.0, "compute_capability": "8.9"}`

| variant | s/step (median) | peak GPU GB | adapter distance from as-run | same maths |
|---|---|---|---|---|
| as_run | 1.060 | 1.72 | 0.0000 | yes |
| cleanup_every_50 | 0.764 | 1.72 | 0.0000 | yes |
| cleanup_every_50_no_checkpointing | 0.445 | 2.29 | 0.0000 | yes |
| micro_batch_16_not_adopted | 0.238 | 3.55 | - | NO (measured only) |

| gate batch size | seconds for the probe rows | identical predictions | largest log-probability difference | peak GPU GB |
|---|---|---|---|---|
| 32 | 2.231 | 100.0% | 0.000 | 4.27 |
| 64 | 2.038 | 100.0% | 0.031 | 7.56 |
| 128 | 2.092 | 100.0% | 0.032 | 10.75 |

Decision notes:

- cleanup_every_50: 0.764 s/step (28% faster than the previous best), adapter distance 0.0000, adopted so far
- cleanup_every_50_no_checkpointing: 0.445 s/step (42% faster than the previous best), adapter distance 0.0000, adopted so far
- gate batch 64: 2.0 s, less than 10% faster; not adopted
- gate batch 128: 2.1 s, less than 10% faster; not adopted

**Chosen speed settings:** `{"cleanup_every_steps": 50, "gradient_checkpointing": false}` (predicted training speed-up 2.38x)

Only speed settings are ever changed (they do not change what is computed). Experiment settings stay as pre-registered.