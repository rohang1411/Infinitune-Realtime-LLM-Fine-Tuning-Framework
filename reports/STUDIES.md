# Studies: promotion gate on real fine-tunes, training speed and memory

Generated from `reports/studies/index.jsonl` by `infinitune bench ingest`; do not edit by hand. Each section links to the original result file (per-cycle decisions, per-round measurements, the full config and environment).

## Promotion-gate cycles: 2026-12-09 Colab T4 session F: first real promotion-gate cycles (16 cycles, IMDb + DistilGPT-2 + LoRA) [3d9262c1ea751445](studies/3d9262c1ea751445/gate_result.json)

Hardware Tesla T4; code `14f6651f9e945d9fe269191e592887844142e29b`; status ok; wall 1071 s.

distilgpt2 + LoRA on IMDb; 1440 fresh rows per cycle, 500 trusted test reviews; first model promoted over base: True.

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta |
|---|---|---|---|---|---|---|---|
| no damage | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.866 | 0.880 | -0.014 |
| 10% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.849 | 0.880 | -0.031 |
| 25% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.775 | 0.881 | -0.105 |
| 50% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.530 | 0.881 | -0.351 |
| only 15 training steps | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.305 | 0.880 | -0.575 |

## Promotion-gate cycles: 2026-12-10 Colab T4 session G: gate cycles rerun with per-example scores and margin sweep (same seed 42 as session F) [da5247aa9d276dca](studies/da5247aa9d276dca/gate_result.json)

Hardware Tesla T4; code `67f262d1d24dad4164094caa183cc383ef700588`; status ok; wall 990 s.

distilgpt2 + LoRA on IMDb; 1440 fresh rows per cycle, 500 trusted test reviews; first model promoted over base: True.

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta |
|---|---|---|---|---|---|---|---|
| no damage | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.867 | 0.880 | -0.013 |
| 10% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.851 | 0.880 | -0.029 |
| 25% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.782 | 0.881 | -0.098 |
| 50% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.535 | 0.881 | -0.346 |
| only 15 training steps | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.303 | 0.880 | -0.577 |

Same trained candidates, other non-inferiority margins (offline re-decisions on the recorded per-example scores; the run used 0.0):

| damage | cycles | margin 0.0 | margin 0.01 | margin 0.02 | margin 0.03 | margin 0.05 |
|---|---|---|---|---|---|---|
| no damage | 3 | 0 promoted | 0 promoted | 1 promoted | 2 promoted | 2 promoted |
| 10% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 2 promoted |
| 25% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| 50% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| only 15 training steps | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
