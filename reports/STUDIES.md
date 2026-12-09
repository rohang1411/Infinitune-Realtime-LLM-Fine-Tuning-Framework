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
