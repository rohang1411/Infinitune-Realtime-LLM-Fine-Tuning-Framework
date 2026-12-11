# Gate cycles on real fine-tunes (ok)

distilgpt2 + LoRA, stanfordnlp/imdb (train split for training rows, test split for the trusted rows); each cycle trains on 1440 fresh rows, scored on 500 trusted test reviews that never train. Gate: non-inferiority margin 0.03, alpha 0.05, 5 repetitions per level. Hardware: Tesla T4.

First model (v1): promoted=True, accuracy 0.8717434869739479 vs base 0.0 (primary accuracy +0.8717 (95% CI [+0.8437, +0.9018]), p=0.000; guardrails ok)

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta (min..max) |
|---|---|---|---|---|---|---|---|
| no damage | 5 | 4 | 1 | 0.80 [0.38, 0.96] | 0.864 | 0.870 | -0.006 (-0.014..0.002) |
| 10% of labels flipped | 5 | 1 | 4 | 0.20 [0.04, 0.62] | 0.849 | 0.870 | -0.022 (-0.038..-0.002) |
| 25% of labels flipped | 5 | 0 | 5 | 0.00 [0.00, 0.43] | 0.794 | 0.870 | -0.076 (-0.094..-0.048) |
| 50% of labels flipped | 5 | 0 | 5 | 0.00 [0.00, 0.43] | 0.512 | 0.870 | -0.358 (-0.386..-0.335) |
| only 15 training steps | 5 | 0 | 5 | 0.00 [0.00, 0.43] | 0.536 | 0.871 | -0.335 (-0.436..-0.274) |

Same candidates, other non-inferiority margins (accuracy points the new model may lose; offline re-decisions on the recorded scores). Used in the run: 0.03.

| damage | cycles | margin 0.0 | margin 0.01 | margin 0.02 | margin 0.03 | margin 0.05 |
|---|---|---|---|---|---|---|
| no damage | 5 | 0 promoted | 0 promoted | 2 promoted | 4 promoted | 5 promoted |
| 10% of labels flipped | 5 | 0 promoted | 0 promoted | 0 promoted | 1 promoted | 3 promoted |
| 25% of labels flipped | 5 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| 50% of labels flipped | 5 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| only 15 training steps | 5 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |

Each row of `cycles` in `gate_result.json` has the decision, the paired delta with its interval, the p-value and the reasons the gate gave.
