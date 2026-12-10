# Gate cycles on real fine-tunes (ok)

distilgpt2 + LoRA, stanfordnlp/imdb (train split for training rows, test split for the trusted rows); each cycle trains on 1440 fresh rows, scored on 500 trusted test reviews that never train. Gate: non-inferiority margin 0.0, alpha 0.05, 3 repetitions per level. Hardware: Tesla T4.

First model (v1): promoted=True, accuracy 0.88 vs base 0.0 (primary accuracy +0.8800 (95% CI [+0.8520, +0.9060]), p=0.000; guardrails ok)

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta (min..max) |
|---|---|---|---|---|---|---|---|
| no damage | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.867 | 0.880 | -0.013 (-0.030..-0.002) |
| 10% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.851 | 0.880 | -0.029 (-0.038..-0.022) |
| 25% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.782 | 0.881 | -0.098 (-0.114..-0.090) |
| 50% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.535 | 0.881 | -0.346 (-0.370..-0.307) |
| only 15 training steps | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.303 | 0.880 | -0.577 (-0.724..-0.332) |

Same candidates, other non-inferiority margins (accuracy points the new model may lose; offline re-decisions on the recorded scores). Used in the run: 0.0.

| damage | cycles | margin 0.0 | margin 0.01 | margin 0.02 | margin 0.03 | margin 0.05 |
|---|---|---|---|---|---|---|
| no damage | 3 | 0 promoted | 0 promoted | 1 promoted | 2 promoted | 2 promoted |
| 10% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 2 promoted |
| 25% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| 50% of labels flipped | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |
| only 15 training steps | 3 | 0 promoted | 0 promoted | 0 promoted | 0 promoted | 0 promoted |

Each row of `cycles` in `gate_result.json` has the decision, the paired delta with its interval, the p-value and the reasons the gate gave.
