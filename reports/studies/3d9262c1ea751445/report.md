# Gate cycles on real fine-tunes (ok)

distilgpt2 + LoRA, stanfordnlp/imdb (train split for training rows, test split for the trusted rows); each cycle trains on 1440 fresh rows, scored on 500 trusted test reviews that never train. Gate: non-inferiority margin 0.0, alpha 0.05, 3 repetitions per level. Hardware: CPU.

First model (v1): promoted=True, accuracy 0.88 vs base 0.0 (primary accuracy +0.8800 (95% CI [+0.8520, +0.9060]), p=0.000; guardrails ok)

| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta (min..max) |
|---|---|---|---|---|---|---|---|
| no damage | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.866 | 0.880 | -0.014 (-0.030..-0.004) |
| 10% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.849 | 0.880 | -0.031 (-0.038..-0.026) |
| 25% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.775 | 0.881 | -0.105 (-0.114..-0.092) |
| 50% of labels flipped | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.530 | 0.881 | -0.351 (-0.376..-0.313) |
| only 15 training steps | 3 | 0 | 3 | 0.00 [0.00, 0.56] | 0.305 | 0.880 | -0.575 (-0.724..-0.332) |

Each row of `cycles` in `gate_result.json` has the decision, the paired delta with its interval, the p-value and the reasons the gate gave.
