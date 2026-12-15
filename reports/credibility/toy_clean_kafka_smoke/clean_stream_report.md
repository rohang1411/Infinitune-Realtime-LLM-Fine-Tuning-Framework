# Clean-stream continual learning (HuffPost 2012-2017, no injected damage)

Pre-registration `a8a8ebfc073a979e`; seeds [51]; included [51]. One training run per seed; every arm decides on the same candidate adapters.

## Hypotheses (decided in advance)

- **K1** HOLDS: A - S >= 10 points with a 95% interval above 0, in every seed. Per seed: 51: +11.1 points
- **K2** HOLDS: |D - A| <= 2 points in every seed. Per seed: 51: -0.2 points
- **K3** HOLDS: A - Y >= 2 points in at least 1 of 1 seeds. Per seed: 51: +2.4 points

## Served accuracy, mean over the 2014-2017 checks (monitor set; % ; seeds in order)

| arm | per seed | mean | promotions per seed |
|---|---|---|---|
| A_no_gate | 98.1 | 98.1 | 21 |
| C_two_set | 87.1 | 87.1 | 5 |
| D_fresh_only | 97.9 | 97.9 | 19 |
| S_frozen | 87.1 | 87.1 | 1 |
| Y_yearly | 95.7 | 95.7 | 4 |

## Paired differences per seed (points, 95% interval over test rows only)

| pair (first minus second) | seed 51 |
|---|---|
| A_no_gate-S_frozen | +11.1 [+9.7, +12.5] |
| A_no_gate-Y_yearly | +2.4 [+1.8, +3.1] |
| D_fresh_only-A_no_gate | -0.2 [-0.6, +0.2] |
| C_two_set-A_no_gate | -11.1 [-12.5, -9.7] |
| Y_yearly-S_frozen | +8.6 [+7.2, +10.1] |

## Served accuracy by year (mean over seeds, %)

| arm | 2014 | 2015 | 2016 | 2017 |
|---|---|---|---|---|
| A_no_gate | 97.2 | 95.9 | 100.0 | 99.4 |
| C_two_set | 97.2 | 81.5 | 83.0 | 84.4 |
| D_fresh_only | 97.2 | 95.2 | 100.0 | 99.4 |
| S_frozen | 97.2 | 81.5 | 83.0 | 84.4 |
| Y_yearly | 97.2 | 85.6 | 100.0 | 99.4 |

## How to read this

- S_frozen is the continual run's adapter at the start of 2014, held for four years; Y_yearly is a scheduled push of the continually trained adapter, **not** a from-scratch yearly retrain (that would need a separate training run per year and is not part of this test).
- The intervals cover test-sample noise only; training variance is the seed-to-seed spread shown in the per-seed columns. Three seeds is a small number: say so.
- C_two_set is shown against A_no_gate without a hypothesis: the first experiment already measured that the two-set gate refuses most good updates under strong drift.