# Clean-stream continual learning (HuffPost 2012-2017, no injected damage)

Pre-registration `96437c2e8c997eb8`; seeds [51, 52, 53]; included [51, 52, 53]. One training run per seed; every arm decides on the same candidate adapters.

## Hypotheses (decided in advance)

- **K1** DOES NOT HOLD: A - S >= 10 points with a 95% interval above 0, in every seed. Per seed: 51: +6.1, 52: +7.9, 53: +8.6 points
- **K2** DOES NOT HOLD: |D - A| <= 2 points in every seed. Per seed: 51: -2.6, 52: -1.5, 53: -2.0 points
- **K3** HOLDS: A - Y >= 2 points in at least 2 of 3 seeds. Per seed: 51: +2.2, 52: +2.1, 53: +2.7 points

## Served accuracy, mean over the 2014-2017 checks (monitor set; % ; seeds in order)

| arm | per seed | mean | promotions per seed |
|---|---|---|---|
| A_no_gate | 75.1 / 75.6 / 75.5 | 75.4 | 23 / 23 / 23 |
| C_two_set | 69.1 / 67.6 / 66.9 | 67.9 | 1 / 1 / 1 |
| D_fresh_only | 72.6 / 74.0 / 73.5 | 73.4 | 5 / 7 / 8 |
| S_frozen | 69.1 / 67.6 / 66.9 | 67.9 | 1 / 1 / 1 |
| Y_yearly | 72.9 / 73.5 / 72.9 | 73.1 | 5 / 5 / 5 |

## Paired differences per seed (points, 95% interval over test rows only)

| pair (first minus second) | seed 51 | seed 52 | seed 53 |
|---|---|---|---|
| A_no_gate-S_frozen | +6.1 [+5.4, +6.8] | +7.9 [+7.1, +8.7] | +8.6 [+7.8, +9.4] |
| A_no_gate-Y_yearly | +2.2 [+1.7, +2.8] | +2.1 [+1.5, +2.7] | +2.7 [+2.1, +3.2] |
| D_fresh_only-A_no_gate | -2.6 [-3.1, -2.0] | -1.5 [-2.1, -1.0] | -2.0 [-2.5, -1.5] |
| C_two_set-A_no_gate | -6.1 [-6.8, -5.4] | -7.9 [-8.7, -7.1] | -8.6 [-9.4, -7.8] |
| Y_yearly-S_frozen | +3.8 [+3.1, +4.5] | +5.8 [+5.1, +6.6] | +5.9 [+5.2, +6.7] |

## Served accuracy by year (mean over seeds, %)

| arm | 2014 | 2015 | 2016 | 2017 |
|---|---|---|---|---|
| A_no_gate | 74.3 | 75.0 | 76.2 | 76.5 |
| C_two_set | 71.7 | 68.1 | 66.1 | 65.1 |
| D_fresh_only | 70.5 | 73.3 | 75.6 | 74.4 |
| S_frozen | 71.7 | 68.1 | 66.1 | 65.1 |
| Y_yearly | 71.7 | 72.0 | 74.5 | 75.0 |

## How to read this

- S_frozen is the continual run's adapter at the start of 2014, held for four years; Y_yearly is a scheduled push of the continually trained adapter, **not** a from-scratch yearly retrain (that would need a separate training run per year and is not part of this test).
- The intervals cover test-sample noise only; training variance is the seed-to-seed spread shown in the per-seed columns. Three seeds is a small number: say so.
- C_two_set is shown against A_no_gate without a hypothesis: the first experiment already measured that the two-set gate refuses most good updates under strong drift.