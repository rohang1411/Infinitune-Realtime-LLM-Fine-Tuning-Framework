# Confirmation run with a moving anchor: results

Status key: **MEASURED** = produced by a real run whose files are in this folder; **NOT RUN** = no data exists. Nothing here is estimated.

- Pre-registration `89395bc3262fe4221727348b3e5605813459afe1c5c7ad10deca8c8c0f7b7946` (frozen 2026-12-13 09:36:20, code b86e04ab2864f8cdf220c0a585529b3cdcdf8b4a)
- Transport of the quality runs: **in_process**. A number is only called "via Kafka" when the run's transport is `kafka`.

## Drift probe, calibration and R: inherited, NOT re-measured here

- Taken from the frozen first pre-registration `3aecee1dfe4475509f973fc9a88334df6198c3a80545ffd3bd9b567d9fe7fd61` (reports/studies/gate-stream-huffpost-v1/main_run/prereg.json): margins C = 0.01 / 0.01, R = 6 checks.
- Same data as the first experiment: True

## Main experiment: MEASURED

Transport: in_process | pre-registration 89395bc3262f | seeds included [45]

| seed | arm | served acc % | in tainted spans % | outside % | anchor acc % | promoted/refused | false promotions | false refusals | damage exposure (checks) | max staleness (steps) | gate share % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 45 | A_no_gate | 65.3 | 63.2 | 74.1 | 64.8 | 23/0 | 4/4 | 0/10 | 17/17 | 0 | 59.0 |
| 45 | C_two_set | 64.9 | 63.8 | 69.1 | 83.8 | 1/22 | 0/6 | 14/15 | 0/17 | 2000 | 59.0 |
| 45 | D_fresh_only | 72.6 | 73.4 | 69.1 | 77.4 | 5/18 | 0/6 | 6/11 | 17/17 | 500 | 59.0 |
| 45 | F_two_set_lagged | 67.7 | 68.7 | 63.3 | 78.8 | 2/21 | 0/6 | 12/14 | 10/17 | 1100 | 59.0 |
| 45 | G_two_set_wide_anchor | 72.6 | 73.4 | 69.1 | 77.4 | 5/18 | 0/6 | 6/11 | 17/17 | 500 | 59.0 |

| hypothesis | result | criterion |
|---|---|---|
| H4 | DOES NOT HOLD | F promotes at most 1 harmful candidate summed over seeds AND the version F serves has trained on damaged rows in at most 2 checks per seed (A's exposure > 0 in every seed) |
| H5 | DOES NOT HOLD | F refuses at most half of the improving candidates in every seed AND fewer than C in total |
| H6 | DOES NOT HOLD | F's mean served accuracy beats C's by >= 2 points in at least 2 of 3 seeds AND F trails A by no more than 2 points outside the damaged spans in every seed |

![served accuracy over time](served_accuracy.png)

### Paired differences in served accuracy (mean over evaluation checks, row-level bootstrap 95% interval; test-sample noise only)

- seed 45, C_two_set-A_no_gate: -0.42 points [-1.32, +0.39] over 21 checks
- seed 45, F_two_set_lagged-C_two_set: +2.84 points [+2.14, +3.62] over 21 checks
- seed 45, F_two_set_lagged-A_no_gate: +2.42 points [+1.61, +3.17] over 21 checks
- seed 45, G_two_set_wide_anchor-C_two_set: +7.71 points [+7.04, +8.46] over 21 checks

### Pair-level margin sensitivity (not a counterfactual path): promotions of harmful / improving candidate-vs-incumbent pairs

```
{
 "45": {
  "n_pairs": 68,
  "n_harmful": 18,
  "n_improving": 41,
  "B_anchor_only_by_margin": {
   "0.01": {
    "harmful_promoted": 0,
    "improving_promoted": 8
   },
   "0.02": {
    "harmful_promoted": 0,
    "improving_promoted": 10
   },
   "0.03": {
    "harmful_promoted": 0,
    "improving_promoted": 12
   },
   "0.04": {
    "harmful_promoted": 0,
    "improving_promoted": 15
   },
   "0.05": {
    "harmful_promoted": 0,
    "improving_promoted": 17
   }
  },
  "C_two_set": {
   "holm": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 8
   },
   "none": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 8
   }
  },
  "C_two_set_by_anchor_margin": {
   "0.01": {
    "m_f": 0.01,
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 8
   },
   "0.02": {
    "m_f": 0.01,
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 10
   },
   "0.03": {
    "m_f": 0.01,
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 11
   },
   "0.04": {
    "m_f": 0.01,
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 12
   },
   "0.05": {
    "m_f": 0.01,
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 13
   },
   "0.08": {
    "m_f": 0.01,
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 13
   },
   "0.1": {
    "m_f": 0.01,
    "n_harmful": 18,
    "n_improving": 41,
    "harmful_promoted": 0,
    "improving_promoted": 17
   }
  }
 }
}
```

## Limits

- The design (arm F, the margins of G) was made after seeing the first experiment's seeds 42-44; these seeds (new) test it, the dataset is the same one.
- Arm G's anchor margin was chosen after the first experiment: it is descriptive only and carries no hypothesis.
- Intervals cover test-sample noise only; training variance is shown by the individual seeds (three), never averaged into a confidence interval.
- Arms C, D, F and G are shadow policies over the candidates of one training run per seed; only arm A's adapters were sent (to an in-process receiver). This is NOT a Kafka run.
- The dataset licence sources disagree (Wild-Time README: CC0; Hugging Face mirror: cc-by-4.0).