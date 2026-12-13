# Promotion gate in the live stream: results

Status key: **MEASURED** = produced by a real run whose files are in this folder; **NOT RUN** = no data exists. Nothing here is estimated.

- Pre-registration `3aecee1dfe4475509f973fc9a88334df6198c3a80545ffd3bd9b567d9fe7fd61` (frozen 2026-12-13 00:30:50, code 98a4f1aad6c2650e60a2045f02e3e2b492ad9559)
- Transport of the quality runs: **in_process**. A number is only called "via Kafka" when the run's transport is `kafka`.

## Drift probe: MEASURED

# Drift probe

Trained on 5482 rows per probe (P1: 2012, P2: 2016), scored on up to 600 held-out rows per year.

| year | P1 accuracy % | P2 accuracy % | label TV distance from 2012 | new-word share vs 2012 training |
|---|---|---|---|---|
| 2012 | 79.8 |  | 0.000 | 17.8% |
| 2013 | 74.3 |  | 0.076 | 20.1% |
| 2014 | 54.2 |  | 0.327 | 20.5% |
| 2015 | 51.2 |  | 0.430 | 20.4% |
| 2016 | 50.3 | 74.3 | 0.442 | 21.2% |
| 2017 | 46.5 | 72.7 | 0.542 | 22.4% |

Drop 2012 to 2017 (P1): 33.3 points. Gain from recent data (P2 minus P1 on 2017): 26.2 points.
Rule: drop >= 3.0 and gain >= 1.0. **CONTINUE: the data drifts enough for the model to degrade and for fresh data to help.**

## Calibration (record-only, 2012-2013, seed 0): MEASURED

- B margin: {'m_a': 0.01, 'm_f': 0.01} (both_conditions_met); C margins: {'m_a': 0.01, 'm_f': 0.01} (both_conditions_met); R = 6 checks.
- A small sample (about 8 candidates x 3 lags) chose these margins; they are pre-declared, not optimised on the evaluation segment.
- Injections reach -3 points on a candidate: **True** ([('rotate60', -0.26055045871559634), ('single_shuffled', -0.2220039292730845)]).

## Main experiment: MEASURED

Transport: in_process | pre-registration 3aecee1dfe44 | seeds included [42, 43, 44]

| seed | arm | served acc % | in tainted spans % | outside % | anchor acc % | promoted/refused | false promotions | false refusals | damage exposure (checks) | max staleness (steps) | gate share % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | A_no_gate | 66.9 | 65.0 | 75.0 | 63.6 | 23/0 | 5/5 | 0/11 | 17/17 | 0 | 27.4 |
| 42 | B_anchor_only | 67.2 | 66.2 | 71.6 | 84.4 | 1/22 | 0/6 | 13/14 | 0/17 | 2000 | 27.4 |
| 42 | C_two_set | 67.2 | 66.2 | 71.6 | 84.4 | 1/22 | 0/6 | 13/14 | 0/17 | 2000 | 27.4 |
| 42 | D_fresh_only | 72.1 | 72.2 | 71.6 | 77.3 | 5/18 | 0/6 | 9/13 | 14/17 | 600 | 27.4 |
| 43 | A_no_gate | 65.0 | 63.0 | 73.3 | 62.7 | 23/0 | 5/5 | 0/13 | 17/17 | 0 | 28.2 |
| 43 | B_anchor_only | 67.2 | 66.3 | 70.8 | 84.9 | 1/22 | 0/7 | 13/14 | 0/17 | 2000 | 28.2 |
| 43 | C_two_set | 67.2 | 66.3 | 70.8 | 84.9 | 1/22 | 0/7 | 13/14 | 0/17 | 2000 | 28.2 |
| 43 | D_fresh_only | 70.4 | 71.4 | 66.4 | 76.4 | 4/19 | 0/6 | 11/14 | 14/17 | 800 | 28.2 |
| 44 | A_no_gate | 62.9 | 60.3 | 74.0 | 63.6 | 23/0 | 4/4 | 0/13 | 17/17 | 0 | 26.6 |
| 44 | B_anchor_only | 67.1 | 66.2 | 70.8 | 85.0 | 1/22 | 0/6 | 13/14 | 0/17 | 2000 | 26.6 |
| 44 | C_two_set | 67.1 | 66.2 | 70.8 | 85.0 | 1/22 | 0/6 | 13/14 | 0/17 | 2000 | 26.6 |
| 44 | D_fresh_only | 71.8 | 72.1 | 70.8 | 79.1 | 6/17 | 0/6 | 8/13 | 14/17 | 600 | 26.6 |

| hypothesis | result | criterion |
|---|---|---|
| H1 | DOES NOT HOLD | A's damage exposure > 0 and C's mean served accuracy during tainted spans beats A's by >= 3 points, in every seed |
| H2 | DOES NOT HOLD | B refuses more improving candidates than C (summed over seeds) AND C beats B by >= 1 point in at least 2 of 3 seeds |
| H3 | DOES NOT HOLD | C's false promotions <= B's (summed) AND C trails A by no more than 1 point outside tainted spans, in every seed |

![served accuracy over time](served_accuracy.png)

### Paired differences in served accuracy (mean over evaluation checks, row-level bootstrap 95% interval; test-sample noise only)

- seed 42, C_two_set-A_no_gate: +0.28 points [-0.60, +1.12] over 21 checks
- seed 42, C_two_set-B_anchor_only: +0.00 points [+0.00, +0.00] over 21 checks
- seed 42, B_anchor_only-A_no_gate: +0.28 points [-0.60, +1.12] over 21 checks
- seed 43, C_two_set-A_no_gate: +2.17 points [+1.33, +3.04] over 21 checks
- seed 43, C_two_set-B_anchor_only: +0.00 points [+0.00, +0.00] over 21 checks
- seed 43, B_anchor_only-A_no_gate: +2.17 points [+1.33, +3.04] over 21 checks
- seed 44, C_two_set-A_no_gate: +4.21 points [+3.34, +5.06] over 21 checks
- seed 44, C_two_set-B_anchor_only: +0.00 points [+0.00, +0.00] over 21 checks
- seed 44, B_anchor_only-A_no_gate: +4.21 points [+3.34, +5.06] over 21 checks

### Pair-level margin sensitivity (not a counterfactual path): promotions of harmful / improving candidate-vs-incumbent pairs

```
{
 "42": {
  "n_pairs": 52,
  "n_harmful": 14,
  "n_improving": 32,
  "B_anchor_only_by_margin": {
   "0.01": {
    "harmful_promoted": 1,
    "improving_promoted": 6
   },
   "0.02": {
    "harmful_promoted": 1,
    "improving_promoted": 8
   },
   "0.03": {
    "harmful_promoted": 1,
    "improving_promoted": 10
   },
   "0.04": {
    "harmful_promoted": 1,
    "improving_promoted": 11
   },
   "0.05": {
    "harmful_promoted": 1,
    "improving_promoted": 15
   }
  },
  "C_two_set": {
   "holm": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 14,
    "n_improving": 32,
    "harmful_promoted": 0,
    "improving_promoted": 5
   },
   "none": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 14,
    "n_improving": 32,
    "harmful_promoted": 0,
    "improving_promoted": 5
   }
  }
 },
 "43": {
  "n_pairs": 59,
  "n_harmful": 16,
  "n_improving": 40,
  "B_anchor_only_by_margin": {
   "0.01": {
    "harmful_promoted": 0,
    "improving_promoted": 12
   },
   "0.02": {
    "harmful_promoted": 0,
    "improving_promoted": 14
   },
   "0.03": {
    "harmful_promoted": 0,
    "improving_promoted": 16
   },
   "0.04": {
    "harmful_promoted": 0,
    "improving_promoted": 18
   },
   "0.05": {
    "harmful_promoted": 1,
    "improving_promoted": 19
   }
  },
  "C_two_set": {
   "holm": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 16,
    "n_improving": 40,
    "harmful_promoted": 0,
    "improving_promoted": 9
   },
   "none": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 16,
    "n_improving": 40,
    "harmful_promoted": 0,
    "improving_promoted": 9
   }
  }
 },
 "44": {
  "n_pairs": 52,
  "n_harmful": 13,
  "n_improving": 34,
  "B_anchor_only_by_margin": {
   "0.01": {
    "harmful_promoted": 0,
    "improving_promoted": 9
   },
   "0.02": {
    "harmful_promoted": 0,
    "improving_promoted": 12
   },
   "0.03": {
    "harmful_promoted": 0,
    "improving_promoted": 14
   },
   "0.04": {
    "harmful_promoted": 0,
    "improving_promoted": 18
   },
   "0.05": {
    "harmful_promoted": 0,
    "improving_promoted": 18
   }
  },
  "C_two_set": {
   "holm": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 13,
    "n_improving": 34,
    "harmful_promoted": 0,
    "improving_promoted": 10
   },
   "none": {
    "margins": {
     "m_f": 0.01,
     "m_a": 0.01
    },
    "n_harmful": 13,
    "n_improving": 34,
    "harmful_promoted": 0,
    "improving_promoted": 10
   }
  }
 }
}
```

## Limits

- Intervals cover test-sample noise only; training variance is shown by the individual seeds (three), never averaged into a confidence interval.
- Margins were chosen on a small calibration sample (stated above) by one rule for every arm.
- Arms B, C and D are shadow policies over the candidates of one training run per seed; only the publishing policy's adapters were sent (to an in-process receiver that verified every frame).
- The dataset licence sources disagree (Wild-Time README: CC0; Hugging Face mirror: cc-by-4.0).