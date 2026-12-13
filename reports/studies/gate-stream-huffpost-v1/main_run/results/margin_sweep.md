# Margin sweep (pair level, from saved scores; no new training)

Each row re-decides the same (candidate, incumbent) pairs the arms actually met, with a different margin. **This is not a counterfactual run**: with another margin the incumbent would have been different from some check on. A run with that margin needs new training (or the exploratory shadow arms of the Kafka run).

## seed 42: 52 pairs, 14 harmful (monitor change <= -3 points), 32 improving (>= +1 point)

| margin | anchor-only (B): harmful promoted | anchor-only (B): improving promoted | two-set (C, fresh margin as registered): harmful promoted | two-set (C): improving promoted |
|---|---|---|---|---|
| 0.01 | 1/14 | 6/32 | 0/14 | 5/32 |
| 0.02 | 1/14 | 8/32 | 0/14 | 6/32 |
| 0.03 | 1/14 | 10/32 | 0/14 | 7/32 |
| 0.04 | 1/14 | 11/32 | 0/14 | 7/32 |
| 0.05 | 1/14 | 15/32 | 0/14 | 9/32 |
| 0.08 | - | - | 0/14 | 10/32 |
| 0.1 | - | - | 0/14 | 10/32 |

## seed 43: 59 pairs, 16 harmful (monitor change <= -3 points), 40 improving (>= +1 point)

| margin | anchor-only (B): harmful promoted | anchor-only (B): improving promoted | two-set (C, fresh margin as registered): harmful promoted | two-set (C): improving promoted |
|---|---|---|---|---|
| 0.01 | 0/16 | 12/40 | 0/16 | 9/40 |
| 0.02 | 0/16 | 14/40 | 0/16 | 9/40 |
| 0.03 | 0/16 | 16/40 | 0/16 | 9/40 |
| 0.04 | 0/16 | 18/40 | 0/16 | 10/40 |
| 0.05 | 1/16 | 19/40 | 0/16 | 10/40 |
| 0.08 | - | - | 0/16 | 10/40 |
| 0.1 | - | - | 0/16 | 11/40 |

## seed 44: 52 pairs, 13 harmful (monitor change <= -3 points), 34 improving (>= +1 point)

| margin | anchor-only (B): harmful promoted | anchor-only (B): improving promoted | two-set (C, fresh margin as registered): harmful promoted | two-set (C): improving promoted |
|---|---|---|---|---|
| 0.01 | 0/13 | 9/34 | 0/13 | 10/34 |
| 0.02 | 0/13 | 12/34 | 0/13 | 10/34 |
| 0.03 | 0/13 | 14/34 | 0/13 | 11/34 |
| 0.04 | 0/13 | 18/34 | 0/13 | 12/34 |
| 0.05 | 0/13 | 18/34 | 0/13 | 12/34 |
| 0.08 | - | - | 0/13 | 12/34 |
| 0.1 | - | - | 0/13 | 13/34 |
