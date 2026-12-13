# Margin sweep (pair level, from saved scores; no new training)

Each row re-decides the same (candidate, incumbent) pairs the arms actually met, with a different margin. **This is not a counterfactual run**: with another margin the incumbent would have been different from some check on. A run with that margin needs new training (or the exploratory shadow arms of the Kafka run).

## seed 45: 68 pairs, 18 harmful (monitor change <= -3 points), 41 improving (>= +1 point)

| margin | anchor-only (B): harmful promoted | anchor-only (B): improving promoted | two-set (C, fresh margin as registered): harmful promoted | two-set (C): improving promoted |
|---|---|---|---|---|
| 0.01 | 0/18 | 8/41 | 0/18 | 8/41 |
| 0.02 | 0/18 | 10/41 | 0/18 | 10/41 |
| 0.03 | 0/18 | 12/41 | 0/18 | 11/41 |
| 0.04 | 0/18 | 15/41 | 0/18 | 12/41 |
| 0.05 | 0/18 | 17/41 | 0/18 | 13/41 |
| 0.08 | - | - | 0/18 | 13/41 |
| 0.1 | - | - | 0/18 | 17/41 |
