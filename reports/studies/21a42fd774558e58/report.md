# The gate's burden of proof, re-judged on recorded candidates (post hoc)

No new training. The rules were compared after these data had been seen, so this is evidence for what to test next, not a test.

## Clean drifting stream (no damage): updates held back

| rule | margin | updates refused | good updates refused | harmful updates promoted |
|---|---|---|---|---|
| prove_ok | 0.0 | 72 of 84 | 31 of 43 | 0 of 5 |
| refuse_worse | 0.0 | 27 of 84 | 10 of 43 | 0 of 5 |
| prove_ok | 0.01 | 63 of 84 | 24 of 43 | 0 of 5 |
| refuse_worse | 0.01 | 19 of 84 | 7 of 43 | 1 of 5 |
| prove_ok | 0.03 | 43 of 84 | 16 of 43 | 0 of 5 |
| refuse_worse | 0.03 | 9 of 84 | 2 of 43 | 3 of 5 |

## Damaged training labels: candidates promoted

| rule | margin | clean | flip10 | flip25 | flip50 | undertrained |
|---|---|---|---|---|---|---|
| prove_ok | 0.0 | 0 of 8 | 0 of 8 | 0 of 8 | 0 of 8 | 0 of 8 |
| refuse_worse | 0.0 | 7 of 8 | 2 of 8 | 0 of 8 | 0 of 8 | 0 of 8 |
| prove_ok | 0.01 | 0 of 8 | 0 of 8 | 0 of 8 | 0 of 8 | 0 of 8 |
| refuse_worse | 0.01 | 7 of 8 | 5 of 8 | 0 of 8 | 0 of 8 | 0 of 8 |
| prove_ok | 0.03 | 5 of 8 | 1 of 8 | 0 of 8 | 0 of 8 | 0 of 8 |
| refuse_worse | 0.03 | 8 of 8 | 8 of 8 | 1 of 8 | 0 of 8 | 0 of 8 |