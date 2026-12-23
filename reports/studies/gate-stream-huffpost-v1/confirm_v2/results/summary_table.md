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