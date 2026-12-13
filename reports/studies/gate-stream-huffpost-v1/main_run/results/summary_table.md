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