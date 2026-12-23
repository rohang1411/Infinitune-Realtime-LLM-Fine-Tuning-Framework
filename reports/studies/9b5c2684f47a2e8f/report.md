# Test 8 check: can HuffPost support anchor-only damage?

| damaged category | anchor share | fresh share | monitor share | anchor / fresh | verdict |
|---|---|---|---|---|---|
| TRAVEL | 0.413 | 0.169 | 0.164 | 2.4 | NOT POSSIBLE ON THIS DATA |

Rule, written in advance: POSSIBLE if the anchor share is at least 0.1 and at least 3 times the fresh share. A consistent wrong label on that category can cost each held-out set at most about its share, so the ratio bounds how much more the anchor can see than the fresh window.
Category rule: max old_share / recent_share among categories with old_share >= 0.05 and >= 200 old rows.
Raw file sha256 2cfc51fa4a82a96ecbe251fa383737aa1dea2e0a517f61dece633fcc25a4a065.

## What the gate would score at the damaged checks (extra information, does not change the verdict)

| step | stream date | anchor share | fresh-window share | anchor / fresh window | share of the next six months |
|---|---|---|---|---|---|
| 1500 | 2015-06-03 | 0.413 | 0.084 | 4.9 | 0.032 |
| 1600 | 2015-07-25 | 0.413 | 0.085 | 4.9 | 0.025 |
| 2400 | 2016-10-26 | 0.413 | 0.031 | 13.2 | 0.042 |
| 2500 | 2017-01-09 | 0.413 | 0.028 | 15.0 | 0.033 |

The rule compares the anchor with the whole fresh POOL (2012-2017), which includes the old era. The gate scores only the most recent rows of that pool.
