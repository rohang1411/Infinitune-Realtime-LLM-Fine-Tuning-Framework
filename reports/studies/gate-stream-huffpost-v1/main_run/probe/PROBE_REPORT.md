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