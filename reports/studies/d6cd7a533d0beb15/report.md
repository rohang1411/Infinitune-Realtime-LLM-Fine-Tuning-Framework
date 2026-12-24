# Baselines in the same harness (incomplete)

TF-IDF (1-2 grams) + logistic regression. The regularisation strength is picked by cross-validation on training rows only; test rows are never used to choose anything.

## IMDb

| system | scored on | train rows | n | accuracy | 95% CI (Wilson) | macro-F1 | MCC |
|---|---|---|---|---|---|---|---|
| lr_same_16000_rows | eval_1000 | 16000 | 1000 | 0.912 | [0.893, 0.928] | 0.912 | 0.824 |
| lr_same_16000_rows | full_test | 16000 | 25000 | 0.899 | [0.895, 0.903] | 0.899 | 0.798 |
| lr_all_25000_rows | eval_1000 | 25000 | 1000 | 0.921 | [0.903, 0.936] | 0.921 | 0.842 |
| lr_all_25000_rows | full_test | 25000 | 25000 | 0.906 | [0.902, 0.910] | 0.906 | 0.812 |

## HuffPost 2012 to 2017 (accuracy %, per year of held-out rows)

| probe | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 |
|---|---|---|---|---|---|---|
| P1_trained_on_2012 | 73.8 | 67.5 | 40.3 | 32.0 | 32.2 | 34.5 |
| P2_trained_on_2016 | 39.8 | 45.2 | 46.3 | 53.8 | 65.7 | 60.0 |

Drop 2012 to 2017 for the model trained on 2012: 39.3 points; gain on 2017 from training on 2016 instead: 25.5 points.
