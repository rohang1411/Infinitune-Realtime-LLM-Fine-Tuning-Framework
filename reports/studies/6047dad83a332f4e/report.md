# Baselines in the same harness (incomplete)

TF-IDF (1-2 grams) + logistic regression. The regularisation strength is picked by cross-validation on training rows only; test rows are never used to choose anything.

## IMDb

| system | scored on | train rows | n | accuracy | 95% CI (Wilson) | macro-F1 | MCC |
|---|---|---|---|---|---|---|---|
| lr_random_16000_rows_draw42 | eval_1000 | 16000 | 1000 | 0.913 | [0.894, 0.929] | 0.913 | 0.826 |
| lr_random_16000_rows_draw42 | full_test | 16000 | 25000 | 0.900 | [0.896, 0.903] | 0.900 | 0.799 |
| lr_random_16000_rows_draw43 | eval_1000 | 16000 | 1000 | 0.909 | [0.890, 0.925] | 0.909 | 0.818 |
| lr_random_16000_rows_draw43 | full_test | 16000 | 25000 | 0.901 | [0.897, 0.905] | 0.901 | 0.802 |
| lr_random_16000_rows_draw44 | eval_1000 | 16000 | 1000 | 0.911 | [0.892, 0.927] | 0.911 | 0.822 |
| lr_random_16000_rows_draw44 | full_test | 16000 | 25000 | 0.901 | [0.897, 0.904] | 0.901 | 0.801 |
| lr_all_25000_rows | eval_1000 | 25000 | 1000 | 0.921 | [0.903, 0.936] | 0.921 | 0.842 |
| lr_all_25000_rows | full_test | 25000 | 25000 | 0.906 | [0.902, 0.910] | 0.906 | 0.812 |

Recorded DistilGPT-2 + LoRA (ledger) against the baseline on the same 1,000 reviews, in points:

| tuned seed | tuned acc | baseline | baseline acc | tuned minus baseline | 95% CI |
|---|---|---|---|---|---|
| 42 | 0.919 | lr_random_16000_rows_draw42 | 0.913 | +0.6 | [-1.8, +3.0] |
| 42 | 0.919 | lr_random_16000_rows_draw43 | 0.909 | +1.0 | [-1.5, +3.5] |
| 42 | 0.919 | lr_random_16000_rows_draw44 | 0.911 | +0.8 | [-1.7, +3.3] |
| 42 | 0.919 | lr_all_25000_rows | 0.921 | -0.2 | [-2.6, +2.2] |
| 43 | 0.918 | lr_random_16000_rows_draw42 | 0.913 | +0.5 | [-2.0, +3.0] |
| 43 | 0.918 | lr_random_16000_rows_draw43 | 0.909 | +0.9 | [-1.6, +3.4] |
| 43 | 0.918 | lr_random_16000_rows_draw44 | 0.911 | +0.7 | [-1.8, +3.2] |
| 43 | 0.918 | lr_all_25000_rows | 0.921 | -0.3 | [-2.7, +2.1] |
| 44 | 0.916 | lr_random_16000_rows_draw42 | 0.913 | +0.3 | [-2.2, +2.8] |
| 44 | 0.916 | lr_random_16000_rows_draw43 | 0.909 | +0.7 | [-1.8, +3.2] |
| 44 | 0.916 | lr_random_16000_rows_draw44 | 0.911 | +0.5 | [-2.0, +3.0] |
| 44 | 0.916 | lr_all_25000_rows | 0.921 | -0.5 | [-2.9, +1.9] |

same 1,000 rows; independent-sample interval, wider than a paired one

Paired, review by review (only the tuned seeds whose predictions were stored):

| tuned seed | baseline | tuned minus baseline | 95% CI | only tuned right | only baseline right | exact McNemar p |
|---|---|---|---|---|---|---|
| 43 | lr_random_16000_rows_draw42 | +0.5 | [-1.3, +2.3] | 46 | 41 | 0.668 |
| 43 | lr_random_16000_rows_draw43 | +0.9 | [-1.0, +2.8] | 53 | 44 | 0.417 |
| 43 | lr_random_16000_rows_draw44 | +0.7 | [-1.2, +2.6] | 49 | 42 | 0.530 |
| 43 | lr_all_25000_rows | -0.3 | [-2.0, +1.4] | 38 | 41 | 0.822 |
| 44 | lr_random_16000_rows_draw42 | +0.3 | [-1.5, +2.1] | 46 | 43 | 0.832 |
| 44 | lr_random_16000_rows_draw43 | +0.7 | [-1.2, +2.6] | 53 | 46 | 0.547 |
| 44 | lr_random_16000_rows_draw44 | +0.5 | [-1.3, +2.3] | 47 | 42 | 0.672 |
| 44 | lr_all_25000_rows | -0.5 | [-2.3, +1.3] | 39 | 44 | 0.661 |

Rows: local copy; evaluation rows from the recorded predictions, fingerprint equal to the ledger's. The 16,000-row draws are random, not the rows the tuned runs trained on.

## Not run

- huffpost: no prepared HuffPost data folder given (--huffpost-data <workdir>/data)
