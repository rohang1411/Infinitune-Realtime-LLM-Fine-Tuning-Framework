# Cheap alternatives against the continual LoRA (HuffPost 2014-2017, same test rows)

Seeds [51, 52, 53]. Rules fixed before any of these numbers existed: docs/ImplementationPlan/PREREG-laptop-overnight.md. The LoRA rows are re-read from the recorded run's saved predictions.

- **A1** DOES NOT HOLD: continual LoRA beats the best cheap alternative by >= 2 points of equal-category accuracy in every seed. Per seed: 51: +0.3 against embed_knn [-0.7, +1.5]; 52: +0.7 against embed_knn [-0.4, +1.9]; 53: +0.7 against embed_knn [-0.4, +1.9]
- **A2** HOLDS: continual LoRA beats the best cheap alternative by >= 2 points of plain accuracy in every seed. Per seed: 51: +7.1 against embed_knn [+6.3, +7.8]; 52: +7.5 against embed_knn [+6.6, +8.2]; 53: +7.4 against embed_knn [+6.6, +8.2]

## Accuracy, mean over the checks (%)

| method | equal-category per seed | mean | plain per seed | mean | old news |
|---|---|---|---|---|---|
| LoRA, continual (recorded run) | 70.2 / 70.5 / 70.6 | 70.4 | 75.1 / 75.6 / 75.5 | 75.4 | 75.4 |
| embed_knn | 69.8 / 69.8 / 69.9 | 69.8 | 68.1 / 68.1 / 68.1 | 68.1 | 80.3 |
| embed_full | 68.0 / 68.0 / 68.0 | 68.0 | 67.7 / 67.7 / 67.7 | 67.7 | 77.9 |
| LoRA, pushed yearly (recorded run) | 68.0 / 67.5 / 67.1 | 67.5 | 72.9 / 73.5 / 72.9 | 73.1 | 75.6 |
| LoRA, frozen (recorded run) | 67.5 / 67.5 / 66.8 | 67.3 | 69.1 / 67.6 / 66.9 | 67.9 | 85.1 |
| tfidf_full | 61.7 / 61.8 / 61.7 | 61.7 | 64.5 / 64.4 / 64.4 | 64.4 | 76.6 |
| tfidf_decay | 60.4 / 60.4 / 60.6 | 60.4 | 63.1 / 63.1 / 63.2 | 63.1 | 72.2 |
| tfidf_yearly | 58.7 / 58.9 / 58.7 | 58.8 | 61.3 / 61.5 / 61.3 | 61.3 | 76.2 |
| tfidf_window | 55.2 / 55.4 / 55.3 | 55.3 | 60.0 / 59.9 / 59.8 | 59.9 | 58.0 |
| sgd_online | 54.9 / 54.7 / 54.7 | 54.8 | 62.5 / 62.6 / 62.6 | 62.6 | 50.1 |
| tfidf_frozen | 52.0 / 51.9 / 52.2 | 52.0 | 49.3 / 49.3 / 49.4 | 49.3 | 73.8 |
| recent_majority | 9.3 / 9.3 / 9.3 | 9.3 | 28.9 / 28.9 / 28.9 | 28.9 | 14.4 |

Equal-category accuracy is the mean of the per-category recalls, check by check. Old news is accuracy on the fixed early rows (higher means less forgotten). Each alternative is scored on a metric with the settings tuned for that metric (on 2012-2013 records of one seed). The intervals cover test-sample noise only.