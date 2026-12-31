# Pre-registration: overnight laptop tests, 2026-12-31

Written and committed **before** any number from these tests existed. The rules below are not changed after results are seen. A change, if one is unavoidable, is listed at the bottom with the reason and the time.

One thing was already known when this was written: the results of the 2026-12-24 Colab run (continual 75.4%, frozen 67.9% served accuracy, seeds 51 to 53). So every comparison against that recorded run is a re-analysis with rules fixed late, not a blind test.

Machine: Windows 11 laptop, Intel Core Ultra 5 125H, Intel Arc integrated GPU, 16 GB RAM.

## Shared definitions (tests A and B)

* **Data.** HuffPost News Category, rebuilt with the project's `prep` code. The training streams and test rows must have the same SHA-256 as the recorded run, otherwise the test does not start.
* **Test rows.** At each of the recorded evaluation checks (every 100 optimizer steps, 2014 to 2017, at least 100 test rows): the monitor rows dated within 183 days after the stream clock. Nothing trains on them.
* **Information rule.** At a check at step `t`, a method may use exactly the first `16 × t` records of that seed's stream, which is what the continual model had trained on. It may use nothing newer.
* **Plain accuracy.** Correct share per check, then the mean over checks (the recorded metric).
* **Equal-category accuracy.** Per check, the mean of the per-category recalls over the categories present in that check's rows; then the mean over checks. This is the **primary** metric, because a method can raise plain accuracy by predicting the biggest categories more often.
* **Old-news accuracy.** Plain accuracy on the fixed `anchor` rows, averaged over the same checks. Reported, no rule.

## Test A: does the continual LoRA beat cheap alternatives? (CPU)

Alternatives, all judged on the rows above:

| name | what it is |
|---|---|
| `recent_majority` | always the most frequent category of the last 5,000 records |
| `tfidf_frozen` | word 1-2 gram TF-IDF + logistic regression, trained once at the freeze check (step 800), never again |
| `tfidf_yearly` | the same, retrained from scratch at the first check of each calendar year on all records so far |
| `tfidf_full` | the same, retrained from scratch at every check on all records so far |
| `tfidf_window` | the same, retrained at every check on the last N records |
| `tfidf_decay` | the same, all records, older ones weighted down with half-life H records |
| `sgd_online` | hashing features + online logistic SGD, one pass in stream order |
| `embed_full` | frozen `all-MiniLM-L6-v2` sentence embeddings + logistic regression retrained at every check |
| `embed_knn` | nearest neighbours in the same embedding space over the last N records |

**Tuning.** Settings (regularisation, class weights, N, H, k) are chosen only on seed 51's records before the freeze check: train on the first 70% in time order, pick on the last 30%. Each method is tuned twice, once for each metric, and scored on a metric with the settings tuned for it. This favours the alternatives: the LoRA model was not tuned for equal-category accuracy at all.

**Rules.** "Best alternative" is the highest of all methods above **for that seed and that metric**, chosen after the fact, which again favours the alternatives.

* **A1 (primary).** The recorded continual LoRA (`A_no_gate`) beats the best alternative by at least **2.0 points of equal-category accuracy in every seed** (51, 52, 53).
* **A2 (secondary).** The same for plain accuracy.

## Test B: local model arms (only if the speed probe shows it fits)

Same model, data and training recipe as the recorded run (Qwen2.5-0.5B-Instruct, LoRA r16, 16 records per step, AdamW 2e-4, warmup 20, clip 1.0), on the laptop's own GPU or CPU. The device and number format differ from the recorded run, so local arms are compared with each other and with test A, not mixed with recorded numbers.

Arms, per seed in the order 51, 52, 53 (stop when time runs out and say how many seeds ran):

* `local_continual`: serve the newest adapter at every check.
* `local_frozen`: the adapter at step 800, held.
* `local_yearly`: the adapter at step 800 and every 500 steps after it (a scheduled push of the continual run, not a retrain).
* `local_frozen_prior`: `local_frozen` with a label-shift correction: add `log(recent prior) − log(training prior)` to the model's class log-probabilities. Recent prior = category shares of the last 5,000 records; training prior = category shares of the first 12,800 records; add-one smoothing; weight fixed at 1.
* `local_replay`: as `local_continual`, but every step also trains on 16 records drawn at random (seeded) from all earlier records. Same number of steps, twice the compute per step.

**Rules.**

* **B0 (the replication check).** `local_continual` is within 2.0 points of plain accuracy of the recorded continual run for the same seed.
* **B1.** `local_continual` beats `local_frozen_prior` by at least 2.0 points of equal-category accuracy in every seed run.
* **B2.** Replay counts as helping only if `local_replay − local_continual ≥ +1.0` point of equal-category accuracy in every seed run. Old-news accuracy is reported for both.
* **B3 (the overall claim).** `local_continual` beats the best of (every method of test A, `local_frozen`, `local_frozen_prior`, `local_yearly`) by at least 2.0 points of equal-category accuracy in every seed run.

`local_replay` is a variant of continual training, so it is not counted as an alternative in B3.

## Test C: the fit checker on Windows CPU

The rules are the ones already in [07_Credibility_Tests.md](07_Credibility_Tests.md), test 7 (F1 to F3). Unchanged.

## Changes after writing

* **2026-12-31, about 07:10 local, after test A and before any local model run.** Added one rule to test B. Test A showed the continual LoRA only 0.3 to 0.7 points ahead of `embed_knn` in equal-category accuracy, and the LoRA model was the only method with no setting aimed at that metric. So:
  * **`local_continual_balanced`** (new arm, scoring only): the same adapters as `local_continual`, with `log(recent prior)` subtracted from the class log-probabilities (recent prior as defined for `local_frozen_prior`, weight fixed at 1).
  * **B4.** `local_continual_balanced` beats `embed_knn` (equal-tuned, rerun on the same rows) by at least 2.0 points of equal-category accuracy in every seed run. B4 does not replace A1, which stays failed.

* **2026-12-31, about 14:04 local, after seed 51's replay run and before any replay run on seeds 52 or 53.** On seed 51, `local_replay` scored 72.5 equal-category (2.7 above `embed_knn`), 75.3 plain and 84.2 on old news. That comparison was not pre-registered, so it counts for nothing by itself. Rules for confirming it, judged on seeds 52 and 53 only, each needing to hold in both:
  * **D1.** `local_replay` beats every cheap method of test A by at least 2.0 points of equal-category accuracy.
  * **D2.** `local_replay` plain accuracy is no more than 1.0 point below the recorded continual run.
  * **D3.** `local_replay` old-news accuracy is at least 5.0 points above the recorded continual run.

  The comparison in D2 and D3 is with the recorded Colab run, which B0 found the laptop matched to 0.2 plain points on seed 51.
