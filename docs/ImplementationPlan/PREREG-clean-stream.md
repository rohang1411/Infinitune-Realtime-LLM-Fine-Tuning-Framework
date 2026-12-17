# Pre-registration 3: continual learning on a clean stream (HuffPost News Category)

Committed before the run. The experiment runner (`design: clean`) hashes this file into `prereg.json` when it freezes the run; every result file carries that hash, and the
analysis refuses runs made under a different one. Written 2026-12-15. It builds on the first pre-registration (`PREREG-gate-stream.md`): data, model, scorer, held-out sets and the
margins of the gated arms are **inherited unchanged**.

## Why this run exists

The first two experiments asked whether a gate can stop **injected damage** from reaching users. Neither asked the question a reviewer asks first: on an ordinary stream
with real drift and no damage at all, does updating continually beat a model that is frozen, or one that is updated on a schedule? The drift probe measured the drift
(79.8% accuracy on 2012 rows falling to 46.5% on 2017 rows for a model trained on 2012), but no run compared update policies against each other without injections.

## Design

- Data: the same HuffPost headlines (2012 to 2017, 11 categories), the same held-out fresh / anchor / monitor sets as the first experiment (checked by hash). Model Qwen2.5-0.5B, same
  LoRA and training settings. Streams: the clean training rows in date order, order inside a day shuffled by the seed. **No injected damage.**
- Seeds: **51, 52, 53** (never used before). One training run per seed; every arm is a policy over the same candidate adapters (a candidate every 100 steps).
- Served accuracy = the arm's live version on the next 183 days of held-out monitor rows (never read by a gate). Primary endpoint: its mean over the evaluation checks
  (2014-01-01 onward), paired by check, per seed.

## Arms

| arm | rule | role |
|---|---|---|
| A_no_gate | serve every new candidate | continual updating |
| S_frozen | one promotion at the first check on/after 2014-01-01, never again | a model trained on 2012 to 2013 and left alone |
| Y_yearly | one promotion at the first check on/after 2014-01-01, then one every (evaluation steps / 4) steps, about once a year | scheduled updates |
| D_fresh_only | non-inferior on the fresh window (margin 0.01, inherited) | gated, best arm of the first experiment |
| C_two_set | fresh and fixed-anchor, margins 0.01 / 0.01 (inherited) | gated, the first experiment's rule |

S and Y use no evidence at all. **Y is a shadow policy over the continually trained adapter, not a from-scratch yearly retrain**: a retrain from the base model each year would be
a different, more expensive baseline and is not part of this test. Say so wherever the result is quoted.

## Hypotheses (points of served accuracy, mean over the evaluation checks, per seed)

- **K1 (primary).** A beats S by at least 10 points in every seed, and the 95% interval (rows resampled within checks) of each seed's difference lies above 0.
- **K2 (secondary).** D is within 2 points of A in every seed (|D - A| <= 2).
- **K3 (secondary).** A beats Y by at least 2 points in at least 2 of the 3 seeds.

The test **succeeds** only if K1 holds. K2 and K3 are reported with the same prominence whether they hold or not; a K3 that fails means a yearly update is as good as streaming for this
dataset and model, and that is the honest result. C against A is reported without a hypothesis. Intervals cover test-sample noise only; training variance is the three seeds shown
individually. Three seeds is a small number and the report says so.

## Stop rules

- Preflight (labels, real trainer steps, scorer agreement) must pass or nothing runs.
- Experiment settings are frozen at the pre-registration; only speed settings, hardware and the budget may differ.
- GPU-hour ceiling: **3.5 hours**. After the first seed the runner predicts the total (0.25 h set-up + 3 x the first seed's wall time); above the ceiling it stops (exit code 6) and nothing
  raises the ceiling except a new approval from the requester.
- A run with any gate error decision or with missing provenance produces no metric for that seed.
- Optional second stage (`gate-stream-clean-kafka`): the same seed 51 through a real Kafka broker with A_no_gate publishing, used only for the propagation-latency test
  (`07_Credibility_Tests`, test 5); it adds no quality claim.
