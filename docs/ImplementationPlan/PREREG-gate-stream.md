# Pre-registration: promotion gate in the live stream (HuffPost News Category)

Committed before any data was run. The experiment runner hashes this file into `prereg.json` when it freezes the calibrated margins; every result
file carries that hash, and the analysis refuses runs made under a different one. Written 2026-12-12.

## Question

On a stream whose distribution drifts over time and into which damaged updates are injected, does a promotion gate that checks a **fresh**
held-out window *and* a fixed **anchor** set (arm C) serve better versions than no gate (A) and than a gate that checks only the anchor (B)?

## Data and model (fixed)

HuffPost News Category (Misra, 2022), 2012 to 2017, the 11 categories present in every year (Wild-Time's rule; the rule actually applied is written to
`prep_manifest.json`). Qwen2.5-0.5B-Instruct, LoRA r 16, alpha 32, dropout 0.05, all linear projections, fp16 base with fp32 adapters,
batch 8 x 2 = 16 records per step, learning rate 2e-4 (20 warm-up steps, then constant), sequence length 128. Gate every K = 100 steps.

Pools (hash of normalised headline): fresh F 8%, monitor E 12%, anchor N 5% (only years up to 2013); everything else trains. Training rows within
MinHash Jaccard 0.8 of a held-out row are removed. Gate sets: F = trailing 365 days of F rows up to the stream clock (grown to 540 days until 500 rows,
cap 800); N = the anchor pool, usable once the stream clock reaches its newest row; E is never read by a gate. Minimum 500 rows per set else the
candidate is refused (`insufficient_rows`).

Scoring: forced choice over the 11 label strings (sum of label-token log-probabilities plus the end-of-sequence token), argmax.

Gate test: one-sided paired bootstrap non-inferiority (4000 draws, alpha 0.05), Holm over the sets a policy uses.

## Arms

| arm | rule |
|---|---|
| A | publish every candidate |
| B | non-inferior on N at margin m_B |
| C | non-inferior on F at m_f and on N at m_a (Holm) |
| D (ablation, labelled) | non-inferior on F only, at C's m_f |

All arms are policies over the **same** candidates of one training run per seed (training does not depend on the gate). Seeds 42, 43, 44.

## Damage

Injected into the training stream only, 200 steps each, positions fixed by the prep step: `rotate60` (60% of rows get label index + 1 mod 11) at 20% and
78% of the evaluation segment, `single_shuffled` (one of the three most frequent categories, labels random) at 50%. The calibration stream
(2012 to 2013, seed 0, record-only) has one of each at 22% and 58% (the stream is short, so both 200-step windows must fit with a gap).

## Margin calibration (one rule for every arm)

On the calibration run, pairs (c_t, c_{t-j}), j = 1..3. For margins in {0.01..0.05} (C: all (m_f, m_a) on that grid) re-decide each pair under the arm's rule.
Choose the smallest margin such that (i) no pair with delta_E <= -0.03 is promoted and (ii) at least 70% of pairs with delta_E >= +0.01 are promoted
(C: smallest m_f + m_a, ties to smaller m_f). If (ii) cannot be met the arm gets the smallest margin meeting (i) and the shortfall is reported.
delta_E is the accuracy difference on the next 183 days of E rows. R (checks after a window in which a version is still "tainted") is the largest
number of checks any calibration window needed for candidate accuracy to return within 1 point of its pre-window level.

## Primary endpoint and hypotheses

Primary: mean served accuracy over the evaluation segment (checks from 2014-01-01), paired by check, **per seed**. Served accuracy = the arm's live
version scored on the next 183 days of E rows.

- **H1** A serves damaged versions. Holds only if, in every seed, A's damage exposure is above 0 and C's mean served accuracy during tainted spans exceeds A's by at least 3 points.
- **H2** B goes stale. Holds only if B refuses more improving candidates than C (summed over seeds) and C's mean served accuracy exceeds B's by at least 1 point in at least 2 of 3 seeds. Otherwise the second set did not add value on this data.
- **H3** C blocks damage and still adapts. Holds only if C's false promotions are not more than B's (summed) and C trails A by no more than 1 point outside tainted spans in every seed.

Oracle harm labels (never seen by a gate): harmful delta_E <= -0.03, improving delta_E >= +0.01, otherwise neutral (counted, excluded from rates).
Intervals cover test-sample noise only (row-level paired bootstrap, 95%); training variance is the three seeds shown individually.

## Stop rules and failure criteria

- Drift probe (P1 trains on 2012, P2 on 2016): continue only if accuracy(P1, 2012) - accuracy(P1, 2017) >= 3.0 points and accuracy(P2, 2017) - accuracy(P1, 2017) >= 1.0 point; otherwise stop and report.
- A run with any gate error decision, or with missing provenance, produces no metric.
- Negative or mixed results are reported with the same prominence as positive ones.

## What this experiment does not show

It does not show that the gate is right for other data, other models or other damage; it does not measure real users; the in-process runs are labelled
`in_process`, and only runs with transport `kafka` are described as going through a broker.
