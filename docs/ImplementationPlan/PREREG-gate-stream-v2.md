# Pre-registration 2: confirmation run with a moving anchor (HuffPost News Category)

Committed before the run. The experiment runner (`design: v2`) hashes this file into `prereg.json` when it freezes the run; every result file carries that hash, and the
analysis refuses runs made under a different one. Written 2026-12-13. It builds on the first pre-registration (`PREREG-gate-stream.md`, frozen hash
`3aecee1dfe447550...`), whose data, model, scorer, pools, damage windows, gate test, margins and R are **inherited unchanged** and not re-measured.

## Why this run exists

The first experiment (seeds 42, 43, 44; `reports/studies/gate-stream-huffpost-v1/`) found that the two-set gate (C) with a fixed 2012 to 2013 anchor blocked every harmful
candidate but also refused 13 of 14 good ones, so it served an early version for most of the stream (served accuracy 67% against 63 to 67% with no gate and 70 to 72% with a
fresh-only gate). In the Kafka run of seed 42 the refusals of good candidates came from the anchor check alone: those candidates were 5 to 14 points better on the next 183 days
and 8 to 19 points worse on the 2012 to 2013 anchor. Loosening the anchor margin to 0.05 or 0.10 changed no decision. Our reading (**an interpretation, tested only on one seed**):
under strong drift a fixed old anchor penalises adapting, so it works as a brake on exactly the updates that are wanted.

## What changes (one thing)

Arm **F** is arm C with a different anchor set. The fresh set and both margins (m_f = m_a = 0.01, the values calibrated for C) are the same. The anchor becomes a **moving
recent-past window**: held-out rows (the fresh pool, all years) dated in the 365 days that end where the fresh window begins, i.e. `(clock - fresh_window - 365 days, clock - fresh_window]`,
at most 800 rows (the newest ones), at least 500 rows or the candidate is refused (`anchor_not_ready`). It never overlaps the fresh window and never contains a row newer than the
stream clock. It is available from about January 2014, so the evaluation segment (from 2014-01-01) is covered.

Everything else is as in the first experiment. Training does not depend on the gate, so all arms are policies over the **same** candidates of one training run per seed.

## Arms

| arm | rule | role |
|---|---|---|
| A | publish every candidate | baseline |
| C | non-inferior on the fresh window (0.01) and on the fixed 2012-13 anchor (0.01), Holm | the first experiment's rule, for reference |
| D | non-inferior on the fresh window only (0.01) | reference (the best arm in the first experiment) |
| **F** | non-inferior on the fresh window (0.01) and on the moving recent-past window (0.01), Holm | **the arm under test** |
| G | like C but anchor margin 0.20 | exploratory: the margin was chosen after the first experiment; reported descriptively, no hypothesis |

Arm B (anchor-only) is dropped: it decided exactly like C at every check of the first experiment. Seeds are **new**: 45, 46, 47 (same dataset, same held-out sets, new training streams: new shuffles within each day and new random draws inside
the damage windows, which sit at the same fixed positions and are of the same three kinds). The design was made after seeing seeds 42 to 44; these seeds are what tests it.

## Primary endpoint and hypotheses

Primary: mean served accuracy over the evaluation segment (checks from 2014-01-01), paired by check, per seed; served accuracy = the arm's live version on the next 183 days of
held-out monitor rows (never read by a gate). Oracle harm labels as before: harmful = accuracy change on the monitor rows <= -3 points, improving >= +1 point. "Damage exposure"
= number of evaluation checks at which the served version was itself produced inside an injected-damage window or within R = 6 checks after it ended (the "tainted span").

- **H4 (F still blocks damage).** Holds only if F promotes at most 1 harmful candidate summed over the three seeds AND F's damage exposure is at most 2 checks in every seed AND
  A's damage exposure is above 0 in every seed (so the test could have failed).
- **H5 (F no longer starves).** Holds only if F refuses at most half of the improving candidates in every seed AND F's false refusals summed over seeds are fewer than C's.
- **H6 (F serves better).** Holds only if F's mean served accuracy exceeds C's by at least 2 points in at least 2 of the 3 seeds AND F trails A by no more than 2 points outside the
  damaged spans in every seed.

The confirmation run **succeeds** only if H4, H5 and H6 all hold. Any other outcome is reported with the same prominence: in particular a result where F adapts but lets damage
through (H4 fails), where F still refuses most good candidates (H5 fails), or where F is no better than C (H6 fails) means the moving anchor does not fix the problem. Intervals cover
test-sample noise only; training variance is shown by the three seeds individually, never averaged into an interval. No hypothesis is tested for G or D.

## Stop rules and failure criteria

- Preflight (labels, real trainer steps, scorer agreement) must pass or nothing runs. The drift probe, calibration and R are not re-run.
- Experiment settings (model, data, margins, window sizes, seeds) are frozen at the pre-registration; only speed settings, hardware and the budget may differ. The runner refuses a
  stage whose experiment settings differ from the frozen ones.
- GPU-hour ceiling: **3.0 hours** (the requester approved about 2). After the first seed the runner predicts the total (0.25 h set-up + 3 x the first seed's wall time); above 3.0 it
  stops (exit code 6) and nothing raises the ceiling except a new approval.
- A run with any gate error decision or with missing provenance produces no metric for that seed.

## What this experiment does not show

One dataset, one small model, injected damage of three kinds, three new seeds. It does not show that a moving anchor is right in general, and it cannot separate "the anchor was the
cause" from other differences between the seeds. The runs are in-process (`transport: in_process`): nothing here is described as going through Kafka, which is established
separately (seed 42, arm C, PR #20).
