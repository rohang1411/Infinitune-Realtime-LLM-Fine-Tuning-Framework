# Promotion gate in the live stream: status and results

Last updated 2026-12-13. Plan: `docs/ImplementationPlan/WP-Gate-Streaming.md` (decisions D1 to D7, deviations in section 10). Pre-registration (static part): `docs/ImplementationPlan/PREREG-gate-stream.md`.
Status words: **MEASURED** = a real run whose raw files are in `reports/studies/`; **TESTED** = covered by tests, not run on the real model/data; **NOT RUN** = no data exists.

## What was built

The trainer (`trainer.py`) can run the two-set promotion gate at every K-th optimizer step on the live stream: a separate evaluation model scores the candidate adapter on a fresh window and on an anchor set, a one-sided paired-bootstrap non-inferiority test (Holm over the two sets) decides, and only an approved version is published over protocol v2 with the approval inside the signed manifest. The server can insist on that approval (`kafka.require_gate: true`) and names the serving version on every answer (`X-Adapter-Version`). Arms A (no gate), B (anchor only), C (two sets) and the labelled extra D (fresh only) are shadow policies over the same candidates, so they differ only in what they would serve.

Found on the way: `trainer.py` on `main` could not publish any protocol v2 adapter since 2026-10-15 (`import hashlib` had been deleted by commit `84dfee1`; `send_weights` raised `NameError`, and no test reached that line). Fixed, with round-trip tests. Consequence: no Kafka run made on `main` after that date can have pushed an adapter.

| Piece | Status |
|---|---|
| Gate in the trainer loop, replay source, resume, protocol v2 `gate` block, `require_gate` | TESTED (integration tests run the real trainer loop on a tiny model) |
| Data prep for HuffPost (pools by hash, near-duplicate removal, leak guard, injections), scorer, analysis, pre-registration freezing | TESTED on a synthetic file shaped like the release |
| Real broker + `producer.py` + `trainer.py` + `inference.py` + client, checks V0 to V7 | **MEASURED on a toy model and synthetic data** (cloud container, CPU): 10 of 10 checks, decisions and adapters identical to the in-process run. `reports/studies/gate-stream-huffpost-v1/kafka_smoke/` |
| Resume from a progress zip on a fresh folder | MEASURED (toy, CPU): identical decisions and digests to an uninterrupted run |
| Colab notebook campaigns, autosave and download, GPU-hours ceiling, preflight, speed probe, Kafka campaign | **MEASURED** (ran on a Colab L4 on 2026-12-12 and 2026-12-13) |
| Drift probe on HuffPost | **MEASURED** (Colab L4, 2026-12-13): 79.8% in 2012 to 46.5% in 2017 for a model that is never updated; 72.7% when trained on 2016 |
| Calibration, pre-registration, arms A/B/C/D on HuffPost with Qwen2.5-0.5B, 3 seeds (42, 43, 44), damage injections | **MEASURED** (in-process transport, not Kafka). Results below |
| Arm C through a real broker on HuffPost (seed 42, Colab L4, 2026-12-13) | **MEASURED**: all 10 delivery checks passed; every gate decision identical to the in-process run. Results below |
| Speed probe on the L4 | **MEASURED**: training 2.4 times faster per step with the same adapter. Below |
| Hypotheses H1, H2, H3 | **MEASURED: none of the three holds** (below) |

## Results of the main run (MEASURED, in-process transport)

Raw files: `reports/studies/gate-stream-huffpost-v1/main_run/` (`results/RESULTS.md` is the generated report, `results/results.json` the numbers, `results/served_accuracy.png` the figure). Pre-registration `3aecee1dfe44` was frozen before any main run (code `98a4f1a`). Qwen2.5-0.5B-Instruct + LoRA, a Colab L4 (corrected 2026-12-13: an earlier version said T4; `main_run/calibration/run_meta.json` records an NVIDIA L4), 16 records per step, a gate check every 100 steps (21 evaluation checks per seed), seeds 42, 43, 44. The data are the HuffPost headlines of 2012 to 2017; the damage is injected into the training stream in two kinds (`rotate60` and `single_shuffled`, defined in the pre-registration), and 17 of the 21 checks fall inside damaged spans. This run did **not** go through Kafka.

| arm | served accuracy %, seeds 42 / 43 / 44 | harmful candidates promoted | improving candidates refused | checks where the served version had trained on any damaged rows (harmful or not) | oldest version served (steps behind) |
|---|---|---|---|---|---|
| A no gate | 66.9 / 65.0 / 62.9 | 5 of 5, 5 of 5, 4 of 4 | 0 | 17 of 17 | 0 |
| B anchor only | 67.2 / 67.2 / 67.1 | 0 of 6, 0 of 7, 0 of 6 | 13 of 14 in every seed | 0 of 17 | 2000 |
| C two sets | 67.2 / 67.2 / 67.1 | 0 of 6, 0 of 7, 0 of 6 | 13 of 14 in every seed | 0 of 17 | 2000 |
| D fresh only (extra, not pre-registered) | 72.1 / 70.4 / 71.8 | 0 of 6 in every seed | 9 of 13, 11 of 14, 8 of 13 | 14 of 17 | 600 to 800 |

**Pre-registered hypotheses, as they came out: all three DO NOT HOLD.**

- **H1** (C beats A by at least 3 points while damaged data is in the stream, in every seed): gaps were +1.2, +3.3 and +6.0 points. Seed 42 is below 3, so it does not hold. Over all checks, C minus A was +0.3 points (interval -0.6 to +1.1) in seed 42, +2.2 (+1.3 to +3.0) in seed 43 and +4.2 (+3.3 to +5.1) in seed 44.
- **H2** (the fresh set makes C refuse fewer good updates than B and beat it by at least 1 point): C and B made the same decisions in every seed (13 of 14 good updates refused by both), and C minus B is exactly 0.00 points.
- **H3** (C promotes no more harmful updates than B and trails A by at most 1 point outside the damaged spans): the first part holds (0 and 0), the second does not. Outside the damaged spans C was 3.4, 2.5 and 3.2 points below A.

What the data say, without going beyond them:

1. **The gate did what it exists to do on damage.** No harmful candidate was promoted by B, C or D (0 of 6, 7, 6), while A promoted all of them (5 of 5, 5 of 5, 4 of 4).
2. **It also refused nearly every good update.** B and C promoted 1 of 23 candidates and served an adapter up to 2000 steps old, and refused 13 of 14 candidates that were better than the incumbent. Their anchor accuracy stayed at 84 to 85%, against 63 to 64% for A. The arm that serves every update (A) is about 20 points lower on the anchor set than the arms that held an early version, and the anchor test counts that as harm.
3. **The fresh set added nothing here.** C is B in all three seeds, because the anchor test had already refused what the fresh test could have changed. This run does not show an advantage of two sets over the anchor alone.
4. **Not pre-registered, so exploratory:** the fresh-only arm D served the best accuracy (70.4 to 72.1%) and let no harmful candidate through, which fits the injected damage being large (the calibration check measured drops of 22 to 26 points on a candidate), so the fresh set alone caught it. The anchor's extra protection is for damage that looks fine on fresh data and hurts old data, and this run did not contain that kind of damage.
5. Cause: **not tested.** The reading that fits is the one above (the anchor test conflicts with a strong drift: the label mix is at distance 0.54 from 2012 by 2017), but no run here isolates it. The margin 0.01 was set by the calibration rule on 2012 to 2013 data, before the drift began.
6. The gate took 26.6 to 28.2% of each run's time.

Limits: three seeds are shown one by one, never averaged into an interval; intervals above are test-sample noise only; the candidates are shared by all arms (one training run per seed), so B, C and D are what those policies would have served over the same candidates.

## Through a real Kafka broker, and the speed probe (MEASURED, 2026-12-13, Colab L4)

Raw files: `reports/studies/gate-stream-huffpost-v1/kafka_run/seed_42/` (`LIVE_REPORT.md`, `run_meta.json` with `transport: kafka`) and `.../speed_probe/`. Same pre-registration (`3aecee1dfe44`), seed 42.

- **Delivery: 10 of 10 checks passed.** The client got 2105 answers with 0 failed requests; it was served `v0_base`, then `step_800`, the only version the two-set gate approved (29 refused). Every answer's header and body named the same version, no refused version reached the topic or a client, the server's adapter digest equalled the registry's, no rebalance, all 46,890 training records reached the trainer.
- **Same decisions as the in-process run:** all 120 gate decisions identical and all 124 candidate adapters bit-identical, although this run used different speed settings (below). On a GPU that is stronger than expected; it is evidence that those settings do not change what is computed.
- **Quality of the published arm C in this run:** served accuracy 67.2%, one promotion, 22 refusals, 0 of 6 harmful promoted, 13 of 14 improving candidates refused, 0 damaged-exposure checks, oldest served version 2000 steps behind. The same as the in-process seed 42 (this is the same decision sequence). So the finding does not depend on the transport.
- **The looser-margin test did not help (exploratory, one seed, chosen after the main results):** two shadow arms with anchor margin 0.05 and 0.10 made exactly the same promotions as arm C (1 promotion, 22 refusals, 67.2%). So the "margin is too strict" explanation I offered earlier is **not supported** by a path-consistent run.
- **What the data show instead:** the candidates that were refused for being worse on the 2012 to 2013 anchor are often much better on the current data. In 11 checks the only refusal reason was `anchor_inferior`; in those the candidate was +5.1 to +13.8 points better than the incumbent on the monitor set and 8.1 to 18.5 points worse on the anchor. A margin of 0.10 cannot cover that. Reading: under strong drift a good new model must forget some of the old regime, so an anchor built from the old regime blocks it. This is an interpretation from one seed (all numbers from `kafka_run/seed_42/gate/gate_decisions.jsonl`); it is not yet tested by a run that changes the anchor.
- **Pair-level margin sweep** (`main_run/results/margin_sweep.md`, three seeds): at anchor margin 0.10 the two-set rule still promoted none of the 14, 16 and 13 harmful pairs and 10 of 32, 11 of 40 and 13 of 34 improving pairs. Pair level only, not a counterfactual path.

**Speed probe (L4, 36 steps per variant, same data and seed):**

| variant | seconds per step | adapter distance from the as-run adapter |
|---|---|---|
| as run in the pre-registered runs (cleanup and GPU-cache emptying every step, activations recomputed) | 1.085 | 0 |
| cleanup every 50 steps | 0.773 | 0.0000 |
| cleanup every 50 steps, no activation recomputation (adopted) | 0.452 | 0.0000 |
| one micro-batch of 16 instead of two of 8 (changes the maths; measured only, not adopted) | 0.244 | not compared |

Gate scoring at batch 32, 64, 128 took 2.1, 1.9 and 2.0 s for the probe rows with 100% identical predictions: no gain, so it stayed at 32. In the Kafka run the trainer logged about 0.46 s per step (against about 1.1 s) and the whole run took 45.5 minutes; the gate (1275 s, with two extra arms) is now the largest single cost.

## Confirmation run with a moving anchor (MEASURED for one seed; seeds 46 and 47 NOT RUN)

Written down before the run in `docs/ImplementationPlan/PREREG-gate-stream-v2.md`. One change from the first experiment: arm F is the two-set gate with the same margins as C (0.01 / 0.01), but its second set is a moving window of the
recent past (the 365 days before the fresh window) instead of the fixed 2012 to 2013 anchor. New seeds 45, 46, 47, same data, in-process (not Kafka). Arms A, C (reference), D (reference), F (under test) and G (fixed anchor, margin 0.20, exploratory).
Success needed H4, H5 and H6 all to hold. Raw files and analysis: `reports/studies/gate-stream-huffpost-v1/confirm_v2/` (L4, 2026-12-13).

**What ran.** Seed 45 finished (0.96 h: 24 min of training, 34 min of gate checks). The runner's budget rule then predicted 3.13 h for three seeds against the 3.0 h ceiling and stopped, as designed. Seeds 46 and 47 did not run.
The analysis of seed 45 was made afterwards in the cloud container; the injection windows were rebuilt from the prep manifest because the streams are not in the results zip (see that folder's README).

| arm (seed 45) | served accuracy % | promoted / refused | harmful promoted | improving refused | served version trained in a damage span (checks) |
|---|---|---|---|---|---|
| A no gate | 65.3 | 23 / 0 | 4 of 4 | 0 of 10 | 17 of 17 |
| C fixed anchor (first experiment's rule) | 64.9 | 1 / 22 | 0 of 6 | 14 of 15 | 0 of 17 |
| D fresh only (reference) | 72.6 | 5 / 18 | 0 of 6 | 6 of 11 | 17 of 17 |
| **F moving anchor (under test)** | **67.7** | 2 / 21 | 0 of 6 | **12 of 14** | 10 of 17 |
| G fixed anchor, margin 0.20 (exploratory) | 72.6 | 5 / 18 | 0 of 6 | 6 of 11 | 17 of 17 |

- **H4 (F still blocks damage): DOES NOT HOLD as written.** F promoted none of the 6 harmful candidates, but its served version counts as trained in a damage span in 10 checks (limit 2). That is the version from step 1900, produced within R = 6 checks after the first damage window; by the oracle it was a good update (+8 points on the monitor rows). The criterion is conservative by construction, and it is reported as written.
- **H5 (F no longer starves): DOES NOT HOLD.** F refused 12 of 14 improving candidates (86%; limit 50%), against 14 of 15 for C. Seeds 46 and 47 cannot repair an every-seed clause.
- **H6 (F serves better): DOES NOT HOLD.** F beat C by +2.8 points (95% interval +2.1 to +3.6, test-sample noise only), which meets the 2-point bar in this seed, but outside the damage spans F trailed A by 10.8 points (limit 2), and "2 of 3 seeds" cannot be met with one seed.
- **So the confirmation run did not succeed.** The moving anchor is a little better than the fixed one (67.7 against 64.9) and far short of the fresh-only gate (72.6).
- **Why F still refused (one seed, from the decision records; interpretation):** 8 of the 12 refused good candidates failed the moving-anchor check alone (4 failed both checks). Those candidates were about equal to the incumbent on the year-old window (differences of about -0.6 to +0.8 points), so they were not worse, but with about 800 rows the non-inferiority test at margin 0.01 cannot show it (for example +0.8 points, 95% interval -2.2 to +3.9, p = 0.12). A one-point margin needs a candidate that is clearly better on the old window to pass.
- **G reproduced D exactly** (same 5 promotions, 72.6%): with margin 0.20 the fixed-anchor check never binds, so the gate is the fresh check alone. G's margin was chosen after the first experiment, so this is not evidence that a wide margin is right.
- **Exploratory, post hoc, pair level (`exploratory_lagged_margin_sweep.md`, 68 candidate-incumbent pairs, not a counterfactual run):** with the moving set and a margin of 0.05 to 0.08, 25 to 32 of 41 improving pairs would be promoted and 0 of 18 harmful ones; with the fixed anchor the same margins promote 13 of 41. This is a lead for another pre-registered run, not a result.
- On this data the fresh-only gate again served best and let no harmful update through (0 of 6), because the injected damage is visible on current data. Neither second set added protection that the fresh check lacked; both cost accuracy.

## How to run the real experiment

Click-by-click steps are at the top of `notebooks/infinitune_bench_colab.ipynb` (section "Promotion gate in the live stream"). In short: T4 runtime, `CAMPAIGNS = ["gate-stream"]`, Run all, allow the browser's multiple-download prompt, keep the newest `progress_*.zip`, send back `gate_stream_results.zip`. Then `CAMPAIGNS = ["gate-stream-analyze", "gate-stream-kafka"]` (restart the session first) for the margin sweep and the broker run (1 to 1.5 hours). The run stops and says why in four cases: the drift probe says there is not enough drift (exit 3), the speed predicts more than 4 GPU-hours (6), the preflight on the real model fails (7), the Kafka verification fails (5).

### Speed settings, the Kafka run and the margin sweep (added after the main run; not yet run on a GPU)

- **Speed probe** (`GATE_STREAM_SPEED = "auto"`, stage `speed`, about 5 minutes): the real trainer is run for 36 steps per variant on the machine at hand. Variants that only change *how fast* the same computation runs are adopted if they are at least 5% faster, fit in memory (training peak plus the gate's peak at most 85% of the GPU) and train the same adapter (relative distance at most 0.05): `cleanup_every_steps` (the loop used to call `gc.collect()` and empty the GPU allocator cache after every optimizer step), `gradient_checkpointing` off, and a larger `gate_batch_size` (predictions must agree at least 99%). A variant that changes the maths (one micro-batch of 16 instead of two of 8) is measured and shown, never adopted. Output: `speed/speed_profile.json` and `speed/SPEED_REPORT.md`.
- **Guard**: a stage of a pre-registered run refuses to start if an experiment setting (model, precision, batch shape, learning rate, LoRA shape, gate sets and margins, ...) differs from the frozen one. Speed settings, hardware and budget may differ. Seeds must be registered ones.
- **Exploratory arms** (`GATE_STREAM_EXPLORATORY_ARMS`, Kafka run only): two extra shadow policies, the two-set gate with anchor margin 0.05 and 0.10, scored on the same candidates as the registered arms. They were chosen after the main results, never publish, and are labelled exploratory in `LIVE_REPORT.md`. They give a path-consistent look at looser margins for ONE seed. They do not change what the registered arms decide (tested decision by decision).
- **Margin sweep** (`gate-stream-analyze`, stage `analyze`): `results/margin_sweep.md` re-decides the pairs the arms actually met at several margins. Pair level only; it cannot say what a run with another margin would have served.

Same thing from a shell on a GPU machine: `python -m infinitune.streaming.experiment all --workdir W --raw <HuffPost json>` then `... kafka --workdir W --seed 42`.

## Things to know before quoting anything

- The HuffPost numbers are in the sections above and in `reports/studies/gate-stream-huffpost-v1/main_run/` (in-process, three seeds) and `kafka_run/` (through a broker, seed 42 only).
- Never pair a quality number with "via Kafka" unless the run's `run_meta.json` says `transport: kafka`. The report generator prints the transport beside every number.
- The licence sources for the dataset disagree (Wild-Time README: CC0; Hugging Face mirror: cc-by-4.0). Both are recorded. Check the Kaggle page before redistributing the data.
- Margins are chosen on a small calibration segment (2012 to 2013) by one rule for every arm; where the rule cannot be met, the shortfall is reported and not tuned away.
