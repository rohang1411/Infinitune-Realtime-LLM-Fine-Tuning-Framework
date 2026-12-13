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
| Colab notebook campaigns, autosave and download, GPU-hours ceiling, preflight | TESTED with stand-ins; **never run on Colab** |
| Drift probe on HuffPost | **MEASURED** (Colab T4, 2026-12-13): 79.8% in 2012 to 46.5% in 2017 for a model that is never updated; 72.7% when trained on 2016 |
| Calibration, pre-registration, arms A/B/C/D on HuffPost with Qwen2.5-0.5B, 3 seeds (42, 43, 44), damage injections | **MEASURED** (in-process transport, not Kafka). Results below |
| Arm C through a real broker on HuffPost | **NOT RUN** |
| Hypotheses H1, H2, H3 | **MEASURED: none of the three holds** (below) |

## Results of the main run (MEASURED, in-process transport)

Raw files: `reports/studies/gate-stream-huffpost-v1/main_run/` (`results/RESULTS.md` is the generated report, `results/results.json` the numbers, `results/served_accuracy.png` the figure). Pre-registration `3aecee1dfe44` was frozen before any main run (code `98a4f1a`). Qwen2.5-0.5B-Instruct + LoRA, a Colab T4, 16 records per step, a gate check every 100 steps (21 evaluation checks per seed), seeds 42, 43, 44. The data are the HuffPost headlines of 2012 to 2017; the damage is injected into the training stream in two kinds (`rotate60` and `single_shuffled`, defined in the pre-registration), and 17 of the 21 checks fall inside damaged spans. This run did **not** go through Kafka.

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

## How to run the real experiment

Click-by-click steps are at the top of `notebooks/infinitune_bench_colab.ipynb` (section "Promotion gate in the live stream"). In short: T4 runtime, `CAMPAIGNS = ["gate-stream"]`, Run all, allow the browser's multiple-download prompt, keep the newest `progress_*.zip`, send back `gate_stream_results.zip`. Then `CAMPAIGNS = ["gate-stream-analyze", "gate-stream-kafka"]` (restart the session first) for the margin sweep and the broker run (1 to 1.5 hours). The run stops and says why in four cases: the drift probe says there is not enough drift (exit 3), the speed predicts more than 4 GPU-hours (6), the preflight on the real model fails (7), the Kafka verification fails (5).

### Speed settings, the Kafka run and the margin sweep (added after the main run; not yet run on a GPU)

- **Speed probe** (`GATE_STREAM_SPEED = "auto"`, stage `speed`, about 5 minutes): the real trainer is run for 36 steps per variant on the machine at hand. Variants that only change *how fast* the same computation runs are adopted if they are at least 5% faster, fit in memory (training peak plus the gate's peak at most 85% of the GPU) and train the same adapter (relative distance at most 0.05): `cleanup_every_steps` (the loop used to call `gc.collect()` and empty the GPU allocator cache after every optimizer step), `gradient_checkpointing` off, and a larger `gate_batch_size` (predictions must agree at least 99%). A variant that changes the maths (one micro-batch of 16 instead of two of 8) is measured and shown, never adopted. Output: `speed/speed_profile.json` and `speed/SPEED_REPORT.md`.
- **Guard**: a stage of a pre-registered run refuses to start if an experiment setting (model, precision, batch shape, learning rate, LoRA shape, gate sets and margins, ...) differs from the frozen one. Speed settings, hardware and budget may differ. Seeds must be registered ones.
- **Exploratory arms** (`GATE_STREAM_EXPLORATORY_ARMS`, Kafka run only): two extra shadow policies, the two-set gate with anchor margin 0.05 and 0.10, scored on the same candidates as the registered arms. They were chosen after the main results, never publish, and are labelled exploratory in `LIVE_REPORT.md`. They give a path-consistent look at looser margins for ONE seed. They do not change what the registered arms decide (tested decision by decision).
- **Margin sweep** (`gate-stream-analyze`, stage `analyze`): `results/margin_sweep.md` re-decides the pairs the arms actually met at several margins. Pair level only; it cannot say what a run with another margin would have served.

Same thing from a shell on a GPU machine: `python -m infinitune.streaming.experiment all --workdir W --raw <HuffPost json>` then `... kafka --workdir W --seed 42`.

## Things to know before quoting anything

- The HuffPost numbers are in the section above and in `reports/studies/gate-stream-huffpost-v1/main_run/`. The only measured statements about the Kafka path are the delivery checks (V0 to V7) on a toy model; no HuffPost run has gone through a broker yet.
- Never pair a quality number with "via Kafka" unless the run's `run_meta.json` says `transport: kafka`. The report generator prints the transport beside every number.
- The licence sources for the dataset disagree (Wild-Time README: CC0; Hugging Face mirror: cc-by-4.0). Both are recorded. Check the Kaggle page before redistributing the data.
- Margins are chosen on a small calibration segment (2012 to 2013) by one rule for every arm; where the rule cannot be met, the shortfall is reported and not tuned away.
