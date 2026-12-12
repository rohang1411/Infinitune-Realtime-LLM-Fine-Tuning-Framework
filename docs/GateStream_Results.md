# Promotion gate in the live stream: status and results

Last updated 2026-12-12. Plan: `docs/ImplementationPlan/WP-Gate-Streaming.md` (decisions D1 to D7, deviations in section 10). Pre-registration (static part): `docs/ImplementationPlan/PREREG-gate-stream.md`.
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
| Drift probe on HuffPost | **NOT RUN** (needs Colab) |
| Calibration, pre-registration, arms A/B/C/D on HuffPost with Qwen2.5-0.5B, 3 seeds, damage injections | **NOT RUN** |
| Arm C through a real broker on HuffPost | **NOT RUN** |
| Hypotheses H1, H2, H3 | **NOT RUN**. They are decided by `analysis.evaluate_hypotheses` from the run files and reported as they come out, including failures |

## How to run the real experiment

Click-by-click steps are at the top of `notebooks/infinitune_bench_colab.ipynb` (section "Promotion gate in the live stream"). In short: T4 runtime, `CAMPAIGNS = ["gate-stream"]`, Run all, allow the browser's multiple-download prompt, keep the newest `progress_*.zip`, send back `gate_stream_results.zip`. Then `CAMPAIGNS = ["gate-stream-kafka"]` for the 45-minute broker run. The run stops and says why in four cases: the drift probe says there is not enough drift (exit 3), the speed predicts more than 4 GPU-hours (6), the preflight on the real model fails (7), the Kafka verification fails (5).

Same thing from a shell on a GPU machine: `python -m infinitune.streaming.experiment all --workdir W --raw <HuffPost json>` then `... kafka --workdir W --seed 42`.

## Things to know before quoting anything

- The numbers for HuffPost do not exist yet. Until `RESULTS.md` from a Colab run is in `reports/studies/gate-stream-huffpost-v1/`, the only measured statements are about delivery (V0 to V7) on a toy model.
- Never pair a quality number with "via Kafka" unless the run's `run_meta.json` says `transport: kafka`. The report generator prints the transport beside every number.
- The licence sources for the dataset disagree (Wild-Time README: CC0; Hugging Face mirror: cc-by-4.0). Both are recorded. Check the Kaggle page before redistributing the data.
- Margins are chosen on a small calibration segment (2012 to 2013) by one rule for every arm; where the rule cannot be met, the shortfall is reported and not tuned away.
