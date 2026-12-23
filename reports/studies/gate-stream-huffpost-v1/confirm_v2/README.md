# Confirmation run with a moving anchor: seed 45 only (MEASURED, in-process, Colab L4, 2026-12-13)

Pre-registration: `docs/ImplementationPlan/PREREG-gate-stream-v2.md` (hash in `prereg.json`: `89395bc3262f...`, code commit `b86e04a`). One seed ran (45); the runner then stopped by its own budget
rule (`STOPPED_BUDGET.txt`): seed 45 took 0.96 h, so 0.25 h set-up + 3 x 0.96 h = 3.13 h was predicted against the 3.0 h ceiling. Seeds 46 and 47 were **not run**.

- `results/` is the analysis of the one finished seed (`RESULTS.md`, `summary_table.md`, `results.json`, plot). It was produced afterwards in the cloud container by
  `stage_analyze` (the Colab run stops before the analysis when the budget guard fires). The streams are not in the results zip, so
  `data/streams/main_seed45.injections.json` was **reconstructed** from the schedule in `data/prep_manifest.json` (the windows are fully determined by it: start step, 200 steps, 16 records per step).
- `exploratory_lagged_margin_sweep.md` is a free, post-hoc, pair-level look at the saved scores (`scripts/gate_stream_lagged_margin_sweep.py`); not a counterfactual run.
- `speed/` is the speed probe of this session (same result as before: 2.38x, adapter distance 0). The held-out sets are the same files as in `../main_run/data/eval_sets` (hash-checked at freeze time) and are not copied again.
- The hypotheses H4 to H6 are defined over three seeds. With one seed the "2 of 3" part of H6 cannot be met; H4 and H5 already fail on their every-seed clauses, so seeds 46 and 47 could not change the verdict.
