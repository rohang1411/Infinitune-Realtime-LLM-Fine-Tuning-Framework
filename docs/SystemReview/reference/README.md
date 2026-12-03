# Reference data for the InfiniTune plan (v4)

Collected 2026-12-03 so later threads and agents do not redo this research. Each file says its sources and refresh rule. When implementation starts, the YAML files move into the repo under `infinitune/catalog/`, `infinitune/evals/registry.yaml` and `infinitune/advisor/rules.yaml`, with tests that validate them.

| File | Used by | What it holds |
|---|---|---|
| `hardware_catalog.yaml` | fit checker "what if" planning, UI hardware picker | GPU/Apple/CPU memory, bandwidth, bf16 support, Colab tiers. Doctor's measured values always win. |
| `model_catalog.yaml` | presets, offline planning | Architecture numbers for preset models. Runtime reads config.json instead. **Not re-verified today** (Hub blocked here); CI test planned. |
| `memory_model.md` + `fit_estimator_prototype.py` | WP-3.2 static estimator | Formulas, sources, worked numbers, two optimizations it surfaced. |
| `dataset_formats.yaml` | WP-D data layer | Format detectors, canonical types, profiling checks, split rules. |
| `eval_registry.yaml` | WP-2.0 EvalPlanner | Every metric, when it applies, requirements, not-applicable reasons, sizing. |
| `advisor_rules.yaml` | WP-3.4 advisor | System vs config bottlenecks, ranked fixes, verdict levels. |
| `landscape_ui_suites.md` | product positioning | Unsloth Studio, LLaMA-Factory, Transformer Lab feature comparison. |

Honesty rules for these files: `null` means not verified; never fill a gap with a guess. Estimates are labeled as estimates and are replaced by measurements on first run.
