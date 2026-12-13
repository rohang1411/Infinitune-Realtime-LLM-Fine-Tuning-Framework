# HuffPost arm C through a real Kafka broker (seed 42, Colab L4, 2026-12-13)

MEASURED. `seed_42/run_meta.json` says `transport: kafka`. Pre-registration `3aecee1dfe447550` (same as the in-process runs), code `9d28b53` (main after PR #19), Qwen2.5-0.5B-Instruct + LoRA, NVIDIA L4, peft 0.18.1, transformers 5.3.0.

- `seed_42/LIVE_REPORT.md`: the verdict and every number quoted in `docs/GateStream_Results.md`.
- `seed_42/live/`: every answer the client got (`client.jsonl`), every frame on the weights topic, the server, trainer and producer logs, the config.
- `seed_42/gate/`: this run's own gate decisions, registries and per-check scores for all six policies (A, B, C, D and the exploratory E1, E2).

The run used the speed settings the probe adopted on this machine (`gradient_checkpointing` off, `cleanup_every_steps` 50; see `../speed_probe/`), the in-process run it is compared with used checkpointing on and cleanup every step. Experiment settings are the registered ones (the settings guard checks this).
