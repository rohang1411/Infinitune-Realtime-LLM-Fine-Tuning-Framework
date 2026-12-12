# Phase 3 smoke: the gated live loop through a real Kafka broker (TOY model, SYNTHETIC data)

What this is: `python scripts/gate_stream_kafka_smoke.py --workdir <dir>`, run in a cloud container on CPU with code commit `c5ef967` (clean tree, see `run_meta.json`).
A 2-layer GPT-2 that was pre-trained for a few seconds on a made-up keyword to category task (11 categories, two of them swap keywords from 2015: the drift). A real single-node KRaft broker
(Kafka 3.9.0, SHA-512 verified download), and the repository's own `producer.py`, `trainer.py` (gate inside) and `inference.py` as separate processes, with a client asking the server for an answer every 0.5 s.

What it shows (MEASURED, toy): the plumbing and the gate's delivery guarantees, listed as V0 to V7 in `LIVE_REPORT.md`; and that the Kafka run agrees with the in-process run of the same seed on every gate decision (120 of 120) and every candidate adapter (124 of 124 digests bit-identical, CPU).
What it does NOT show: anything about HuffPost, Qwen, or how well the gate protects accuracy on real data. The refusal rate here (27 of 30 candidates) reflects a 40-row toy anchor and says nothing about the real experiment.

Files: `LIVE_REPORT.md` (verdict and checks), `live/` (every answer the client got, every frame on the weights topic, server/trainer/producer logs, final adapter digest, server metrics, the config the three scripts shared),
`gate/` (this run's gate decisions, checks, registries), `in_process_reference/` (the same seed run in-process, for the comparison), `prereg.json`, `preflight.json`, `budget_estimate.json`, `broker.log`.
