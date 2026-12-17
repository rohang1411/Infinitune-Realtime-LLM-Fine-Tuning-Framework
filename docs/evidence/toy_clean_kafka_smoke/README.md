# TOY run: the clean-stream design and the propagation analysis through a real Kafka broker

`python scripts/gate_stream_kafka_smoke.py --workdir <dir> --design clean`, run 2026-12-15 in a cloud container on CPU, uncommitted code on top of `b0d285b` (this folder lives under docs/, not reports/, so the results dashboard does not show toy numbers).
A 2-layer GPT-2 pre-trained for a few seconds on a made-up keyword task, synthetic data, a real single-node KRaft broker (Kafka 3.9.0), the repository's `producer.py`, `trainer.py` and
`inference.py` as separate processes, the continual arm (A_no_gate) publishing.

What it shows (MEASURED, toy): the delivery checks V0 to V7b all pass (10 of 10); the Kafka run's 150 gate decisions and 155 candidate adapter digests are identical to the in-process run of the same
seed; the schedule arms (frozen, yearly) promote when they should (1 and 4 promotions); the propagation analysis counted 30 promotions and timed each one.
What it does NOT show: anything about HuffPost, Qwen, real adapter sizes (8 KB here against about 300 KB on the real model) or real latency. The 0.08 s p95 here is a toy number. The toy
"K1/K2/K3 hold" lines in `clean_stream_report.md` are toy numbers on a made-up task and are not findings. The "first experiment" pre-registration the clean run inherited from is a toy stand-in.
