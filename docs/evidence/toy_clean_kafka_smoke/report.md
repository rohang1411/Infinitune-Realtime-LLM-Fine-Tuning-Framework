# Adapter propagation over 30 promotions (seed 51, publisher A_no_gate)

Verdict against the rules declared in advance: **PASS**. enough_promotions: ok; p95_end_to_end: ok; no_failed_requests: ok; delivery_checks: ok.

| phase (seconds) | n | p50 | p95 | max |
|---|---|---|---|---|
| publish start -> assembled (transport) | 30 | 0.03 | 0.07 | 0.10 |
| assembled -> applied (load) | 30 | 0.01 | 0.01 | 0.01 |
| publish start -> applied (end to end) | 30 | 0.04 | 0.08 | 0.12 |
| publish start -> first answer with the new version | 30 | 0.26 | 0.44 | 0.49 |

Client answers: 391 requests, 0 failed. Answer latency (ms), requests overlapping a swap vs steady: p50 93.40 vs 94.35, p95 133.54 vs 132.43 (n = 207 vs 184).

Largest record on the weights topic: 8272 bytes.

Scope: one model size, one GPU, a broker on the same machine. This measures the pipeline's own time (assemble, verify, load), not a wide-area network.