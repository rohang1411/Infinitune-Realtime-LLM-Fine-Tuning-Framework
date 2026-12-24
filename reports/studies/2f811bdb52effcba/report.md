# Adapter propagation over 30 promotions (seed 51, publisher A_no_gate)

Verdict against the rules declared in advance: **PASS**. enough_promotions: ok; p95_end_to_end: ok; no_failed_requests: ok; delivery_checks: ok.

| phase (seconds) | n | p50 | p95 | max |
|---|---|---|---|---|
| publish start -> assembled (transport) | 30 | 8.74 | 8.87 | 8.92 |
| assembled -> applied (load) | 30 | 1.39 | 1.68 | 1.89 |
| publish start -> applied (end to end) | 30 | 10.15 | 10.44 | 10.64 |
| publish start -> first answer with the new version | 30 | 9.94 | 10.54 | 10.91 |

Client answers: 2390 requests, 0 failed. Answer latency (ms), requests overlapping a swap vs steady: p50 203.80 vs 207.75, p95 429.29 vs 359.06 (n = 82 vs 2308).

Largest record on the weights topic: 311376 bytes.

Scope: one model size, one GPU, a broker on the same machine. This measures the pipeline's own time (assemble, verify, load), not a wide-area network.