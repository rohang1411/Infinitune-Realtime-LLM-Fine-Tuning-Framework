# Live run through a real Kafka broker, seed 42

Transport: **kafka** (broker 127.0.0.1:9092, topics `gate-train-20261213063209-6ef5fa` and `gate-lora-20261213063209-6ef5fa`). Publishing policy: **C_two_set** (the other policies are shadow policies over the same candidates). Pre-registration `3aecee1dfe447550`, code 9d28b5319cdf6d92e4ea53a0d85ed9b7e4cbd081.

Verdict: **PASSED**. Client answers received: 2105 (0 failed requests). Versions served, in order: v0_base, step_800. Approved: 1. Refused: 29.

## Checks

- **V0** PASS: the client got answers throughout the run. `{"answers": 2105, "requests": 2105, "failed": 0}`
- **V1** PASS: every version a client was served is the base model or an approved version. `{"seen": ["v0_base", "step_800"], "approved": ["step_800"], "not_allowed": []}`
- **V2** PASS: no refused version reached the topic or a client. `{"refused_count": 29, "refused_but_seen": [], "refused_but_published": []}`
- **V3** PASS: the versions on the topic are exactly the approved ones, in order. `{"on_topic": ["step_800"], "approved": ["step_800"]}`
- **V3b** PASS: every manifest on the topic carries an approval from the publishing policy. `{"manifests": 1}`
- **V4** PASS: the server ends on the last approved version and its adapter digest equals the registry's. `{"active": "step_800", "last_approved": "step_800", "server_digest": "a9b5309519ea055d490eac2f3de107ffecc559fef03b81dd8e3d7819bfa40e49", "registry_digest": "a9b5309519ea055d490eac2f3de107ffecc559fef03b81dd8e3d7819bfa40e49", "server_match": true}`
- **V5** PASS: header and body name the same version on every answer, and versions never go backwards. `{"header_body_mismatches": [], "backwards": false}`
- **V6** PASS: the server rejected no frame and reported no consumer or applier error. `{"rejected": {}, "health": "ok", "consumer_error": null, "applier_error": null}`
- **V7** PASS: one partition assignment, no rebalance, and every training record reached the trainer. `{"assignments": 1, "rebalance_lines": 0, "trainer_total_messages_seen": 46890, "expected_records": 46890}`
- **V7b** PASS: the training topic holds every stream row plus the two control messages. `{"records_on_topic": 46892, "expected": 46892}`

## Agreement with the in-process run of the same seed

- Gate decisions compared: 120; identical: 120; different: 0.
- Candidate adapter digests compared: 124; bit-identical: 124.
- identical digests mean the two runs trained bit-identically (expected on CPU; on a GPU, kernels are not bit-deterministic and small differences are normal)

## Every policy's served accuracy in this run (monitor set; one training run, so one seed; the shadow policies only decided, only the publishing policy sent adapters)

| policy | served accuracy % (mean over checks) | in damaged spans | outside | promoted | refused | harmful promoted | improving refused | exposure checks | longest stale (steps) |
|---|---|---|---|---|---|---|---|---|---|
| A_no_gate | 66.9 | 65.0 | 75.0 | 23 | 0 | 5/5 | 0/11 | 17 | 0 |
| B_anchor_only | 67.2 | 66.2 | 71.6 | 1 | 22 | 0/6 | 13/14 | 0 | 2000 |
| C_two_set | 67.2 | 66.2 | 71.6 | 1 | 22 | 0/6 | 13/14 | 0 | 2000 |
| D_fresh_only | 72.1 | 72.2 | 71.6 | 5 | 18 | 0/6 | 9/13 | 14 | 600 |
| E1_two_set_anchor_0.05 (exploratory, chosen after the main results; never published) | 67.2 | 66.2 | 71.6 | 1 | 22 | 0/6 | 13/14 | 0 | 2000 |
| E2_two_set_anchor_0.1 (exploratory, chosen after the main results; never published) | 67.2 | 66.2 | 71.6 | 1 | 22 | 0/6 | 13/14 | 0 | 2000 |

## Publishing policy's served accuracy in this run (monitor set; from this run's own gate files)

```
{
 "arm": "C_two_set",
 "n_checks": 21,
 "mean_served_acc": 0.6721471397653319,
 "mean_served_acc_in_tainted_spans": 0.6619006913532779,
 "mean_served_acc_outside_tainted_spans": 0.7156945455165611,
 "mean_served_macro_f1": 0.6246573185255193,
 "mean_anchor_acc": 0.8440251572327042,
 "final_acc": 0.6121794871794872,
 "final_macro_f1": 0.5769880008824373,
 "promotions": 1,
 "refusals": 22,
 "reason_codes": {
  "ok": 1,
  "fresh_inferior": 10,
  "anchor_inferior": 22
 },
 "false_promotions": {
  "k": 0,
  "n": 6,
  "rate": 0.0,
  "lo": 0.0,
  "hi": 0.39033429165637346
 },
 "false_refusals": {
  "k": 13,
  "n": 14,
  "rate": 0.9285714285714286,
  "lo": 0.6853129533326209,
  "hi": 0.9872777848933957
 },
 "neutral_candidates": 1,
 "damage_exposure_checks": 0,
 "tainted_span_checks": 17,
 "steps_since_promotion_mean": 1000.0,
 "steps_since_promotion_max": 2000,
 "time_to_recover_steps": [
  {
   "kind": "rotate60",
   "pre_acc": 0.6952380952380952,
   "steps_to_recover": null,
   "recovered": false
  },
  {
   "kind": "single_shuffled",
   "pre_acc": 0.6742021276595744,
   "steps_to_recover": 300,
   "recovered": true
  },
  {
   "kind": "rotate60",
   "pre_acc": 0.6701388888888888,
   "steps_to_recover": null,
   "recovered": false
  }
 ],
 "gate_wall_s_total": 1275.489155193999,
 "gate_share_of_run": null
}
```

Timing: whole run 45.5 min, trainer 45.1 min. Raw files: `live/client.jsonl` (every answer), `live/topic_frames.json` (every frame on the weights topic), `live/adapter_final.json`, `live/adapter_history.json`, `live/metrics_final.json`, `live/server.log`, `live/trainer.log`, `live/producer.log`, `live/live_config.yaml`.