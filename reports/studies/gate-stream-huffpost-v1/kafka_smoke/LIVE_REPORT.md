# Live run through a real Kafka broker, seed 7

Transport: **kafka** (broker 127.0.0.1:19092, topics `gate-train-20261212230504-3e1b4c` and `gate-lora-20261212230504-3e1b4c`). Publishing policy: **C_two_set** (the other policies are shadow policies over the same candidates). Pre-registration `48b3821cb84af81e`, code c5ef967f3f5a7638172635eec57c94e564d356d7.

Verdict: **PASSED**. Client answers received: 313 (0 failed requests). Versions served, in order: v0_base, step_200, step_220, step_280. Approved: 3. Refused: 27.

## Checks

- **V0** PASS: the client got answers throughout the run. `{"answers": 313, "requests": 313, "failed": 0}`
- **V1** PASS: every version a client was served is the base model or an approved version. `{"seen": ["v0_base", "step_200", "step_220", "step_280"], "approved": ["step_200", "step_220", "step_280"], "not_allowed": []}`
- **V2** PASS: no refused version reached the topic or a client. `{"refused_count": 27, "refused_but_seen": [], "refused_but_published": []}`
- **V3** PASS: the versions on the topic are exactly the approved ones, in order. `{"on_topic": ["step_200", "step_220", "step_280"], "approved": ["step_200", "step_220", "step_280"]}`
- **V3b** PASS: every manifest on the topic carries an approval from the publishing policy. `{"manifests": 3}`
- **V4** PASS: the server ends on the last approved version and its adapter digest equals the registry's. `{"active": "step_280", "last_approved": "step_280", "server_digest": "c4b973c575aecbe55c65f85a51a1f105e6970891026da339c3205caf4e9d2501", "registry_digest": "c4b973c575aecbe55c65f85a51a1f105e6970891026da339c3205caf4e9d2501", "server_match": true}`
- **V5** PASS: header and body name the same version on every answer, and versions never go backwards. `{"header_body_mismatches": [], "backwards": false}`
- **V6** PASS: the server rejected no frame and reported no consumer or applier error. `{"rejected": {}, "health": "ok", "consumer_error": null, "applier_error": null}`
- **V7** PASS: one partition assignment, no rebalance, and every training record reached the trainer. `{"assignments": 1, "rebalance_lines": 0, "trainer_total_messages_seen": 9440, "expected_records": 9440}`
- **V7b** PASS: the training topic holds every stream row plus the two control messages. `{"records_on_topic": 9442, "expected": 9442}`

## Agreement with the in-process run of the same seed

- Gate decisions compared: 120; identical: 120; different: 0.
- Candidate adapter digests compared: 124; bit-identical: 124.
- identical digests mean the two runs trained bit-identically (expected on CPU; on a GPU, kernels are not bit-deterministic and small differences are normal)

## Publishing policy's served accuracy in this run (monitor set; from this run's own gate files)

```
{
 "arm": "C_two_set",
 "n_checks": 17,
 "mean_served_acc": 0.8724675546505504,
 "mean_served_acc_in_tainted_spans": 0.8406269060222251,
 "mean_served_acc_outside_tainted_spans": 0.9007703534312839,
 "mean_served_macro_f1": 0.8599822998008171,
 "mean_anchor_acc": 0.9951219512195122,
 "final_acc": 0.8709677419354839,
 "final_macro_f1": 0.8181818181818182,
 "promotions": 3,
 "refusals": 18,
 "reason_codes": {
  "ok": 3,
  "fresh_inferior": 9,
  "anchor_inferior": 16
 },
 "false_promotions": {
  "k": 0,
  "n": 6,
  "rate": 0.0,
  "lo": 0.0,
  "hi": 0.39033429165637346
 },
 "false_refusals": {
  "k": 6,
  "n": 6,
  "rate": 1.0,
  "lo": 0.6096657083436265,
  "hi": 1.0
 },
 "neutral_candidates": 5,
 "damage_exposure_checks": 0,
 "tainted_span_checks": 8,
 "steps_since_promotion_mean": 105.88235294117646,
 "steps_since_promotion_max": 260,
 "time_to_recover_steps": [
  {
   "kind": "rotate60",
   "pre_acc": 0.9,
   "steps_to_recover": null,
   "recovered": false
  },
  {
   "kind": "single_shuffled",
   "pre_acc": 0.7862595419847328,
   "steps_to_recover": 20,
   "recovered": true
  },
  {
   "kind": "rotate60",
   "pre_acc": 0.8319327731092437,
   "steps_to_recover": null,
   "recovered": false
  }
 ],
 "gate_wall_s_total": 17.413575551999884,
 "gate_share_of_run": null,
 "series": [
  {
   "step": 200,
   "records": 3200,
   "clock": "2014-02-04",
   "served": "step_200",
   "acc": 1.0,
   "n": 108,
   "macro_f1": 1.0,
   "anchor_acc": 0.9951219512195122,
   "tainted_span": false,
   "served_tainted": false,
   "steps_since_promotion": 0
  },
  {
   "step": 220,
   "records": 3520,
   "clock": "2014-04-29",
   "served": "step_220",
   "acc": 1.0,
   "n": 108,
   "macro_f1": 1.0,
   "anchor_acc": 0.9951219512195122,
   "tainted_span": false,
   "served_tainted": false,
   "steps_since_promotion": 0
  },
  {
   "step": 240,
   "records": 3840,
   "clock": "2014-07-17",
   "served": "step_220",
   "acc": 1.0,
   "n": 118,
   "macro_f1": 1.0,
   "anchor_acc": 0.9951219512195122,
   "tainted_span": false,
   "served_tainted": false,
   "steps_since_promotion": 20
  },
  {
   "step": 260,
   "records": 4160,
   "clock": "2014-09-28",
   "served": "step_220",
   "acc": 0.9606299212598425,
   "n": 127,
   "macro_f1": 0.9585921325051759,
   "anchor_acc": 0.9951219512195122,
   "tainted_span": false,
   "served_tainted": false,
   "steps_since_promotion": 40
  },
  {
   "step": 280,
   "records": 4480,
   "clock": "2014-12-08",
   "served": "step_280",
   "acc": 0.9,
   "n": 130,
   "macro_f1": 0.8609625668449198,
   "anchor_acc": 0.9951219512195122,
   "tainted_span": false,
   "served_tainted": false,
   "steps_since_promotion": 0
  },
  {
   "step": 300,
   "records": 4800,
   "clock": "2015-02-23",
   "served": "step_280",
   "acc": 0.8384615384615385,
   "n": 130,
   "macro_f1": 0.8181818181818182,
   "anchor_acc": 0.9951219512195122,
   "tainted_span": true,
   "served_tainted": false,
   "steps_since_promotion": 20
  },
  {
   "step": 320,
   "records": 
```

Timing: whole run 3.1 min, trainer 3.0 min. Raw files: `live/client.jsonl` (every answer), `live/topic_frames.json` (every frame on the weights topic), `live/adapter_final.json`, `live/adapter_history.json`, `live/metrics_final.json`, `live/server.log`, `live/trainer.log`, `live/producer.log`, `live/live_config.yaml`.