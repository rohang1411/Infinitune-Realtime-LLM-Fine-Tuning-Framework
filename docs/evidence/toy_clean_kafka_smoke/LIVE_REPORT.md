# Live run through a real Kafka broker, seed 51

Transport: **kafka** (broker 127.0.0.1:19092, topics `gate-train-20261215060711-0f3285` and `gate-lora-20261215060711-0f3285`). Publishing policy: **A_no_gate** (the other policies are shadow policies over the same candidates). Pre-registration `a8a8ebfc073a979e`, code b0d285ba81a7c6c83ed169c377ad1644264baca8+dirty.

Verdict: **PASSED**. Client answers received: 391 (0 failed requests). Versions served, in order: v0_base, step_20, step_40, step_60, step_80, step_100, step_120, step_140, step_160, step_180, step_200, step_220, step_240, step_260, step_280, step_300, step_320, step_340, step_360, step_380, step_400, step_420, step_440, step_460, step_480, step_500, step_520, step_540, step_560, step_580, step_590. Approved: 30. Refused: 0.

## Checks

- **V0** PASS: the client got answers throughout the run. `{"answers": 391, "requests": 391, "failed": 0}`
- **V1** PASS: every version a client was served is the base model or an approved version. `{"seen": ["v0_base", "step_20", "step_40", "step_60", "step_80", "step_100", "step_120", "step_140", "step_160", "step_180", "step_200", "step_220", "step_240", "step_260", "step_280", "step_300", "step_320", "step_340", "step_360", "step_380", "step_400", "step_420", "step_440", "step_460", "step_480", "step_500", "step_520", "step_540", "step_560", "step_580", "step_590"], "approved": ["step_20", "step_40", "step_60", "step_80", "step_100", "step_120", "step_140", "step_160", "step_180", "step_200", "step_220", "step_240", "step_260", "step_280", "step_300", "step_320", "step_340", "step_360`
- **V2** PASS: no refused version reached the topic or a client. `{"refused_count": 0, "refused_but_seen": [], "refused_but_published": []}`
- **V3** PASS: the versions on the topic are exactly the approved ones, in order. `{"on_topic": ["step_20", "step_40", "step_60", "step_80", "step_100", "step_120", "step_140", "step_160", "step_180", "step_200", "step_220", "step_240", "step_260", "step_280", "step_300", "step_320", "step_340", "step_360", "step_380", "step_400", "step_420", "step_440", "step_460", "step_480", "step_500", "step_520", "step_540", "step_560", "step_580", "step_590"], "approved": ["step_20", "step_40", "step_60", "step_80", "step_100", "step_120", "step_140", "step_160", "step_180", "step_200", "step_220", "step_240", "step_260", "step_280", "step_300", "step_320", "step_340", "step_360", "ste`
- **V3b** PASS: every manifest on the topic carries an approval from the publishing policy. `{"manifests": 30}`
- **V4** PASS: the server ends on the last approved version and its adapter digest equals the registry's. `{"active": "step_590", "last_approved": "step_590", "server_digest": "09f22976b783ebd5b48feeb06f7e9aac97383bbb48781170163c4386e4a78ec5", "registry_digest": "09f22976b783ebd5b48feeb06f7e9aac97383bbb48781170163c4386e4a78ec5", "server_match": true}`
- **V5** PASS: header and body name the same version on every answer, and versions never go backwards. `{"header_body_mismatches": [], "backwards": false}`
- **V6** PASS: the server rejected no frame and reported no consumer or applier error. `{"rejected": {}, "health": "ok", "consumer_error": null, "applier_error": null}`
- **V7** PASS: one partition assignment, no rebalance, and every training record reached the trainer. `{"assignments": 1, "rebalance_lines": 0, "trainer_total_messages_seen": 9440, "expected_records": 9440}`
- **V7b** PASS: the training topic holds every stream row plus the two control messages. `{"records_on_topic": 9442, "expected": 9442}`

## Agreement with the in-process run of the same seed

- Gate decisions compared: 150; identical: 150; different: 0.
- Candidate adapter digests compared: 155; bit-identical: 155.
- identical digests mean the two runs trained bit-identically (expected on CPU; on a GPU, kernels are not bit-deterministic and small differences are normal)

## Every policy's served accuracy in this run (monitor set; one training run, so one seed; the shadow policies only decided, only the publishing policy sent adapters)

| policy | served accuracy % (mean over checks) | in damaged spans | outside | promoted | refused | harmful promoted | improving refused | exposure checks | longest stale (steps) |
|---|---|---|---|---|---|---|---|---|---|
| A_no_gate | 98.1 | - | 98.1 | 21 | 0 | 0/0 | 0/2 | 0 | 0 |
| C_two_set | 87.1 | - | 87.1 | 5 | 16 | 0/0 | 12/12 | 0 | 260 |
| D_fresh_only | 97.9 | - | 97.9 | 19 | 2 | 0/0 | 1/2 | 0 | 20 |
| S_frozen | 87.1 | - | 87.1 | 1 | 20 | 0/0 | 12/12 | 0 | 340 |
| Y_yearly | 95.7 | - | 95.7 | 4 | 17 | 0/0 | 3/5 | 0 | 80 |

## Publishing policy's served accuracy in this run (monitor set; from this run's own gate files)

```
{
 "arm": "A_no_gate",
 "n_checks": 17,
 "mean_served_acc": 0.9812509142713426,
 "mean_served_acc_in_tainted_spans": null,
 "mean_served_acc_outside_tainted_spans": 0.9812509142713426,
 "mean_served_macro_f1": 0.9765690303017135,
 "mean_anchor_acc": 0.8619799139167863,
 "final_acc": 1.0,
 "final_macro_f1": 1.0,
 "promotions": 21,
 "refusals": 0,
 "reason_codes": {
  "publish_all": 21
 },
 "false_promotions": {
  "k": 0,
  "n": 0,
  "rate": null,
  "lo": null,
  "hi": null
 },
 "false_refusals": {
  "k": 0,
  "n": 2,
  "rate": 0.0,
  "lo": 0.0,
  "hi": 0.6576197760453506
 },
 "neutral_candidates": 15,
 "damage_exposure_checks": 0,
 "tainted_span_checks": 0,
 "steps_since_promotion_mean": 0.0,
 "steps_since_promotion_max": 0,
 "time_to_recover_steps": [],
 "gate_wall_s_total": 27.192629691001002,
 "gate_share_of_run": null
}
```

Timing: whole run 4.0 min, trainer 3.8 min. Raw files: `live/client.jsonl` (every answer), `live/topic_frames.json` (every frame on the weights topic), `live/adapter_final.json`, `live/adapter_history.json`, `live/metrics_final.json`, `live/server.log`, `live/trainer.log`, `live/producer.log`, `live/live_config.yaml`.