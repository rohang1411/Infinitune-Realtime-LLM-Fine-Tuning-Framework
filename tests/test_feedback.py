import json
import time

import pytest

from infinitune.feedback import (Budget, FeedbackError, FeedbackStore, ReviewPolicy, ReviewQueue, TriggerPolicy, event_json_schema, mix_with_replay, parse_event,
                                 should_train, to_training_record)
from infinitune.feedback.store import heldout_bucket, split_heldout


def ev(i=1, signal=None, **kw):
    base = {"event_id": f"e{i}", "tenant": "acme", "prompt": f"prompt {i}", "response": f"answer {i}", "signal": signal or {"type": "accept"}}
    base.update(kw)
    return base


def test_schema_file_matches_the_code_and_events_validate_strictly():
    on_disk = json.loads(open("schemas/feedback_event.json", encoding="utf-8").read())
    assert on_disk == event_json_schema()
    e = parse_event(ev(1, {"type": "rating", "value": 0.8}, user="u1"))
    assert e.signal_type == "rating" and e.to_dict()["signal"] == {"type": "rating", "value": 0.8}
    for bad, msg in [({"x": 1}, "unknown field"), ({"event_id": "a"}, "tenant"), (ev(signal={"type": "like"}), "signal.type"), (ev(signal={"type": "rating", "value": 7}), "0 to 1"),
                     (ev(signal={"type": "rating", "value": True}), "0 to 1"), (ev(signal={"type": "correction"}), "corrected"), (ev(extra="x"), "unknown field"),
                     (ev(tenant=" "), "tenant"), (ev(prompt=5), "prompt"), (ev(ts="yesterday"), "ts"), (ev(ts=time.time() + 10 * 86400), "future"), ("string", "JSON object")]:
        with pytest.raises(FeedbackError, match=msg):
            parse_event(bad)


def test_training_record_mapping_covers_every_signal():
    assert to_training_record(parse_event(ev(signal={"type": "correction", "value": "better"})))["completion"] == "better"
    p = to_training_record(parse_event(ev(signal={"type": "preference", "value": "chosen text"})))
    assert p["canonical"] == "preference" and p["chosen"] == "chosen text" and p["rejected"] == "answer 1"
    assert to_training_record(parse_event(ev(signal={"type": "accept"})))["label"] is True
    assert to_training_record(parse_event(ev(signal={"type": "reject"})))["label"] is False
    assert to_training_record(parse_event(ev(signal={"type": "rating", "value": 0.9})))["label"] is True
    assert to_training_record(parse_event(ev(signal={"type": "rating", "value": 0.1})))["label"] is False
    assert to_training_record(parse_event(ev(signal={"type": "rating", "value": 0.5}))) is None


def test_store_is_idempotent_isolated_redacted_and_survives_torn_lines(tmp_path):
    s = FeedbackStore(tmp_path, redact=True)
    r = s.ingest(ev(1, prompt="mail me at jane.doe@example.com please"))
    assert r["status"] == "stored" and r["redacted"].get("EMAIL") == 1
    assert s.ingest(ev(1))["status"] == "duplicate"
    s.ingest(ev(2, tenant="other"))
    assert [e["event_id"] for e in s.events("acme")] == ["e1"] and [e["event_id"] for e in s.events("other")] == ["e2"]
    assert "jane.doe@example.com" not in (tmp_path / "acme" / "feedback.jsonl").read_text(encoding="utf-8")
    with (tmp_path / "acme" / "feedback.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"event_id": "torn')
    assert [e["event_id"] for e in FeedbackStore(tmp_path).events("acme")] == ["e1"]
    assert FeedbackStore(tmp_path).ingest(ev(1))["status"] == "duplicate"           # dedupe survives a restart
    with pytest.raises(ValueError):
        s.ingest(ev(3, tenant="../escape"))


def test_retention_and_erasure(tmp_path):
    s = FeedbackStore(tmp_path, retention_days=1)
    s.ingest(ev(1, ts=time.time() - 3 * 86400))
    s.ingest(ev(2))
    assert s.purge("acme") == {"kept": 1, "dropped": 1, "undated": 0}
    assert s.ingest(ev(1))["status"] == "stored"                                   # purged ids can be re-ingested
    assert s.delete_tenant("acme") is True and list(s.events("acme")) == [] and s.delete_tenant("acme") is False


def test_heldout_slice_is_deterministic_stable_and_roughly_the_requested_size():
    events = [{"event_id": f"e{i}"} for i in range(5000)]
    train, held = split_heldout(events, 0.1)
    assert 0.08 < len(held) / 5000 < 0.12 and not {e["event_id"] for e in train} & {e["event_id"] for e in held}
    train2, held2 = split_heldout(events + [{"event_id": "new1"}, {"event_id": "new2"}], 0.1)
    assert {e["event_id"] for e in held} <= {e["event_id"] for e in held2}          # growing the data never moves an old event into training
    assert heldout_bucket("e1") == heldout_bucket("e1") and 0 <= heldout_bucket("e1") < 1


def test_replay_mixing_ratio_and_guards():
    import random
    new, old = [{"n": i} for i in range(30)], [{"o": i} for i in range(100)]
    mixed = mix_with_replay(new, old, 0.25, random.Random(1))
    assert len(mixed) == 40 and sum("o" in m for m in mixed) == 10
    assert mix_with_replay(new, [], 0.5) == new and mix_with_replay(new, old, 0) == new
    with pytest.raises(ValueError):
        mix_with_replay(new, old, 1.0)


def test_review_queue_holds_rate_outlier_toxic_and_overconfident_disagreement(tmp_path):
    q = ReviewQueue(tmp_path / "q.db", ReviewPolicy(max_events_per_user_per_hour=3, min_history_for_outliers=10, toxicity_check=lambda t: "badword" in t))
    now = time.time()
    decisions = [q.evaluate(parse_event(ev(i, user="spammer")), now=now + i) for i in range(5)]
    assert [d.action for d in decisions] == ["accept", "accept", "accept", "hold", "hold"] and "rate" in decisions[3].reasons[0]
    for i in range(20):
        q.evaluate(parse_event(ev(100 + i, response="x" * 50)))
    out = q.evaluate(parse_event(ev(200, response="y" * 5000)))
    assert out.action == "hold" and "outlier length" in out.reasons[0]
    assert q.evaluate(parse_event(ev(201, response="this is a badword"))).action == "hold"
    bd = q.evaluate(parse_event(ev(202, signal={"type": "reject"})), model_confidence=0.97)
    assert bd.action == "hold" and "confident" in bd.reasons[0]
    assert q.evaluate(parse_event(ev(203, signal={"type": "accept"})), model_confidence=0.97).action == "accept"
    broken = ReviewQueue(tmp_path / "q2.db", ReviewPolicy(toxicity_check=lambda t: 1 / 0))
    assert broken.evaluate(parse_event(ev(1))).action == "hold"                       # a broken checker holds, never passes
    q.close(); broken.close()


def test_review_queue_hold_approve_reject_are_final(tmp_path):
    q = ReviewQueue(tmp_path / "q.db")
    e1, e2 = parse_event(ev(1)), parse_event(ev(2))
    q.hold(e1, ["r1"]); q.hold(e2, ["r2"])
    assert [p["event_id"] for p in q.pending()] == ["e1", "e2"] and q.pending("nobody") == []
    approved = q.resolve("e1", True)
    assert approved["event_id"] == "e1" and q.resolve("e2", False) is None
    assert q.pending() == []
    with pytest.raises(ValueError, match="already"):
        q.resolve("e1", False)
    with pytest.raises(KeyError):
        q.resolve("zzz", True)
    q.close()


def test_triggers_respect_gap_and_budgets():
    pol, bud = TriggerPolicy(min_new_examples=100, on_drift=True, every_seconds=3600, min_gap_seconds=300), Budget(max_train_seconds_per_day=600, max_examples_per_tenant_per_day=1000)
    assert should_train(pol, bud, new_examples=10, drift_fired=False, seconds_since_last_train=100).train is False
    d = should_train(pol, bud, new_examples=150, drift_fired=True, seconds_since_last_train=1000)
    assert d.train and len(d.reasons) == 2
    assert not should_train(pol, bud, new_examples=150, drift_fired=False, seconds_since_last_train=60).train
    assert "daily training budget" in should_train(pol, bud, new_examples=150, drift_fired=False, seconds_since_last_train=1000, train_seconds_today=700).blocked_by[0]
    capped = should_train(pol, bud, new_examples=150, drift_fired=False, seconds_since_last_train=1000, examples_today_by_tenant={"acme": 5000, "b": 3})
    assert not capped.train and "acme" in capped.blocked_by[0] and "b" not in capped.blocked_by[0].split("cap:")[1].split("(")[0]
    assert should_train(pol, bud, new_examples=0, drift_fired=False, seconds_since_last_train=7200).train
