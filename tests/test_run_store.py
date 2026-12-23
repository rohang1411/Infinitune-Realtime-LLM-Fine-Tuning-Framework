import json
import threading
import time

import pytest

from infinitune.config import resolve
from infinitune.store import EventLog, RunNotFound, RunStateError, RunStore, scrub, sse_frame, sse_stream

CFG = resolve(raw={"model": {"name": "distilgpt2"}, "dataset": {"name": "imdb"}}).data


@pytest.fixture
def store(tmp_path):
    s = RunStore(tmp_path)
    yield s
    s.close()


def _to_running(store, rid):
    for st in ("validating", "fit_check", "queued", "running"):
        store.transition(rid, st)


def test_create_run_writes_the_documented_layout(store):
    rid = store.create_run(CFG, name="My Run!", dataset_sha="abc", doctor={"device": "cpu"})
    d = store.path(rid)
    for f in ("config.resolved.yaml", "manifest.json", "events.jsonl"):
        assert (d / f).is_file()
    for sub in ("checkpoints", "evals", "logs"):
        assert (d / sub).is_dir()
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert man["provenance"]["run_id"] == rid and man["provenance"]["dataset_sha"] == "abc" and man["provenance"]["config_hash"]
    assert man["doctor"] == {"device": "cpu"}
    assert store.get(rid)["state"] == "created" and "my-run" in rid


def test_state_machine_rejects_illegal_moves_and_logs_every_transition(store):
    rid = store.create_run(CFG)
    with pytest.raises(RunStateError):
        store.transition(rid, "running")
    _to_running(store, rid)
    store.transition(rid, "paused"); store.transition(rid, "running"); store.transition(rid, "finishing"); store.transition(rid, "completed")
    with pytest.raises(RunStateError):
        store.transition(rid, "running")
    states = [e["data"]["to"] for e in store.log(rid).read(kind="state")]
    assert states == ["created", "validating", "fit_check", "queued", "running", "paused", "running", "finishing", "completed"]


def test_resume_needs_a_checkpoint(store):
    rid = store.create_run(CFG)
    _to_running(store, rid)
    store.transition(rid, "failed", "oom")
    assert store.get(rid)["error"] == "oom"
    with pytest.raises(RunStateError):
        store.transition(rid, "queued")
    (store.path(rid) / "checkpoints" / "step_000050").mkdir()
    store.transition(rid, "queued")
    assert store.get(rid)["state"] == "queued"


def test_state_survives_restart_and_recover_marks_dead_runs_stopped(tmp_path):
    s1 = RunStore(tmp_path)
    rid = s1.create_run(CFG)
    _to_running(s1, rid)
    s1.close()
    s2 = RunStore(tmp_path)
    assert s2.get(rid)["state"] == "running"
    assert s2.recover(stale_after=0.0) == [rid]
    assert s2.get(rid)["state"] == "stopped"
    last = s2.log(rid).read(kind="state")[-1]["data"]
    assert last["to"] == "stopped" and "restarted" in last["reason"]
    s2.close()


def test_recover_leaves_live_runs_alone(store):
    rid = store.create_run(CFG)
    _to_running(store, rid)
    store.heartbeat(rid)
    assert store.recover(stale_after=60) == []


def test_reindex_rebuilds_from_directories(tmp_path):
    s = RunStore(tmp_path)
    rid = s.create_run(CFG)
    _to_running(s, rid)
    s._db.execute("DELETE FROM runs")
    assert s.reindex() == 1 and s.get(rid)["state"] == "running"
    s.close()


def test_secrets_never_reach_disk(store):
    cfg = json.loads(json.dumps(CFG))
    cfg["kafka"]["client"] = {"sasl_plain_password": "hunter2-super-secret", "security_protocol": "SASL_SSL"}
    cfg["hf_token"] = "hf_" + "a" * 34
    rid = store.create_run(cfg, doctor={"hf_token": "hf_" + "b" * 34})
    store.emit(rid, "note", {"api_key": "sk-should-not-appear"})
    store.write_run_summary(rid, {"webhook_url": "https://hooks.example/secret", "ok": 1})
    blob = "".join(p.read_text(encoding="utf-8", errors="replace") for p in store.path(rid).rglob("*") if p.is_file())
    for secret in ("hunter2-super-secret", "hf_" + "a" * 34, "hf_" + "b" * 34, "sk-should-not-appear", "hooks.example/secret"):
        assert secret not in blob
    assert "SASL_SSL" in blob and "***" in blob


def test_scrub_is_recursive_and_keeps_non_secrets():
    out = scrub({"a": {"password": "x", "keep": 1, "list": [{"Authorization": "Bearer abc"}]}, "token": "", "n": None})
    assert out["a"]["password"] == "***" and out["a"]["keep"] == 1 and out["a"]["list"][0]["Authorization"] == "***"
    assert out["token"] == ""                    # empty values are not masked: nothing to hide


def test_run_ids_cannot_traverse(store):
    for bad in ("../x", "a/../b", "", ".."):
        with pytest.raises(RunNotFound):
            store.path(bad)
    with pytest.raises(RunNotFound):
        store.get("nope")


def test_metrics_roundtrip_and_summary_size_cap(store):
    rid = store.create_run(CFG)
    for i in range(5):
        store.log_metrics(rid, i, {"loss": 1.0 / (i + 1)})
    assert [m["step"] for m in store.read_metrics(rid, last=2)] == [3, 4]
    store.write_run_summary(rid, {"status": "ok"})
    with pytest.raises(ValueError):
        store.write_run_summary(rid, {"blob": "x" * 30_000})


def test_event_bus_fans_out_and_slow_subscribers_do_not_block(store):
    rid = store.create_run(CFG)
    sub = store.bus.subscribe(rid, maxsize=3)
    star = store.bus.subscribe("*")
    for i in range(10):
        store.emit(rid, "tick", {"i": i})
    assert sub.dropped >= 7 and sub.q.qsize() == 3
    assert star.q.qsize() == 10
    assert sub.get(timeout=0.1)["data"]["i"] == 7
    sub.close(); star.close()


def test_event_log_ids_continue_after_restart_and_torn_lines_are_skipped(tmp_path):
    p = tmp_path / "e.jsonl"
    log = EventLog(p)
    log.append("a"); log.append("b")
    with p.open("a", encoding="utf-8") as f:
        f.write('{"id": 3, "kind": "tor')            # crash mid-write
    log2 = EventLog(p)
    ev = log2.append("c")
    assert ev["id"] == 3
    assert [e["kind"] for e in log2.read()] == ["a", "b", "c"]
    assert [e["kind"] for e in log2.read(after_id=2)] == ["c"]


def test_event_log_is_thread_safe(tmp_path):
    log = EventLog(tmp_path / "e.jsonl")
    def work():
        for _ in range(50):
            log.append("x")
    ts = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in ts]; [t.join() for t in ts]
    ids = [e["id"] for e in log.read()]
    assert ids == list(range(1, 301))


def test_sse_framing_replays_then_follows(store):
    rid = store.create_run(CFG)
    store.emit(rid, "tick", {"msg": "line1\nline2"})
    stop = threading.Event()
    sub = store.bus.subscribe(rid)
    gen = sse_stream(store.log(rid), sub, after_id=0, heartbeat=0.05, stop=stop)
    first = next(gen)
    assert first.startswith("id: 1\nevent: state\n")
    frames = [first, next(gen)]
    assert "\\n" in frames[1] and frames[1].count("\n") == 4        # newline inside data cannot break the frame
    nxt = next(gen)
    assert nxt.startswith(": keep-alive")
    store.emit(rid, "live", {"x": 1})
    live = next(gen)
    assert "event: live" in live
    stop.set()
    assert sse_frame({"id": 9, "kind": "x\ny"}).startswith("id: 9\nevent: x y\n")


def test_stop_flag(store):
    rid = store.create_run(CFG)
    assert not store.stop_requested(rid)
    store.request_stop(rid)
    assert store.stop_requested(rid)


def test_a_token_count_is_a_measurement_and_a_token_is_a_secret(tmp_path):
    from infinitune.store import scrub
    d = {"tokens_per_second": 812.4, "max_new_tokens": 256, "hf_token": "hf_abc", "token": 12345, "tokens": "a b", "api_key": 7}
    assert scrub(d) == {"tokens_per_second": 812.4, "max_new_tokens": 256, "hf_token": "***", "token": "***", "tokens": "***", "api_key": "***"}
