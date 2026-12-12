"""The live-run plumbing and its verifier, without a broker: config, install safety, the checks V1-V7 on synthetic raw files, the client against a local HTTP server.
The real thing (a KRaft broker plus the three scripts) is scripts/gate_stream_kafka_smoke.py; test_real_broker_smoke runs it when INFINITUNE_RUN_KAFKA_SMOKE=1."""

import io
import json
import os
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from infinitune.streaming import kafka_live as KL

PUB = KL.PUBLISHER


# ---------------------------------------------------------------------------------------------- install safety
def test_sha512_file_format_of_apache_is_parsed_and_a_short_one_is_refused():
    digest = "ab" * 64
    text = "kafka_2.13-3.9.0.tgz: " + "\n    ".join(" ".join(digest[i:i + 8].upper() for i in range(j, j + 32, 8)) for j in range(0, 128, 32))
    assert KL.parse_sha512(text) == digest
    with pytest.raises(KL.LiveError):
        KL.parse_sha512("name: ABCD EF")


def _tar(path: Path, members):
    with tarfile.open(path, "w:gz") as tf:
        for name, data, kind in members:
            ti = tarfile.TarInfo(name)
            if kind == "file":
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            else:
                ti.type = tarfile.SYMTYPE
                ti.linkname = data.decode()
                tf.addfile(ti)


def test_extraction_refuses_members_that_escape_the_target(tmp_path):
    ok = tmp_path / "ok.tgz"
    _tar(ok, [("a/b.txt", b"x", "file")])
    KL.safe_extract(ok, tmp_path / "out")
    assert (tmp_path / "out" / "a" / "b.txt").read_bytes() == b"x"
    for name, data, kind in [("../evil.txt", b"x", "file"), ("/abs/evil.txt", b"x", "file"), ("a/link", b"../../outside", "sym")]:
        bad = tmp_path / "bad.tgz"
        _tar(bad, [(name, data, kind)])
        with pytest.raises(KL.LiveError, match="refusing"):
            KL.safe_extract(bad, tmp_path / "out2")


def test_server_properties_make_one_kraft_node_with_one_partition_per_topic(tmp_path):
    p = KL.server_properties(port=19092, data_dir=tmp_path / "d")
    assert "process.roles=broker,controller" in p and "controller.quorum.voters=1@127.0.0.1:19093" in p
    assert "listeners=PLAINTEXT://127.0.0.1:19092,CONTROLLER://127.0.0.1:19093" in p and "advertised.listeners=PLAINTEXT://127.0.0.1:19092" in p
    assert "num.partitions=1" in p and f"log.dirs={tmp_path / 'd'}" in p and "offsets.topic.replication.factor=1" in p


# ---------------------------------------------------------------------------------------------- config
def _base():
    return {"project": {"name": "x", "output_dir": "/old"}, "model": {"name": "m", "precision": "fp32", "max_seq_length": 64},
            "lora": {"r": 4}, "training": {"learning_rate": 0.001, "stream_source": "replay", "replay_path": "/s.jsonl", "seed": 3, "test_mode": False},
            "kafka": {"bootstrap_servers": "unused:9092", "training_topic": "unused", "lora_updates_topic": "unused"},
            "preprocessing": {"prompt_template": "p {{ input }}", "response_template": " {{ target }}"}, "dataset": {}, "evaluation": {},
            "gate": {"enabled": True, "resume": True, "save_run_state": True, "policies": [{"name": "A_no_gate", "type": "publish_all", "publish": True},
                                                                                      {"name": PUB, "type": "two_set"}]}}


def test_live_config_trains_like_the_in_process_run_and_talks_kafka(tmp_path):
    base = _base()
    cfg = KL.live_config(base, stream=tmp_path / "s.jsonl", run_dir=tmp_path / "run", bootstrap="127.0.0.1:9092", rid="r1", port=8123, server_device="cpu")
    assert base["training"]["stream_source"] == "replay" and base["gate"]["resume"] is True      # the input is not modified
    assert cfg["training"]["stream_source"] == "kafka" and "replay_path" not in cfg["training"] and cfg["training"]["test_mode"] is True
    assert cfg["training"]["learning_rate"] == 0.001 and cfg["training"]["seed"] == 3 and cfg["lora"] == base["lora"] and cfg["model"] == base["model"]
    k = cfg["kafka"]
    assert k["training_topic"] == "gate-train-r1" and k["lora_updates_topic"] == "gate-lora-r1" and k["require_gate"] is True and k["integrity"] == "sha256"
    assert k["producer_send_interval"] == 0 and k["consumer_group_inference"] == "gate-infer-r1" and k["consumer_group_trainer"] == "gate-trainer-r1"
    d = cfg["dataset"]
    assert d["name"] == "json" and d["data_files"] == str(tmp_path / "s.jsonl") and d["shuffle"] is False and d["passthrough_columns"] == ["id", "date"]
    assert d["column_mapping"] == {"input_col": "input", "target_col": "target"}
    assert cfg["inference"]["host"] == "127.0.0.1" and cfg["inference"]["port"] == 8123 and cfg["inference"]["do_sample"] is False
    assert cfg["inference"]["auto_load_latest_checkpoint"] is False and cfg["project"]["output_dir"] == str(tmp_path / "run" / "trainer_out")
    assert cfg["gate"]["resume"] is False and cfg["gate"]["save_run_state"] is False
    assert [(p["name"], p["publish"]) for p in cfg["gate"]["policies"]] == [("A_no_gate", False), (PUB, True)]       # exactly one policy publishes: C
    json.dumps(cfg)     # YAML/JSON-safe


def test_a_second_run_gets_new_topics_and_an_unfinished_attempt_is_kept_not_overwritten(tmp_path):
    a = KL.live_config(_base(), stream=tmp_path / "s", run_dir=tmp_path, bootstrap="b", rid="r1", port=1, server_device=None)
    b = KL.live_config(_base(), stream=tmp_path / "s", run_dir=tmp_path, bootstrap="b", rid="r2", port=1, server_device=None)
    assert a["kafka"]["training_topic"] != b["kafka"]["training_topic"] and a["kafka"]["lora_updates_topic"] != b["kafka"]["lora_updates_topic"]
    run = tmp_path / "seed_1"
    assert KL.archive_failed_attempt(run) is None                      # nothing there
    run.mkdir()
    assert KL.archive_failed_attempt(run) is None                      # empty folder
    (run / "x.log").write_text("evidence")
    (run / "run_meta.json").write_text(json.dumps({"status": "failed"}))
    moved = KL.archive_failed_attempt(run)
    assert moved is not None and (moved / "x.log").read_text() == "evidence" and not run.exists()
    run.mkdir()
    (run / "run_meta.json").write_text(json.dumps({"status": "done"}))
    assert KL.archive_failed_attempt(run) is None and run.exists()      # a finished run is never moved


def test_prompts_come_from_the_stream_with_the_training_template(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps({"input": f"head {i}", "target": "A"}) for i in range(5)))
    assert KL._prompts_from_stream(f, "Headline: {{ input }}\nCategory:", n=3) == ["Headline: head 0\nCategory:", "Headline: head 1\nCategory:", "Headline: head 2\nCategory:"]
    (tmp_path / "e.jsonl").write_text("")
    with pytest.raises(KL.LiveError):
        KL._prompts_from_stream(tmp_path / "e.jsonl", "x")


# ---------------------------------------------------------------------------------------------- the verifier
def _run(tmp_path, *, approved=(100, 300), refused=(200,), served=None, final_digest=None, final_active=None, final_match=True, topic=None, answers=6,
         log=None, counters=None, mismatch=False, health="ok", records=640):
    run = tmp_path / "run"
    (run / "gate").mkdir(parents=True)
    (run / "live").mkdir()
    rows = [{"policy": PUB, "step": s, "version": f"step_{s}", "promoted": True} for s in approved] + [{"policy": PUB, "step": s, "version": f"step_{s}", "promoted": False} for s in refused]
    rows += [{"policy": "A_no_gate", "step": s, "version": f"step_{s}", "promoted": True} for s in (100, 200, 300)]
    rows.sort(key=lambda r: r["step"])
    (run / "gate" / "gate_decisions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (run / "gate" / f"registry_{PUB}.json").write_text(json.dumps({"versions": {f"step_{s}": {"adapter_sha": f"sha{s}"} for s in (*approved, *refused)}}))
    last = max(approved) if approved else None
    seq = served if served is not None else ["v0_base", "v0_base", f"step_{approved[0]}", f"step_{approved[0]}", f"step_{last}", f"step_{last}"][:answers]
    client = [{"i": i, "t": float(i), "status": 200, "version_header": v, "version_body": ("other" if (mismatch and i == 2) else v)} for i, v in enumerate(seq)]
    (run / "live" / "client.jsonl").write_text("\n".join(json.dumps(r) for r in client))
    frames = topic if topic is not None else [{"manifest": {"step_id": str(s), "gate": {"approved": True, "policy": PUB, "version": f"step_{s}"}}} for s in approved]
    (run / "live" / "topic_frames.json").write_text(json.dumps(frames))
    (run / "live" / "adapter_final.json").write_text(json.dumps({"active_version": final_active or f"step_{last}", "adapter_state_sha256": final_digest or f"sha{last}", "match": final_match}))
    (run / "live" / "metrics_final.json").write_text(json.dumps({"stream": {"counters": counters or {}, "consumer_error": None, "applier_error": None}}))
    (run / "live" / "health_final.json").write_text(json.dumps({"status": health}))
    (run / "live" / "trainer.log").write_text(log if log is not None else f"Partition assignment: {{TopicPartition(0)}}\nEnd-of-stream reached (total_messages_seen={records})\n")
    return run


def _ok(v):
    return {c["id"]: c["ok"] for c in v["checks"]}


def test_a_clean_run_passes_every_check(tmp_path):
    v = KL.verify_live(_run(tmp_path), expected_training_records=640)
    assert v["passed"], v["checks"]
    assert v["approved"] == ["step_100", "step_300"] and v["refused"] == ["step_200"] and v["served_versions"] == ["v0_base", "step_100", "step_300"]


def test_serving_a_refused_version_fails_v1_and_v2(tmp_path):
    v = KL.verify_live(_run(tmp_path, served=["v0_base", "step_100", "step_200", "step_300", "step_300", "step_300"]), expected_training_records=640)
    ok = _ok(v)
    assert not v["passed"] and not ok["V1"] and not ok["V2"]


def test_a_refused_version_on_the_topic_fails_v2_and_v3(tmp_path):
    frames = [{"manifest": {"step_id": str(s), "gate": {"approved": True, "policy": PUB, "version": f"step_{s}"}}} for s in (100, 200, 300)]
    ok = _ok(KL.verify_live(_run(tmp_path, topic=frames), expected_training_records=640))
    assert not ok["V2"] and not ok["V3"]


def test_a_manifest_without_an_approval_fails_v3b(tmp_path):
    frames = [{"manifest": {"step_id": "100", "gate": {"approved": True, "policy": PUB}}}, {"manifest": {"step_id": "300"}}]
    assert not _ok(KL.verify_live(_run(tmp_path, topic=frames), expected_training_records=640))["V3b"]


def test_the_server_ending_on_another_adapter_fails_v4(tmp_path):
    assert not _ok(KL.verify_live(_run(tmp_path / "a", final_digest="deadbeef"), expected_training_records=640))["V4"]
    assert not _ok(KL.verify_live(_run(tmp_path / "b", final_active="step_100"), expected_training_records=640))["V4"]
    assert not _ok(KL.verify_live(_run(tmp_path / "c", final_match=False), expected_training_records=640))["V4"]


def test_header_body_disagreement_and_going_backwards_fail_v5(tmp_path):
    assert not _ok(KL.verify_live(_run(tmp_path / "a", mismatch=True), expected_training_records=640))["V5"]
    assert not _ok(KL.verify_live(_run(tmp_path / "b", served=["v0_base", "step_100", "step_300", "step_100", "step_300", "step_300"]), expected_training_records=640))["V5"]
    assert not _ok(KL.verify_live(_run(tmp_path / "c", served=["v0_base", "step_100", "v0_base", "step_300", "step_300", "step_300"]), expected_training_records=640))["V5"]


def test_server_rejections_or_an_unhealthy_server_fail_v6(tmp_path):
    assert not _ok(KL.verify_live(_run(tmp_path / "a", counters={"rejected_gate_missing": 1}), expected_training_records=640))["V6"]
    assert not _ok(KL.verify_live(_run(tmp_path / "b", health="degraded"), expected_training_records=640))["V6"]


def test_a_rebalance_or_lost_records_fail_v7(tmp_path):
    assert not _ok(KL.verify_live(_run(tmp_path / "a", log="Partition assignment: {a}\nPartition assignment: {b}\ntotal_messages_seen=640\n"), expected_training_records=640))["V7"]
    assert not _ok(KL.verify_live(_run(tmp_path / "b", log="Partition assignment: {a}\nRevoking previously assigned partitions\ntotal_messages_seen=640\n"), expected_training_records=640))["V7"]
    assert not _ok(KL.verify_live(_run(tmp_path / "c", records=639), expected_training_records=640))["V7"]


def test_nothing_approved_means_the_server_must_still_serve_the_base_model(tmp_path):
    run = _run(tmp_path / "a", approved=(), refused=(100, 200), served=["v0_base"] * 4, topic=[], final_active="v0_base", answers=4)
    v = KL.verify_live(run, expected_training_records=640)
    assert v["passed"], v["checks"]
    run2 = _run(tmp_path / "b", approved=(), refused=(100,), served=["v0_base", "step_100", "step_100", "step_100"], topic=[], final_active="step_100", answers=4)
    assert not KL.verify_live(run2, expected_training_records=640)["passed"]


def test_too_few_answers_is_a_failure_not_a_pass(tmp_path):
    assert not _ok(KL.verify_live(_run(tmp_path, served=["v0_base", "step_300"], answers=2), expected_training_records=640))["V0"]


def test_comparison_with_the_in_process_run_counts_identical_and_different_decisions(tmp_path):
    def mk(d, promoted200, sha200):
        (d / "gate").mkdir(parents=True)
        rows = [{"policy": p, "step": s, "promoted": (promoted200 if (p == PUB and s == 200) else True), "status": "promoted"} for p in (PUB, "B") for s in (100, 200)]
        (d / "gate" / "gate_decisions.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        (d / "gate" / f"registry_{PUB}.json").write_text(json.dumps({"versions": {"step_100": {"adapter_sha": "a"}, "step_200": {"adapter_sha": sha200}}}))
    mk(tmp_path / "k", True, "x")
    mk(tmp_path / "i", True, "x")
    same = KL.compare_with_in_process(tmp_path / "k", tmp_path / "i")
    assert same["decisions_compared"] == 4 and same["decisions_identical"] == 4 and same["candidate_digests_identical"] == 2 and not same["differences"]
    mk(tmp_path / "k2", False, "y")
    diff = KL.compare_with_in_process(tmp_path / "k2", tmp_path / "i")
    assert diff["decisions_identical"] == 3 and len(diff["differences"]) == 1 and diff["candidate_digests_identical"] == 1


# ---------------------------------------------------------------------------------------------- the client
class _Handler(BaseHTTPRequestHandler):
    versions = ["v0_base", "step_100"]
    n = 0

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        v = self.versions[min(type(self).n // 2, len(self.versions) - 1)]
        type(self).n += 1
        body = json.dumps({"generated_text": "Sports", "adapter_version": v}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("X-Adapter-Version", v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        return None


def test_the_client_logs_the_version_header_of_every_answer(tmp_path):
    _Handler.n = 0
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cl = KL.Client(f"http://127.0.0.1:{srv.server_address[1]}", ["p1", "p2"], tmp_path / "c.jsonl", interval_s=0.01, timeout_s=5)
        cl.start()
        import time
        deadline = time.time() + 10
        while cl.n < 6 and time.time() < deadline:
            time.sleep(0.02)
        cl.stop()
    finally:
        srv.shutdown()
    rows = [json.loads(x) for x in (tmp_path / "c.jsonl").read_text().splitlines()]
    assert len(rows) >= 6 and all(r["status"] == 200 and r["version_header"] == r["version_body"] for r in rows)
    assert {r["version_header"] for r in rows} == {"v0_base", "step_100"} and cl.errors == 0


def test_the_client_records_a_dead_server_as_an_error_and_keeps_going(tmp_path):
    cl = KL.Client("http://127.0.0.1:1", ["p"], tmp_path / "c.jsonl", interval_s=0.01, timeout_s=1)
    cl.start()
    import time
    time.sleep(0.4)
    cl.stop()
    rows = [json.loads(x) for x in (tmp_path / "c.jsonl").read_text().splitlines()]
    assert rows and all(r["status"] is None and "error" in r for r in rows) and cl.errors == len(rows)


def test_a_port_that_nothing_listens_on_is_not_a_broker():
    assert KL.broker_ready("127.0.0.1:1", 1.0) is False


# ---------------------------------------------------------------------------------------------- the real thing
@pytest.mark.skipif(os.environ.get("INFINITUNE_RUN_KAFKA_SMOKE") != "1", reason="starts a real KRaft broker and three processes (about 10 minutes); set INFINITUNE_RUN_KAFKA_SMOKE=1")
def test_real_broker_smoke(tmp_path):
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "gate_stream_kafka_smoke.py"), "--workdir", str(tmp_path / "w")], capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
