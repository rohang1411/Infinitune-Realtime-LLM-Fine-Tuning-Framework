#!/usr/bin/env python
"""Crash-safe Kafka resume, checked through a REAL broker: kill the trainer with SIGKILL mid-run, restart it with resume, compare.

No GPU, no network beyond the one-time Kafka download (SHA-512 checked by infinitune.streaming.kafka_live). It starts a single-node
KRaft broker, writes a small synthetic stream to a topic, and runs the real ``trainer.py`` as a separate process three ways:

  1. reference      one uninterrupted run over the whole topic;
  2. crash          the same, killed with SIGKILL once its run state reaches ``--kill-after`` optimizer steps (records it had
                    already read past that point are lost with the process, as in a real crash);
  3. resume         a NEW process with ``training.resume: true``: it seeks the consumer to the offsets in the run state.

Checks (exit 0 only if all pass):
  R1 the crash run was really killed after the run state passed the kill step and before the end of the stream;
  R2 the resumed run read every record exactly once in total (records seen == records produced);
  R3 the resumed run's final adapter is bit-identical to the reference run's (CPU, same seed);
  R4 the resumed run's last saved offsets equal the last training record (only the end marker follows);
  R5 a two-partition topic, crashed and resumed the same way, also ends with records seen == records produced and offsets at the end.

    python scripts/kafka_resume_smoke.py --workdir /tmp/kafka_resume
Evidence (stdout + resume_smoke.json) proves the resume mechanics on a toy model; it says nothing about speed or model quality.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch                                                   # noqa: E402
import yaml                                                    # noqa: E402

from infinitune.streaming import hook                          # noqa: E402
from infinitune.streaming import kafka_live as KL              # noqa: E402
from tests import stream_harness as H                          # noqa: E402


def make_topic(bootstrap: str, name: str, partitions: int) -> None:
    from kafka import KafkaAdminClient
    from kafka.admin import NewTopic
    admin = KafkaAdminClient(bootstrap_servers=bootstrap, request_timeout_ms=30000)
    try:
        admin.create_topics([NewTopic(name=name, num_partitions=partitions, replication_factor=1)])
    finally:
        admin.close()


def produce(bootstrap: str, topic: str, rows, partitions: int) -> int:
    from kafka import KafkaProducer
    p = KafkaProducer(bootstrap_servers=bootstrap, acks="all")
    for i, r in enumerate(rows):
        p.send(topic, value=json.dumps(r).encode(), partition=i % partitions)
    for part in range(partitions):
        p.send(topic, value=json.dumps({"_eof": True}).encode(), partition=part)
    p.flush()
    p.close()
    return len(rows)


def write_cfg(run: Path, model_dir: Path, bootstrap: str, topic: str, *, resume: bool, every: int) -> Path:
    cfg = H.base_config(run, model_dir, extra_training={
        "seed": 3, "test_mode": True, "resume": resume, "eof_empty_polls": 3,
        "run_state": {"enabled": True, "every_steps": every, "path": str(run / "rs" / "run_state.pt")}})
    cfg["kafka"].update(bootstrap_servers=bootstrap, training_topic=topic, enable_lora_streaming=False, consumer_group_trainer=f"g-{topic}")
    run.mkdir(parents=True, exist_ok=True)
    path = run / ("resume.yaml" if resume else "run.yaml")
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def launch(cfg: Path, log: Path) -> subprocess.Popen:
    fh = log.open("wb")
    return subprocess.Popen([sys.executable, str(ROOT / "trainer.py"), "--config", str(cfg), "--device", "cpu"], cwd=str(ROOT), stdout=fh,
                            stderr=subprocess.STDOUT, start_new_session=True, env={**os.environ, "PYTHONPATH": str(ROOT)})


def state(run: Path):
    p = run / "rs" / "run_state.pt"
    if not p.is_file():
        return None
    try:
        return hook.load_run_state(p)
    except Exception:                                          # noqa: BLE001 - mid-replace on some filesystems: try again
        return None


def run_to_end(cfg: Path, run: Path, name: str, timeout: float = 900) -> dict:
    p = launch(cfg, run / f"{name}.log")
    rc = p.wait(timeout=timeout)
    if rc != 0:
        raise SystemExit(f"{name}: trainer exited {rc}; see {run / (name + '.log')}")
    return state(run)


def crash_and_resume(work: Path, model_dir: Path, bootstrap: str, topic: str, kill_after: int, every: int) -> dict:
    run = work / topic
    p = launch(write_cfg(run, model_dir, bootstrap, topic, resume=False, every=every), run / "crash.log")
    deadline, killed_at = time.time() + 900, None
    while time.time() < deadline and p.poll() is None:
        st = state(run)
        if st and st["counters"]["optimization_step"] >= kill_after:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            p.wait()
            killed_at = st["counters"]
            break
        time.sleep(0.05)
    finished_before_kill = killed_at is None
    resumed = run_to_end(write_cfg(run, model_dir, bootstrap, topic, resume=True, every=every), run, "resume")
    log = (run / "resume.log").read_text(errors="replace")
    return {"killed_at": killed_at, "finished_before_kill": finished_before_kill, "final": resumed,
            "resume_line": next((ln for ln in log.splitlines() if "resume: consumer positioned at" in ln), None)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/kafka_resume_smoke"))
    ap.add_argument("--port", type=int, default=19092)
    ap.add_argument("--records", type=int, default=192)       # 24 optimizer steps of 8 records
    ap.add_argument("--kill-after", type=int, default=8)
    ap.add_argument("--every", type=int, default=4)
    a = ap.parse_args()
    a.workdir.mkdir(parents=True, exist_ok=True)
    for old in ("ref1", "res1", "res2"):
        shutil.rmtree(a.workdir / old, ignore_errors=True)     # a run state left by an earlier smoke must never be "resumed"
    model_dir = H.tiny_model_dir(a.workdir)
    broker = KL.ensure_broker(a.workdir, port=KL.free_port(a.port))
    bs = broker.bootstrap
    rows = H.make_rows(a.records, "2013-01-01", 300, seed=7)
    out = {"records": a.records, "kill_after": a.kill_after, "checks": {}}
    try:
        make_topic(bs, "ref1", 1)
        make_topic(bs, "res1", 1)
        make_topic(bs, "res2", 2)
        for t, parts in (("ref1", 1), ("res1", 1), ("res2", 2)):
            produce(bs, t, rows, parts)
        ref = run_to_end(write_cfg(a.workdir / "ref1", model_dir, bs, "ref1", resume=False, every=a.every), a.workdir / "ref1", "reference")
        one = crash_and_resume(a.workdir, model_dir, bs, "res1", a.kill_after, a.every)
        two = crash_and_resume(a.workdir, model_dir, bs, "res2", a.kill_after, a.every)
        same = ref["model_state"].keys() == one["final"]["model_state"].keys() and all(
            torch.equal(ref["model_state"][k], one["final"]["model_state"][k]) for k in ref["model_state"])
        c = out["checks"]
        c["R1_killed_mid_run"] = bool(one["killed_at"]) and not one["finished_before_kill"] and one["killed_at"]["total_messages_seen"] < a.records
        c["R2_each_record_once"] = one["final"]["counters"]["total_messages_seen"] == a.records == ref["counters"]["total_messages_seen"]
        c["R3_adapter_identical_to_reference"] = bool(same)
        c["R4_offsets_at_end"] = one["final"]["counters"]["consumer_offsets"] == {"res1:0": a.records}     # last step boundary; the end marker follows
        c["R5_two_partitions"] = (two["final"]["counters"]["total_messages_seen"] == a.records and not two["finished_before_kill"]
                                  and a.records <= sum(two["final"]["counters"]["consumer_offsets"].values()) <= a.records + 2)
        out.update(reference={"counters": ref["counters"]}, one_partition={"killed_at": one["killed_at"], "final_counters": one["final"]["counters"],
                   "resume_line": one["resume_line"]}, two_partitions={"killed_at": two["killed_at"], "final_counters": two["final"]["counters"],
                   "resume_line": two["resume_line"]})
    finally:
        broker.stop()
    out["passed"] = all(out["checks"].values())
    (a.workdir / "resume_smoke.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))
    return 0 if out["passed"] else 5


if __name__ == "__main__":
    raise SystemExit(main())
