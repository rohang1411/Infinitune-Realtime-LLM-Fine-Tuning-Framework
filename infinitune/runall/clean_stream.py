"""Runs one clean-stream campaign (``infinitune/streaming/colab_campaign.py``) as a step of the unattended run, and the small Kafka check that comes before spending."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence


def _plain(cmd: Sequence[str], work: Path, *, env=None, cwd=None, **_: Any) -> int:
    """Saving, logging and downloads are the unattended run's job, so the campaign's own autosave is replaced by a plain call."""
    return subprocess.call(list(cmd), env=env, cwd=cwd)


def kafka_check(work: Path, port: int = 9092) -> None:
    """Java, the Kafka download, a broker start and one message there and back. No GPU."""
    from infinitune.streaming import colab_campaign as CC, kafka_live as KL
    CC.ensure_java(lambda cmd: subprocess.call(list(cmd)))
    work.mkdir(parents=True, exist_ok=True)
    broker = KL.ensure_broker(work, port=port)
    try:
        from kafka import KafkaConsumer, KafkaProducer
        topic = f"check-{int(time.time())}"
        KL.create_topics(broker.bootstrap, [topic])
        p = KafkaProducer(bootstrap_servers=broker.bootstrap)
        p.send(topic, b"ping").get(timeout=30)
        p.close()
        c = KafkaConsumer(topic, bootstrap_servers=broker.bootstrap, auto_offset_reset="earliest", consumer_timeout_ms=30000, group_id=None)
        got = next((m.value for m in c), None)
        c.close()
        if got != b"ping":
            raise KL.LiveError(f"the message did not come back from the broker (got {got!r})")
    finally:
        broker.stop()
    print("KAFKA CHECK OK", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gate-stream-clean", "gate-stream-clean-kafka", "kafka-check"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[51, 52, 53])
    ap.add_argument("--max-gpu-hours", type=float, default=3.5)
    a = ap.parse_args(argv)
    work = Path(a.work)
    if a.what == "kafka-check":
        kafka_check(work)
        return 0
    from infinitune.streaming import colab_campaign as CC
    return CC.run_gate_stream([a.what], seeds=a.seeds, work=work, saves=work.parent / "saves", results_dir=work.parent / "saves", search_zips=(), runner=_plain, download=None,
                              approved_gpu_hours=a.max_gpu_hours, extra_settings={"speed": "auto", "exploratory_arms": False, "max_gpu_hours": a.max_gpu_hours})


if __name__ == "__main__":
    sys.exit(main())
