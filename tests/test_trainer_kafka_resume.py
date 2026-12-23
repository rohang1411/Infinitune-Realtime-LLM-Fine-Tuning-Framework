"""Crash-safe streaming resume: the run state stores the consumer's Kafka offsets, and a restarted trainer reads each record once.

Before this change only gate runs fed from a replay file could resume (one offset into a file); a Kafka run that died started
again from the beginning (kafka_live turned resume off for that reason). Now every run state carries {"topic:partition": offset}
for all assigned partitions, runs without the gate can write one (training.run_state), and a Kafka consumer is sought to those
offsets on restart. Checked here on the real ``trainer.train_model`` with a tiny CPU model: an interrupted run plus its resume
ends with exactly the adapter and counters of an uninterrupted run.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
from kafka import TopicPartition

import trainer
from tests import stream_harness as H
from infinitune.streaming import hook


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return H.tiny_model_dir(tmp_path_factory.mktemp("resume_model"))


class FakeKafka(H.ReplayForKafka):
    """A replay file that behaves like a subscribed KafkaConsumer: assignment only after a poll, seek_to_beginning, beginning_offsets."""

    def __init__(self, path, *, first_offset: int = 0, join_polls: int = 1, topic: str = "tr"):
        super().__init__(path, topic=topic)
        self._joined = join_polls == 0
        self._join_polls = join_polls
        self._first = first_offset
        self.sought = []

    def poll(self, timeout_ms=0, max_records=None):
        if not self._joined:
            self._join_polls -= 1
            self._joined = self._join_polls <= 0
            return {}
        return super().poll(timeout_ms=timeout_ms, max_records=max_records)

    def assignment(self):
        return {self.tp} if self._joined else set()

    def seek(self, tp, offset):
        self.sought.append((tp, offset))
        super().seek(tp, offset)

    def seek_to_beginning(self, *tps):
        self._pos = self._first

    def beginning_offsets(self, tps):
        return {tp: self._first for tp in tps}


def _run(tmp: Path, model_dir: Path, stream: Path, *, consumer=None, steps=10 ** 6, test_mode=True, resume=False, source="replay"):
    tmp.mkdir(parents=True, exist_ok=True)
    cfg = H.base_config(tmp, model_dir, steps=steps, extra_training={
        "stream_source": source, "replay_path": str(stream), "seed": 3, "test_mode": test_mode, "resume": resume,
        "run_state": {"enabled": True, "every_steps": 4, "path": str(tmp / "rs" / "run_state.pt")}})
    prod = H.RecordingKafkaProducer()
    real = trainer.KafkaProducer
    trainer.KafkaProducer = lambda *a, **k: prod
    try:
        trainer.train_model(cfg, config_path="test", cli_device="cpu", consumer=consumer)
    finally:
        trainer.KafkaProducer = real
    return hook.load_run_state(tmp / "rs" / "run_state.pt")


def _same_adapter(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_replay_run_without_gate_resumes_to_the_same_adapter(tmp_path, model_dir):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(128, "2013-01-01", 300, seed=7))      # 16 optimizer steps of 8 records
    full = _run(tmp_path / "full", model_dir, stream)
    part = _run(tmp_path / "part", model_dir, stream, steps=8, test_mode=False)                     # "crashes" after step 8
    assert part["counters"]["optimization_step"] == 8 and part["counters"]["consumer_offsets"] == {"replay:0": 64}
    again = _run(tmp_path / "part", model_dir, stream, resume=True)
    assert again["counters"]["optimization_step"] == full["counters"]["optimization_step"] == 16
    assert again["counters"]["total_messages_seen"] == full["counters"]["total_messages_seen"] == 128
    _same_adapter(full["model_state"], again["model_state"])


def test_kafka_consumer_is_sought_to_the_saved_offsets(tmp_path, model_dir):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(128, "2013-01-01", 300, seed=7))
    full = _run(tmp_path / "full", model_dir, stream, consumer=FakeKafka(stream), source="kafka")
    _run(tmp_path / "part", model_dir, stream, consumer=FakeKafka(stream), source="kafka", steps=8, test_mode=False)
    restarted = FakeKafka(stream)                                   # a new process: a new consumer that would start at offset 0
    again = _run(tmp_path / "part", model_dir, stream, consumer=restarted, source="kafka", resume=True)
    assert restarted.sought and restarted.sought[0] == (TopicPartition("tr", 0), 64)
    assert again["counters"]["total_messages_seen"] == full["counters"]["total_messages_seen"]
    _same_adapter(full["model_state"], again["model_state"])


def test_kafka_resume_refuses_a_state_without_offsets(tmp_path, model_dir):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(64, "2013-01-01", 300, seed=7))
    st = _run(tmp_path / "part", model_dir, stream, steps=4, test_mode=False)
    st["counters"].pop("consumer_offsets")
    torch.save(st, tmp_path / "part" / "rs" / "run_state.pt")
    with pytest.raises(RuntimeError, match="no Kafka offsets"):
        _run(tmp_path / "part", model_dir, stream, consumer=FakeKafka(stream), source="kafka", resume=True)


# ---- seek_to_saved_offsets on its own

def test_waits_for_assignment_then_seeks(tmp_path):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(20, "2013-01-01", 30, seed=1))
    c = FakeKafka(stream, join_polls=3)
    out = trainer.seek_to_saved_offsets(c, {"tr:0": 12}, wait_s=5, log=lambda m: None)
    assert out == {"tr:0": 12} and c.position() == 12


def test_refuses_when_retention_deleted_unread_records(tmp_path):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(20, "2013-01-01", 30, seed=1))
    with pytest.raises(RuntimeError, match="retention"):
        trainer.seek_to_saved_offsets(FakeKafka(stream, first_offset=15), {"tr:0": 12}, wait_s=5, log=lambda m: None)


def test_refuses_when_a_saved_partition_is_owned_by_someone_else(tmp_path):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(20, "2013-01-01", 30, seed=1))
    with pytest.raises(RuntimeError, match="not assigned"):
        trainer.seek_to_saved_offsets(FakeKafka(stream), {"tr:0": 3, "tr:1": 5}, wait_s=5, log=lambda m: None)


def test_unknown_partition_starts_from_its_beginning(tmp_path):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(20, "2013-01-01", 30, seed=1))
    c = FakeKafka(stream, first_offset=2)
    c.poll(max_records=5)          # joins
    c.poll(max_records=5)          # reads 5 records that the run state never saw
    out = trainer.seek_to_saved_offsets(c, {}, wait_s=5, log=lambda m: None)
    assert out == {"tr:0": 2}


def test_no_assignment_in_time_is_an_error(tmp_path):
    stream = H.write_stream(tmp_path / "s.jsonl", H.make_rows(20, "2013-01-01", 30, seed=1))
    with pytest.raises(RuntimeError, match="no Kafka partition"):
        trainer.seek_to_saved_offsets(FakeKafka(stream, join_polls=10 ** 9), {"tr:0": 1}, wait_s=0.5, log=lambda m: None)
