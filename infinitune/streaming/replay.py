"""A replayable, offset-addressed record source that looks like the part of KafkaConsumer the trainer uses.

The experiment runner feeds the REAL trainer loop from a stream file (so the code under test is the code that runs against a
broker); the only thing that differs from a Kafka run is where the bytes come from, and the run's transport label says so.
Offsets are positions in the file, so a run can be resumed at an exact record.
"""

from __future__ import annotations

import json
from collections import namedtuple
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from kafka import TopicPartition

Message = namedtuple("Message", ["topic", "partition", "offset", "key", "value", "timestamp"])


class ReplayConsumer:
    """poll / assignment / position / end_offsets / seek / close, with a final ``{"_eof": true}`` marker like the Kafka producer sends."""

    def __init__(self, path: Any, *, topic: str = "replay", partition: int = 0, start_offset: int = 0, eof_marker: bool = True) -> None:
        lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        for i, ln in enumerate(lines):
            try:
                json.loads(ln)
            except ValueError as exc:
                raise ValueError(f"replay file {path}: line {i + 1} is not JSON ({exc})") from exc
        if eof_marker:
            lines.append(json.dumps({"_eof": True}))
        self._values: List[bytes] = [ln.encode("utf-8") for ln in lines]
        self.tp = TopicPartition(topic, partition)
        if not (0 <= start_offset <= len(self._values)):
            raise ValueError(f"start_offset {start_offset} is outside the replay file (0..{len(self._values)})")
        self._pos = int(start_offset)
        self.closed = False

    # --- the KafkaConsumer surface the trainer touches
    def poll(self, timeout_ms: int = 0, max_records: Optional[int] = None) -> Dict[TopicPartition, List[Message]]:
        if self._pos >= len(self._values):
            return {}
        n = len(self._values) - self._pos if max_records is None else min(int(max_records), len(self._values) - self._pos)
        out = [Message(self.tp.topic, self.tp.partition, self._pos + i, None, self._values[self._pos + i], 0) for i in range(n)]
        self._pos += n
        return {self.tp: out}

    def assignment(self) -> set:
        return {self.tp}

    def position(self, tp: Optional[TopicPartition] = None) -> int:
        return self._pos

    def end_offsets(self, partitions: Iterable[TopicPartition]) -> Dict[TopicPartition, int]:
        return {tp: len(self._values) for tp in partitions}

    def seek(self, tp: TopicPartition, offset: int) -> None:
        self._pos = int(offset)

    def close(self) -> None:
        self.closed = True

    def __len__(self) -> int:
        return len(self._values)
