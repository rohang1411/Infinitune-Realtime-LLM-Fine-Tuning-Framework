"""Event bus: in-process fan-out with a durable JSONL log per run and SSE framing.

Subscribers get a bounded queue; a slow subscriber loses the oldest events (and is told how many were dropped)
instead of blocking the trainer. The JSONL log is the source of truth, so a late or reconnecting client replays
from ``Last-Event-ID`` rather than relying on the queue.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

SECRET_KEYS = ("token", "secret", "password", "passwd", "api_key", "apikey", "authorization", "hmac_key", "webhook", "credential")


def _token_count(key: Any, value: Any) -> bool:
    """``tokens_per_second: 812.4`` is a measurement, not a secret: masking it made a finished training run unreadable when its evaluation was resumed."""
    k = str(key).lower()
    return isinstance(value, (int, float)) and "tokens" in k and not any(s in k.replace("token", "") for s in SECRET_KEYS)


def scrub(obj: Any, _depth: int = 0) -> Any:
    """Replace values of secret-looking keys so tokens never reach manifests, configs, events or logs."""
    if _depth > 20:
        return "<too deep>"
    if isinstance(obj, dict):
        return {k: ("***" if any(s in str(k).lower() for s in SECRET_KEYS) and v not in (None, "", False) and not _token_count(k, v) else scrub(v, _depth + 1))
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v, _depth + 1) for v in obj]
    return obj


class EventLog:
    """Append-only JSONL with monotonically increasing ids; safe for concurrent writers in one process."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seal_torn_line()
        self._next = self._recover_next()

    def _seal_torn_line(self) -> None:
        """A crash can leave a final line without its newline; terminate it so the next event starts cleanly."""
        if self.path.is_file() and self.path.stat().st_size:
            with self.path.open("rb+") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")

    def _recover_next(self) -> int:
        if not self.path.is_file():
            return 1
        last = 0
        with self.path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    last = max(last, int(json.loads(line).get("id", 0)))
                except (ValueError, AttributeError):
                    continue                      # a torn final line from a crash is skipped, never fatal
        return last + 1

    def append(self, kind: str, data: Optional[Dict[str, Any]] = None, **meta: Any) -> Dict[str, Any]:
        with self._lock:
            ev = {"id": self._next, "ts": time.time(), "kind": kind, "data": scrub(data or {}), **meta}
            line = json.dumps(ev, default=str, ensure_ascii=False) + "\n"
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(line)
                f.flush()
            self._next += 1
            return ev

    def read(self, after_id: int = 0, kind: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not self.path.is_file():
            return out
        with self.path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("id", 0) > after_id and (kind is None or ev.get("kind") == kind):
                    out.append(ev)
                    if limit and len(out) >= limit:
                        break
        return out


class Subscription:
    def __init__(self, bus: "EventBus", topic: str, maxsize: int):
        self._bus, self.topic = bus, topic
        self.q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=maxsize)
        self.dropped = 0

    def put(self, ev: Dict[str, Any]) -> None:
        while True:
            try:
                self.q.put_nowait(ev)
                return
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def get(self, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        self._bus._unsubscribe(self)


class EventBus:
    def __init__(self) -> None:
        self._subs: Dict[str, List[Subscription]] = {}
        self._lock = threading.Lock()

    def subscribe(self, topic: str = "*", maxsize: int = 1000) -> Subscription:
        sub = Subscription(self, topic, maxsize)
        with self._lock:
            self._subs.setdefault(topic, []).append(sub)
        return sub

    def _unsubscribe(self, sub: Subscription) -> None:
        with self._lock:
            if sub in self._subs.get(sub.topic, []):
                self._subs[sub.topic].remove(sub)

    def publish(self, topic: str, ev: Dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._subs.get(topic, [])) + list(self._subs.get("*", []))
        for s in targets:
            s.put(ev)


def sse_frame(ev: Dict[str, Any], event_name: Optional[str] = None) -> str:
    """Server-Sent Events frame. Newlines inside data are impossible (single-line JSON), so framing cannot be broken."""
    body = json.dumps(ev, default=str, ensure_ascii=False).replace("\n", "\\n")
    name = event_name or str(ev.get("kind", "message")).replace("\n", " ")
    return f"id: {ev.get('id', '')}\nevent: {name}\ndata: {body}\n\n"


def sse_stream(log: EventLog, sub: Optional[Subscription], after_id: int = 0, heartbeat: float = 15.0,
               stop: Optional[threading.Event] = None) -> Iterator[str]:
    """Replay from the log, then follow live events; emits a comment heartbeat so proxies keep the connection."""
    last = after_id
    for ev in log.read(after_id):
        last = ev["id"]
        yield sse_frame(ev)
    if sub is None:
        return
    while not (stop and stop.is_set()):
        ev = sub.get(timeout=heartbeat)
        if ev is None:
            yield ": keep-alive\n\n"
            continue
        if ev.get("id", 0) <= last:
            continue
        last = ev["id"]
        yield sse_frame(ev)
