"""Per-tenant feedback store: idempotent, redacted on the way in, with retention and a deterministic held-out slice."""

from __future__ import annotations

import hashlib
import json
import random
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from infinitune.data.privacy import RegexRedactor, purge_expired, redact_record, tenant_dir
from infinitune.feedback.schema import FeedbackEvent, parse_event


class FeedbackStore:
    def __init__(self, root: str | Path, *, redact: bool = False, retention_days: Optional[float] = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.redact = redact
        self.redactor = RegexRedactor() if redact else None
        self.retention_seconds = retention_days * 86400 if retention_days else None
        self._lock = threading.Lock()
        self._seen: Dict[str, set] = {}

    def _file(self, tenant: str) -> Path:
        return tenant_dir(self.root, tenant) / "feedback.jsonl"

    def _ids(self, tenant: str) -> set:
        if tenant not in self._seen:
            ids = set()
            f = self._file(tenant)
            if f.is_file():
                for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        ids.add(json.loads(line)["event_id"])
                    except (ValueError, KeyError):
                        continue
            self._seen[tenant] = ids
        return self._seen[tenant]

    def ingest(self, raw: Any) -> Dict[str, Any]:
        """Validate and append. Re-sending the same event_id is a no-op (``duplicate``), so retries and at-least-once delivery are safe."""
        ev = parse_event(raw)
        with self._lock:
            ids = self._ids(ev.tenant)
            if ev.event_id in ids:
                return {"status": "duplicate", "event_id": ev.event_id}
            d = ev.to_dict()
            pii: Dict[str, int] = {}
            if self.redactor:
                d, pii = redact_record(d, self.redactor, fields={"prompt", "response", "value"})
                sig = d.get("signal") or {}
                if isinstance(sig.get("value"), str):
                    sig["value"], c = self.redactor.redact(sig["value"])
                    for k, v in c.items():
                        pii[k] = pii.get(k, 0) + v
            with self._file(ev.tenant).open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
            ids.add(ev.event_id)
        return {"status": "stored", "event_id": ev.event_id, "redacted": pii}

    def events(self, tenant: str) -> Iterator[Dict[str, Any]]:
        f = self._file(tenant)
        if not f.is_file():
            return
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                yield json.loads(line)
            except ValueError:
                continue                                       # a torn line from a crash is skipped, never fatal

    def purge(self, tenant: str, *, now: Optional[float] = None) -> Dict[str, int]:
        if not self.retention_seconds:
            return {"kept": sum(1 for _ in self.events(tenant)), "dropped": 0, "undated": 0}
        with self._lock:
            out = purge_expired(self._file(tenant), self.retention_seconds, now=now)
            self._seen.pop(tenant, None)
            return out

    def delete_tenant(self, tenant: str) -> bool:
        """Right-to-erasure: remove everything stored for a tenant."""
        with self._lock:
            f = self._file(tenant)
            self._seen.pop(tenant, None)
            if f.is_file():
                f.unlink()
                return True
            return False


def heldout_bucket(event_id: str, salt: str = "infinitune-feedback") -> float:
    """Deterministic number in [0, 1) from the event id: the same event always lands on the same side of a split."""
    h = hashlib.sha256(f"{salt}:{event_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2 ** 64


def split_heldout(events: Sequence[Dict[str, Any]], frac: float = 0.1, salt: str = "infinitune-feedback"):
    """(train, heldout): the held-out slice decides promotion and is never trained on, and membership never changes as data grows."""
    train, held = [], []
    for e in events:
        (held if heldout_bucket(e["event_id"], salt) < frac else train).append(e)
    return train, held


def mix_with_replay(new: List[Dict[str, Any]], replay: List[Dict[str, Any]], ratio: float, rng: Optional[random.Random] = None) -> List[Dict[str, Any]]:
    """Add old examples so that about ``ratio`` of the result is replay (0 = none). Never returns held-out events: callers pass train only."""
    if not 0.0 <= ratio < 1.0:
        raise ValueError("replay ratio must be in [0, 1)")
    if not new or not replay or ratio == 0:
        return list(new)
    rng = rng or random.Random(0)
    k = min(len(replay), round(len(new) * ratio / (1 - ratio)))
    return list(new) + rng.sample(replay, k)
