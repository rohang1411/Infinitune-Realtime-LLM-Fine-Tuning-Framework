"""Review queue: the main poisoning defense besides the promotion gate. Suspicious feedback waits for a human instead of training."""

from __future__ import annotations

import json
import sqlite3
import statistics
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

from infinitune.feedback.schema import FeedbackEvent


@dataclass
class ReviewPolicy:
    max_events_per_user_per_hour: int = 50
    max_response_chars_zscore: float = 4.0
    min_history_for_outliers: int = 30
    confidence_disagreement: float = 0.9          # model was this sure of its answer and the user rejected/corrected it: hold
    toxicity_check: Optional[Callable[[str], bool]] = None


@dataclass
class ReviewDecision:
    action: str                                   # accept | hold
    reasons: List[str] = field(default_factory=list)


class ReviewQueue:
    def __init__(self, path: str | Path, policy: Optional[ReviewPolicy] = None):
        self.policy = policy or ReviewPolicy()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS held (event_id TEXT PRIMARY KEY, tenant TEXT, payload TEXT, reasons TEXT, state TEXT, ts REAL)")
        self._db.commit()
        self._lock = threading.Lock()
        self._rates: Dict[str, Deque[float]] = defaultdict(deque)
        self._lengths: Dict[str, List[int]] = defaultdict(list)

    def evaluate(self, ev: FeedbackEvent, *, model_confidence: Optional[float] = None, now: Optional[float] = None) -> ReviewDecision:
        p, reasons = self.policy, []
        now = time.time() if now is None else now
        if ev.user:
            q = self._rates[f"{ev.tenant}:{ev.user}"]
            q.append(now)
            while q and now - q[0] > 3600:
                q.popleft()
            if len(q) > p.max_events_per_user_per_hour:
                reasons.append(f"rate: {len(q)} events from one user in an hour (limit {p.max_events_per_user_per_hour})")
        text = ev.signal_value if isinstance(ev.signal_value, str) else ev.response
        hist = self._lengths[ev.tenant]
        if len(hist) >= p.min_history_for_outliers:
            mu, sd = statistics.fmean(hist), statistics.pstdev(hist) or 1.0
            if abs(len(text) - mu) / sd > p.max_response_chars_zscore:
                reasons.append(f"outlier length: {len(text)} chars vs typical {mu:.0f}")
        hist.append(len(text))
        if len(hist) > 5000:
            del hist[:1000]
        if p.toxicity_check is not None:
            try:
                if p.toxicity_check(text):
                    reasons.append("flagged by the toxicity check")
            except Exception as exc:                                # noqa: BLE001 - a broken checker must hold, not pass
                reasons.append(f"toxicity check failed ({type(exc).__name__}): held to be safe")
        if model_confidence is not None and model_confidence >= p.confidence_disagreement and ev.signal_type in ("reject", "correction", "preference"):
            reasons.append(f"model was {model_confidence:.0%} confident and the user disagreed")
        return ReviewDecision("hold" if reasons else "accept", reasons)

    def hold(self, ev: FeedbackEvent, reasons: List[str]) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO held VALUES(?,?,?,?,?,?)", (ev.event_id, ev.tenant, json.dumps(ev.to_dict(), default=str), json.dumps(reasons), "pending", time.time()))
            self._db.commit()

    def pending(self, tenant: Optional[str] = None) -> List[Dict[str, Any]]:
        q, args = "SELECT event_id, tenant, payload, reasons, ts FROM held WHERE state='pending'", []
        if tenant:
            q, args = q + " AND tenant=?", [tenant]
        return [{"event_id": r[0], "tenant": r[1], "event": json.loads(r[2]), "reasons": json.loads(r[3]), "held_at": r[4]} for r in self._db.execute(q + " ORDER BY ts", args)]

    def resolve(self, event_id: str, approve: bool) -> Optional[Dict[str, Any]]:
        """Approve (returns the event dict for the caller to store) or reject (returns None). A decision is final."""
        with self._lock:
            row = self._db.execute("SELECT payload, state FROM held WHERE event_id=?", (event_id,)).fetchone()
            if row is None:
                raise KeyError(event_id)
            if row[1] != "pending":
                raise ValueError(f"{event_id} was already {row[1]}")
            self._db.execute("UPDATE held SET state=? WHERE event_id=?", ("approved" if approve else "rejected", event_id))
            self._db.commit()
            return json.loads(row[0]) if approve else None

    def close(self) -> None:
        self._db.close()
