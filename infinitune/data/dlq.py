"""Dead-letter queue shared by file sources, normalization and the stream validator."""

from __future__ import annotations

import json
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

MAX_RAW_CHARS = 500


class TooManyBadRows(RuntimeError):
    """More rows failed than the configured threshold. The run must stop and ask the user."""

    def __init__(self, message: str, report: Dict[str, Any]):
        super().__init__(message)
        self.report = report


@dataclass
class RowError:
    index: int
    reason: str
    detail: str = ""
    source: str = ""
    raw: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "reason": self.reason, "detail": self.detail, "source": self.source,
                "raw": self.raw}


@dataclass
class DeadLetterQueue:
    """Collects rejected rows. Thread-safe; optionally mirrors to a JSONL file as it fills."""

    path: Optional[Path] = None
    max_kept: int = 10_000
    errors: List[RowError] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    total_seen: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def seen(self, n: int = 1) -> None:
        with self._lock:
            self.total_seen += n

    def add(self, index: int, reason: str, detail: str = "", source: str = "", raw: Any = "") -> None:
        text = raw if isinstance(raw, str) else _safe_repr(raw)
        err = RowError(index, reason, detail[:300], source, text[:MAX_RAW_CHARS])
        with self._lock:
            self.counts[reason] += 1
            if len(self.errors) < self.max_kept:
                self.errors.append(err)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(err.to_dict(), ensure_ascii=False) + "\n")

    @property
    def total_rejected(self) -> int:
        return sum(self.counts.values())

    @property
    def rejection_rate(self) -> float:
        return self.total_rejected / self.total_seen if self.total_seen else 0.0

    def check(self, max_rate: float = 0.02, min_rows: int = 50) -> None:
        """Raise ``TooManyBadRows`` above ``max_rate``. Below ``min_rows`` seen a rate is not meaningful, so
        any single bad row never aborts a tiny file, but the report still lists it."""
        if self.total_seen >= min_rows and self.rejection_rate > max_rate:
            raise TooManyBadRows(
                f"{self.total_rejected} of {self.total_seen} rows ({self.rejection_rate:.1%}) were rejected, "
                f"above the {max_rate:.0%} limit. Top reasons: {dict(self.counts.most_common(3))}",
                self.report())

    def report(self) -> Dict[str, Any]:
        return {"seen": self.total_seen, "rejected": self.total_rejected,
                "rejection_rate": round(self.rejection_rate, 4), "by_reason": dict(self.counts),
                "examples": [e.to_dict() for e in self.errors[:20]]}


def _safe_repr(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        return repr(obj)
