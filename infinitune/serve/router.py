"""Which adapter version answers a request: the promoted one, an explicit one, a canary share, with optional shadow mirroring."""

from __future__ import annotations

import hashlib
import threading
from typing import Any, Callable, Dict, Optional


class AdapterRouter:
    def __init__(self, promoted: str, *, candidate: Optional[str] = None, canary_pct: float = 0.0, shadow: bool = False):
        if not 0.0 <= canary_pct <= 100.0:
            raise ValueError("canary_pct must be between 0 and 100")
        if canary_pct > 0 and not candidate:
            raise ValueError("a canary needs a candidate version")
        self.promoted, self.candidate, self.canary_pct, self.shadow = promoted, candidate, canary_pct, shadow
        self.shadow_errors = 0
        self.shadow_calls = 0
        self._lock = threading.Lock()

    @staticmethod
    def bucket(key: str) -> float:
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2 ** 64 * 100.0

    def choose(self, request_key: str, explicit: Optional[str] = None, known: Optional[set] = None) -> str:
        """Explicit version wins (if loaded). Otherwise the same key always lands on the same side, so a user does not flip between models."""
        if explicit:
            if known is not None and explicit not in known:
                raise KeyError(f"unknown adapter version {explicit!r}")
            return explicit
        if self.candidate and not self.shadow and self.bucket(request_key) < self.canary_pct:
            return self.candidate
        return self.promoted

    def mirror(self, run_candidate: Callable[[], Any]) -> None:
        """Shadow mode: run the candidate on a copy of the request, discard its output, count failures. Never raises into the caller."""
        if not (self.shadow and self.candidate):
            return
        with self._lock:
            self.shadow_calls += 1
        try:
            run_candidate()
        except Exception:                                    # noqa: BLE001
            with self._lock:
                self.shadow_errors += 1
