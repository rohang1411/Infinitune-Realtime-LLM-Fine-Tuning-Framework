"""Latency and throughput metrics with a Prometheus text exposition. Percentiles are computed from a bounded reservoir."""

from __future__ import annotations

import math
import threading
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional


_QUANTILE = {"p50": "0.5", "p95": "0.95", "p99": "0.99"}


def _pct(vals: List[float], q: float) -> float:
    """Nearest-rank percentile (the smallest value with at least q of the sample at or below it)."""
    s = sorted(vals)
    return s[max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))] if s else 0.0


class Metrics:
    def __init__(self, window: int = 2000):
        self._lock = threading.Lock()
        self.requests: Dict[str, int] = defaultdict(int)
        self.errors: Dict[str, int] = defaultdict(int)
        self.tokens: Dict[str, int] = defaultdict(int)
        self.rejected: Dict[str, int] = defaultdict(int)          # 429s: refused at admission (not counted as requests or errors)
        self.lat: Dict[str, Dict[str, Deque[float]]] = defaultdict(lambda: {"queue": deque(maxlen=window), "ttft": deque(maxlen=window), "total": deque(maxlen=window)})

    def observe(self, adapter: str, *, queue: float, total: float, tokens: int, ttft: Optional[float] = None, error: bool = False) -> None:
        with self._lock:
            self.requests[adapter] += 1
            if error:
                self.errors[adapter] += 1
                return
            self.tokens[adapter] += tokens
            self.lat[adapter]["queue"].append(queue)
            self.lat[adapter]["total"].append(total)
            if ttft is not None:
                self.lat[adapter]["ttft"].append(ttft)

    def reject(self, adapter: str) -> None:
        with self._lock:
            self.rejected[adapter] += 1

    def snapshot(self) -> Dict[str, Dict[str, float]]:
        with self._lock:
            out = {}
            for a in sorted(set(self.requests) | set(self.rejected)):
                d = {k: list(v) for k, v in self.lat[a].items()}
                out[a] = {"requests": self.requests[a], "errors": self.errors[a], "tokens": self.tokens[a], "rejected": self.rejected[a],
                          **{f"{k}_p50": _pct(v, .5) for k, v in d.items()}, **{f"{k}_p95": _pct(v, .95) for k, v in d.items()},
                          **{f"{k}_p99": _pct(v, .99) for k, v in d.items()}}
            return out

    def prometheus(self) -> str:
        lines = ["# TYPE infinitune_requests_total counter", "# TYPE infinitune_errors_total counter", "# TYPE infinitune_generated_tokens_total counter",
                 "# TYPE infinitune_rejected_total counter", "# TYPE infinitune_latency_seconds summary"]
        for a, s in self.snapshot().items():
            lab = f'adapter="{a.replace(chr(34), "")}"'
            lines += [f"infinitune_requests_total{{{lab}}} {s['requests']}", f"infinitune_errors_total{{{lab}}} {s['errors']}", f"infinitune_generated_tokens_total{{{lab}}} {s['tokens']}",
                      f"infinitune_rejected_total{{{lab}}} {s['rejected']}"]
            for kind in ("queue", "ttft", "total"):
                for q in ("p50", "p95", "p99"):
                    lines.append(f'infinitune_latency_seconds{{{lab},kind="{kind}",quantile="{_QUANTILE[q]}"}} {s[f"{kind}_{q}"]:.6f}')
        return "\n".join(lines) + "\n"
