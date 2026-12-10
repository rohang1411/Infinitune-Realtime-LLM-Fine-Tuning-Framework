"""Admission control and dispatch for engines that schedule their own batches (vLLM, TensorRT-LLM, llama.cpp, the simulated engine).

``MicroBatcher`` suits an engine that runs one ``generate`` call per batch (the PEFT reference engine): it waits a few milliseconds, builds a
batch and runs it to completion before taking the next. In front of a continuous-batching engine that is harmful: the engine could start a new
request at its next decode step, but the batcher holds it until the slowest request of the current batch finishes (head-of-line blocking),
so throughput through the API is capped at ``max_batch`` requests in flight. ``DirectDispatcher`` hands every request to the engine at once
and only limits how many are in flight; past the limit the API answers 429, the same back-pressure contract as the batcher's full queue.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict

from infinitune.serve.backend import GenRequest, GenResult, ServingBackend
from infinitune.serve.batcher import QueueFull


class InflightLimiter:
    """A non-blocking counter: ``try_acquire`` fails at the limit instead of waiting (a server must shed load, not queue it without bound)."""

    def __init__(self, limit: int):
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self.limit, self._n, self.peak, self.rejected = limit, 0, 0, 0
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            if self._n >= self.limit:
                self.rejected += 1
                return False
            self._n += 1
            self.peak = max(self.peak, self._n)
            return True

    def release(self) -> None:
        with self._lock:
            self._n = max(0, self._n - 1)

    @property
    def inflight(self) -> int:
        with self._lock:
            return self._n


class DirectDispatcher:
    """Same interface as ``MicroBatcher`` (``submit`` -> Future, ``stats``, ``close``) for continuous-batching engines."""

    def __init__(self, backend: ServingBackend, *, max_inflight: int = 256):
        self.backend = backend
        self.limiter = InflightLimiter(max_inflight)
        self._pool = None if hasattr(backend, "submit_one") else ThreadPoolExecutor(max_workers=max_inflight, thread_name_prefix="dispatch")
        self.submitted = 0
        self._closed = False

    def submit(self, req: GenRequest) -> "Future[GenResult]":
        if self._closed:
            raise RuntimeError("dispatcher is closed")
        if not self.limiter.try_acquire():
            raise QueueFull("server is at capacity; retry shortly")
        req.enqueued_at = time.perf_counter()
        try:
            if self._pool is None:
                fut = self.backend.submit_one(req)                       # type: ignore[attr-defined]
            else:
                fut = self._pool.submit(lambda: self.backend.generate_batch([req])[0])
        except BaseException:
            self.limiter.release()                                      # e.g. an unknown adapter: refused before it reached the engine
            raise
        self.submitted += 1
        fut.add_done_callback(lambda _f: self.limiter.release())
        return fut

    def stats(self) -> Dict[str, Any]:
        return {"mode": "direct", "submitted": self.submitted, "inflight": self.limiter.inflight, "max_inflight": self.limiter.limit,
                "peak_inflight": self.limiter.peak, "rejected": self.limiter.rejected}

    def close(self, timeout: float = 10.0) -> None:
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=False)
