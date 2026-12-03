"""Micro-batching: collect requests for a few milliseconds, run one ``generate_batch``, route results back.

A single worker thread owns the backend, so backends need not be thread-safe. A backend exception fails only the requests in
that batch (each future gets the error); the worker keeps running. ``close`` drains what is queued and then stops.
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from typing import Any, Dict, List, Optional, Tuple

from infinitune.serve.backend import GenRequest, GenResult, ServingBackend


class QueueFull(RuntimeError):
    pass


class MicroBatcher:
    def __init__(self, backend: ServingBackend, *, max_batch: int = 8, batch_window_ms: float = 8.0, max_queue: int = 256):
        self.backend, self.max_batch, self.window = backend, max_batch, batch_window_ms / 1000.0
        self._q: "queue.Queue[Optional[Tuple[GenRequest, Future]]]" = queue.Queue(maxsize=max_queue)
        self._closed = False
        self.batch_sizes: List[int] = []
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, name="micro-batcher", daemon=True)
        self._worker.start()

    def submit(self, req: GenRequest) -> "Future[GenResult]":
        if self._closed:
            raise RuntimeError("batcher is closed")
        fut: Future = Future()
        req.enqueued_at = time.perf_counter()
        try:
            self._q.put_nowait((req, fut))
        except queue.Full:
            raise QueueFull("server is at capacity; retry shortly") from None
        return fut

    def _collect(self) -> Optional[List[Tuple[GenRequest, Future]]]:
        first = self._q.get()
        if first is None:
            return None
        batch = [first]
        deadline = time.perf_counter() + self.window
        while len(batch) < self.max_batch:
            left = deadline - time.perf_counter()
            if left <= 0:
                break
            try:
                item = self._q.get(timeout=left)
            except queue.Empty:
                break
            if item is None:
                self._q.put(None)                    # keep the stop signal for the next loop after this batch runs
                break
            batch.append(item)
        return batch

    def _run(self) -> None:
        while True:
            batch = self._collect()
            if batch is None:
                return
            started = time.perf_counter()
            with self._lock:
                self.batch_sizes.append(len(batch))
            try:
                results = self.backend.generate_batch([r for r, _ in batch])
                if len(results) != len(batch):
                    raise RuntimeError(f"backend returned {len(results)} results for {len(batch)} requests")
                for (req, fut), res in zip(batch, results):
                    res.queue_seconds = started - req.enqueued_at
                    fut.set_result(res)
            except BaseException as exc:             # noqa: BLE001 - a failing batch must not kill the worker
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)

    def close(self, timeout: float = 10.0) -> None:
        self._closed = True
        self._q.put(None)
        self._worker.join(timeout)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            sizes = list(self.batch_sizes)
        return {"batches": len(sizes), "mean_batch": (sum(sizes) / len(sizes)) if sizes else 0.0, "max_batch_seen": max(sizes) if sizes else 0, "queued": self._q.qsize()}
