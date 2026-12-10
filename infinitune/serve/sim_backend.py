"""A SIMULATED serving engine for testing the load test, the capacity estimator and the serving API on a CPU. It never runs a model.

``SimulatedEngine`` imitates a continuous-batching GPU engine (the way vLLM and TensorRT-LLM schedule work) with a simple cost model:

* at most ``max_num_seqs`` sequences run at once; the rest wait in a FIFO queue,
* a newly admitted sequence costs ``prefill_s_per_token * prompt_tokens`` of engine time before it produces its first token,
* every decode step produces one token for every running sequence and takes ``decode_base_s + decode_per_seq_s * running`` seconds.

One engine thread owns the clock, so prefills stall decoding exactly as they do on a single GPU without chunked prefill. Times are real
wall-clock sleeps, so an HTTP load test against it sees real queueing, real time-to-first-token and real saturation.

What it is for: proving that the load generator, the SLO search, the API's admission control and the capacity estimator's calibration
behave correctly on a system whose capacity is known in advance. Its numbers describe the cost model you gave it, NOT any hardware, and
must never be reported as a measurement of a model or a GPU. ``SimBackend.health()`` and every result say ``simulated: true``.
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

from infinitune.serve.backend import GenRequest, GenResult, ServingBackend


@dataclass(frozen=True)
class SimParams:
    max_num_seqs: int = 16
    prefill_s_per_token: float = 0.00005        # 50 us per prompt token
    decode_base_s: float = 0.004               # fixed cost of a decode step (weights read once per step)
    decode_per_seq_s: float = 0.0004           # extra cost per running sequence (its KV cache read)
    tokens_per_word: float = 1.3               # prompt length model: words x this

    def step_seconds(self, running: int) -> float:
        return self.decode_base_s + self.decode_per_seq_s * max(0, running)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class _Seq:
    __slots__ = ("req", "prompt_tokens", "remaining", "produced", "out", "fut", "t_submit", "t_first", "adapter")

    def __init__(self, req: GenRequest, prompt_tokens: int, fut: Optional[Future], out: Optional["queue.Queue"]):
        self.req, self.prompt_tokens, self.remaining, self.produced = req, prompt_tokens, max(1, int(req.max_new_tokens)), 0
        self.fut, self.out, self.t_submit, self.t_first, self.adapter = fut, out, time.perf_counter(), None, req.adapter


class SimulatedEngine:
    """The scheduler thread. ``submit`` returns a Future of a ``GenResult``; ``submit_stream`` returns a queue of text pieces ending in ``None``."""

    def __init__(self, params: SimParams = SimParams()):
        self.p = params
        self._waiting: "queue.Queue[_Seq]" = queue.Queue()
        self._running: List[_Seq] = []
        self._stop = threading.Event()
        self._wake = threading.Event()
        self.steps = 0
        self.max_running_seen = 0
        self._t = threading.Thread(target=self._loop, name="sim-engine", daemon=True)
        self._t.start()

    def prompt_tokens(self, req: GenRequest) -> int:
        text = req.prompt if req.prompt is not None else " ".join(m.get("content", "") for m in (req.messages or []))
        return max(1, int(round(len((text or "").split()) * self.p.tokens_per_word)))

    def submit(self, req: GenRequest) -> "Future[GenResult]":
        fut: Future = Future()
        self._waiting.put(_Seq(req, self.prompt_tokens(req), fut, None))
        self._wake.set()
        return fut

    def submit_stream(self, req: GenRequest) -> "queue.Queue":
        q: "queue.Queue" = queue.Queue()
        self._waiting.put(_Seq(req, self.prompt_tokens(req), None, q))
        self._wake.set()
        return q

    def _admit(self) -> float:
        """Admit waiting sequences up to the limit; returns the prefill time they cost."""
        cost = 0.0
        while len(self._running) < self.p.max_num_seqs:
            try:
                s = self._waiting.get_nowait()
            except queue.Empty:
                break
            cost += self.p.prefill_s_per_token * s.prompt_tokens
            self._running.append(s)
        return cost

    def _loop(self) -> None:
        while not self._stop.is_set():
            prefill = self._admit()
            if not self._running:
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            n = len(self._running)
            self.max_running_seen = max(self.max_running_seen, n)
            time.sleep(prefill + self.p.step_seconds(n))
            self.steps += 1
            now = time.perf_counter()
            done: List[_Seq] = []
            for s in self._running:
                s.produced += 1
                s.remaining -= 1
                if s.t_first is None:
                    s.t_first = now
                if s.out is not None:
                    s.out.put(f" tok{s.produced}")
                if s.remaining <= 0:
                    done.append(s)
            for s in done:
                self._running.remove(s)
                if s.out is not None:
                    s.out.put(None)
                if s.fut is not None and not s.fut.done():
                    s.fut.set_result(GenResult(text="".join(f" tok{i}" for i in range(1, s.produced + 1)), prompt_tokens=s.prompt_tokens,
                                               completion_tokens=s.produced, finish_reason="length", adapter=s.adapter,
                                               ttft_seconds=(s.t_first - s.t_submit) if s.t_first else None))

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._t.join(timeout=5)
        while True:                                                  # fail whatever is still queued or running, so no caller waits forever
            try:
                s = self._waiting.get_nowait()
            except queue.Empty:
                break
            self._running.append(s)
        for s in self._running:
            if s.fut is not None and not s.fut.done():
                s.fut.set_exception(RuntimeError("engine stopped"))
            if s.out is not None:
                s.out.put(None)
        self._running.clear()


class SimBackend(ServingBackend):
    """``ServingBackend`` over a ``SimulatedEngine``. ``continuous_batching = True`` tells the API to hand each request straight to the engine
    (the engine schedules; a micro-batcher in front of it would only add head-of-line blocking)."""

    name = "simulated"
    continuous_batching = True

    def __init__(self, params: SimParams = SimParams(), adapters: Optional[List[str]] = None):
        self.params = params
        self.engine = SimulatedEngine(params)
        self._versions: List[str] = list(adapters or [])

    def apply_adapter(self, version: str, uri: str, digest: Optional[str] = None, **_: Any) -> None:
        if version not in self._versions:
            self._versions.append(version)

    def versions(self) -> List[str]:
        return list(self._versions)

    def _check(self, req: GenRequest) -> None:
        if req.adapter not in (None, "promoted", "base") and req.adapter not in self._versions:
            raise KeyError(req.adapter)

    def submit_one(self, req: GenRequest) -> "Future[GenResult]":
        self._check(req)
        return self.engine.submit(req)

    def generate_batch(self, requests: List[GenRequest]) -> List[GenResult]:
        for r in requests:
            self._check(r)
        futs = [self.engine.submit(r) for r in requests]
        return [f.result() for f in futs]

    def stream(self, request: GenRequest) -> Iterator[str]:
        self._check(request)
        q = self.engine.submit_stream(request)
        while True:
            piece = q.get()
            if piece is None:
                return
            yield piece

    def health(self) -> Dict[str, Any]:
        return {"ok": True, "backend": self.name, "simulated": True, "params": self.params.to_dict(), "adapters": self.versions()}

    def close(self) -> None:
        self.engine.close()
