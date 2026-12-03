"""Runtime safety nets for long runs (plan WP-3.5, 3.7, 3.9): auto-batch on OOM, step-time profiler with the catalog's
runtime rules, swap watch for CPU/unified memory, and sleep inhibition.

All of it is plain Python with injectable readers (swap, clock, platform) so each behaviour is tested without needing the
failure to really happen on the machine. What cannot be tested here (a real CUDA OOM, a real macOS ``caffeinate``) is
named in the docs as NOT RUN.
"""

from __future__ import annotations

import contextlib
import ctypes
import statistics
import subprocess
import sys
import time
from collections import defaultdict, deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from infinitune.catalog import load_catalog
from infinitune.eval.planner import eval_condition

OOM_MARKERS = ("out of memory", "cuda error: out of memory", "mps backend out of memory", "cannot allocate memory", "defaultcpuallocator: can't allocate")


BOOLEAN_SIGNALS = ("oom_caught", "plateau_detected", "swap_growing", "temps_high", "micro_batch_small")


class OutOfMemoryAtMinimum(RuntimeError):
    """Even micro-batch 1 does not fit: the caller should apply a memory fix, not retry."""


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__
    if name in ("OutOfMemoryError", "OutOfMemory"):
        return True
    return isinstance(exc, RuntimeError) and any(m in str(exc).lower() for m in OOM_MARKERS)


def run_with_auto_batch(step: Callable[[int, int], Any], micro_batch: int, grad_accum: int, *, min_batch: int = 1,
                        on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None, free_memory: Optional[Callable[[], None]] = None) -> Tuple[Any, int, int, List[Dict[str, Any]]]:
    """Call ``step(micro_batch, grad_accum)``; on an out-of-memory error halve the micro-batch and double accumulation so the
    EFFECTIVE batch is unchanged, free caches, and retry. Every halving is logged. Returns (result, micro_batch, grad_accum, history)."""
    if micro_batch < 1 or grad_accum < 1:
        raise ValueError("micro_batch and grad_accum must be at least 1")
    history: List[Dict[str, Any]] = []
    effective = micro_batch * grad_accum
    while True:
        try:
            return step(micro_batch, grad_accum), micro_batch, grad_accum, history
        except BaseException as exc:                              # noqa: BLE001 - re-raised below unless it is an OOM
            if not is_oom(exc):
                raise
            if free_memory:
                free_memory()
            if micro_batch <= min_batch:
                raise OutOfMemoryAtMinimum(f"out of memory at micro-batch {micro_batch}; apply a memory fix (see the fit advisor)") from exc
            new_mb = max(min_batch, micro_batch // 2)
            new_acc = max(1, round(effective / new_mb))
            ev = {"from_micro_batch": micro_batch, "to_micro_batch": new_mb, "grad_accum": new_acc, "effective_batch": new_mb * new_acc, "error": str(exc)[:200]}
            history.append(ev)
            if on_event:
                on_event("auto_batch", ev)
            micro_batch, grad_accum = new_mb, new_acc


class StepProfiler:
    """Per-step time breakdown: ``with prof.section("forward"): ...`` then ``prof.end_step()``."""

    SECTIONS = ("data_wait", "forward", "backward", "optimizer", "eval", "checkpoint")

    def __init__(self, window: int = 50, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._cur: Dict[str, float] = defaultdict(float)
        self._steps: Deque[Dict[str, float]] = deque(maxlen=window)
        self._pad: Deque[Tuple[int, int]] = deque(maxlen=window)
        self.total: Dict[str, float] = defaultdict(float)
        self._t0 = clock()

    @contextlib.contextmanager
    def section(self, name: str):
        t = self._clock()
        try:
            yield
        finally:
            self._cur[name] += self._clock() - t

    def note_batch(self, attention_mask_sum: int, total_positions: int) -> None:
        self._pad.append((int(attention_mask_sum), int(total_positions)))

    def end_step(self) -> Dict[str, float]:
        step = dict(self._cur)
        step["step_time"] = sum(step.values())
        self._steps.append(step)
        for k, v in step.items():
            self.total[k] += v
        self._cur = defaultdict(float)
        return step

    def breakdown(self) -> Dict[str, float]:
        """Share of step time per section over the recent window."""
        tot = sum(s["step_time"] for s in self._steps)
        if tot <= 0:
            return {}
        agg: Dict[str, float] = defaultdict(float)
        for s in self._steps:
            for k, v in s.items():
                if k != "step_time":
                    agg[k] += v
        return {k: v / tot for k, v in agg.items()}

    def pad_share(self) -> Optional[float]:
        real = sum(a for a, _ in self._pad)
        pos = sum(b for _, b in self._pad)
        return 1.0 - real / pos if pos else None

    def signals(self, *, measured_peak: Optional[float] = None, usable: Optional[float] = None, micro_batch: Optional[int] = None, gpu_util: Optional[float] = None) -> Dict[str, Any]:
        n = len(self._steps)
        if not n:
            return {}
        step_time = statistics.fmean(s["step_time"] for s in self._steps)
        sig: Dict[str, Any] = {"step_time": step_time, "data_wait": statistics.fmean(s.get("data_wait", 0.0) for s in self._steps),
                               "eval_time": self.total.get("eval", 0.0), "wall_time": self._clock() - self._t0, "pad_share": self.pad_share(),
                               "gpu_util": gpu_util, "measured_peak": measured_peak, "usable": usable, "micro_batch_small": bool(micro_batch is not None and micro_batch <= 4)}
        return {k: v for k, v in sig.items() if v is not None}


def runtime_findings(signals: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Evaluate the catalog's ``runtime_checks`` (thresholds live in advisor_rules.yaml, not here) over measured signals."""
    out = []
    signals = {**{k: False for k in BOOLEAN_SIGNALS}, **signals}      # a bare name that is not measured must read as False, never as a truthy string
    for r in load_catalog("advisor_rules").get("runtime_checks", []):
        expr = r.get("when", "")
        try:
            fired = eval_condition(expr, signals)
        except (TypeError, ValueError, KeyError, SyntaxError):
            continue                                              # a signal this run cannot measure: skip, never guess
        if fired:
            out.append({"id": r["id"], "kind": r.get("kind", "config"), "fixes": r.get("fixes", []), "action": r.get("action")})
    return out


class SwapWatch:
    """On CPU and Apple unified memory, running out of memory usually means swapping, not an exception: step time jumps
    and the run quietly crawls. Fire when swap grows steadily AND step time exceeds ``slowdown`` x its early median."""

    def __init__(self, swap_reader: Optional[Callable[[], float]] = None, *, slowdown: float = 3.0, min_growth_bytes: float = 256e6, warmup: int = 5, window: int = 8):
        if swap_reader is None:
            def swap_reader() -> float:
                import psutil
                return float(psutil.swap_memory().used)
        self._read = swap_reader
        self.slowdown, self.min_growth, self.warmup = slowdown, min_growth_bytes, warmup
        self._times: List[float] = []
        self._swap: Deque[float] = deque(maxlen=window)

    def check(self, step_time: float) -> Optional[Dict[str, Any]]:
        self._times.append(step_time)
        self._swap.append(self._read())
        if len(self._times) <= self.warmup or len(self._swap) < 3:
            return None
        base = statistics.median(self._times[: self.warmup])
        growing = all(b >= a for a, b in zip(self._swap, list(self._swap)[1:])) and (self._swap[-1] - self._swap[0]) >= self.min_growth
        if growing and base > 0 and step_time > self.slowdown * base:
            return {"id": "swapping", "action": "pause_and_offer_memory_fixes", "step_time": step_time, "baseline": base,
                    "swap_growth_gb": round((self._swap[-1] - self._swap[0]) / 1e9, 2)}
        return None


def throughput_drop(history: List[float], recent: int = 10, threshold: float = 0.25) -> Optional[float]:
    """Fractional drop of recent tokens/s vs the early median; a drop above ``threshold`` with high temperatures is thermal throttling."""
    if len(history) < 2 * recent:
        return None
    early = statistics.median(history[:recent])
    now = statistics.median(history[-recent:])
    drop = 1.0 - now / early if early > 0 else 0.0
    return drop if drop > threshold else None


# ------------------------------------------------------------------ keep the machine awake

class SleepInhibitor:
    """Context manager that stops the OS sleeping during a run. Windows: SetThreadExecutionState; macOS: caffeinate -i -w <pid>;
    Linux: systemd-inhibit when present. Failure to inhibit is reported (``active`` False, ``reason``), never raised."""

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def __init__(self, platform: Optional[str] = None, popen: Callable[..., Any] = subprocess.Popen):
        self.platform = platform or sys.platform
        self._popen = popen
        self._proc: Any = None
        self.active = False
        self.reason = ""

    def __enter__(self) -> "SleepInhibitor":
        try:
            if self.platform.startswith("win"):
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)       # type: ignore[attr-defined]
                self.active = True
            elif self.platform == "darwin":
                import os
                self._proc = self._popen(["caffeinate", "-i", "-w", str(os.getpid())])
                self.active = True
            elif self.platform.startswith("linux"):
                import os
                self._proc = self._popen(["systemd-inhibit", "--what=sleep:idle", "--who=InfiniTune", "--why=training run", "tail", "--pid", str(os.getpid()), "-f", "/dev/null"])
                self.active = True
            else:
                self.reason = f"no sleep inhibitor for {self.platform}"
        except (OSError, AttributeError, ValueError) as exc:
            self.reason = f"could not inhibit sleep: {type(exc).__name__}: {exc}"
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            if self.platform.startswith("win") and self.active:
                ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)      # type: ignore[attr-defined]
            if self._proc is not None:
                self._proc.terminate()
        except Exception:                                                           # noqa: BLE001
            pass
        self.active = False
