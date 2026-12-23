"""Test 9: serving under load while adapters change. Open-loop fixed-QPS load against an engine that loads LoRA adapters at run time
(vLLM with ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=True``), run twice at the same rate and length:

  * ``steady``    every request asks for one adapter that stays loaded;
  * ``swapping``  every ``swap_every_s`` seconds a new adapter version is loaded (``load(name, path)``), traffic moves to it as soon as the load
                  returns, and versions older than the newest ``keep_loaded`` are unloaded. Each load and unload is timed.

A request counts as "during a swap" when it was scheduled between the start of a load (or unload) and ``grace_s`` after it returned. Latencies are
measured from the scheduled time, as in ``serve/loadtest.py`` (coordinated-omission safe).

Rules, declared before any run (reported as met or not, never adjusted):
  S1 no request fails in the swapping run (HTTP errors, connection errors, timeouts and 429s all count);
  S2 p95 end-to-end latency of requests during swaps is at most 1.10 x the steady run's p95;
  S3 every load and unload call succeeds, and at least ``min_swaps`` loads happen;
  S4 every answer that names its model names a version that was loaded when the request was sent (no answer from an unloaded version).

What it can support: "on <GPU>, <engine> served <QPS> req/s with 0 failed requests while swapping a rank-<r> adapter every <s> s; p95 during
swaps was <x> ms against <y> ms steady". One model, one adapter size, one GPU, one prompt mix. Nothing is run by importing this module.
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infinitune.serve.loadtest import LoadSpec, RequestRecord, _run_level_async, pct, summarize

SWAP_STUDY_VERSION = 1
RULES = {"S1": "no request fails in the swapping run", "S2": "p95 latency during swaps <= 1.10 x steady p95",
         "S3": "every load/unload succeeds and at least min_swaps loads happen", "S4": "no answer names a version that was not loaded when the request was sent"}
P95_RATIO_LIMIT = 1.10


@dataclass(frozen=True)
class SwapSpec:
    swap_every_s: float = 10.0
    keep_loaded: int = 2
    grace_s: float = 1.0
    min_swaps: int = 10
    first_swap_s: Optional[float] = None       # default: the end of the warm-up

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SwapEvent:
    kind: str                                  # load | unload
    version: str
    start: float
    end: float = math.nan
    ok: bool = False
    error: Optional[str] = None


def swap_windows(events: Sequence[SwapEvent], grace_s: float) -> List[Tuple[float, float]]:
    return [(e.start, (e.end if not math.isnan(e.end) else e.start) + grace_s) for e in events]


def in_windows(t: float, windows: Sequence[Tuple[float, float]]) -> bool:
    return any(a <= t <= b for a, b in windows)


def _lat_ms(recs: Sequence[RequestRecord]) -> List[float]:
    return [(r.done - r.scheduled) * 1000 for r in recs if r.outcome == "ok"]


def _version_ok(r: RequestRecord, events: Sequence[SwapEvent], initial: str) -> bool:
    """True when the answer names no model, or names a version that was loaded (load returned, no unload started) at the send time."""
    name = r.served_model
    if not name or math.isnan(r.sent):
        return True
    if name == initial and not any(e.kind == "unload" and e.version == initial and e.start <= r.sent for e in events):
        return True
    loaded = any(e.kind == "load" and e.version == name and e.ok and e.end <= r.sent for e in events)
    unloaded = any(e.kind == "unload" and e.version == name and e.start <= r.sent for e in events)
    return loaded and not unloaded


def analyse(steady: Sequence[RequestRecord], swapping: Sequence[RequestRecord], events: Sequence[SwapEvent], spec: LoadSpec, swap: SwapSpec,
            initial: str) -> Dict[str, Any]:
    m = [r for r in swapping if r.scheduled >= spec.warmup_s]
    win = swap_windows(events, swap.grace_s)
    during = [r for r in m if in_windows(r.scheduled, win)]
    outside = [r for r in m if not in_windows(r.scheduled, win)]
    steady_p95 = pct(_lat_ms([r for r in steady if r.scheduled >= spec.warmup_s]), .95)
    during_p95, outside_p95 = pct(_lat_ms(during), .95), pct(_lat_ms(outside), .95)
    failed = [r for r in m if r.outcome != "ok"]
    loads = [e for e in events if e.kind == "load"]
    load_ms = [(e.end - e.start) * 1000 for e in loads if e.ok]
    unload_ms = [(e.end - e.start) * 1000 for e in events if e.kind == "unload" and e.ok]
    wrong_version = [r for r in m if not _version_ok(r, events, initial)]
    ratio = (during_p95 / steady_p95) if (during_p95 is not None and steady_p95) else None
    rules = {
        "S1": {"met": not failed, "value": len(failed), "detail": sorted({r.error or r.outcome for r in failed})[:3]},
        "S2": {"met": ratio is not None and ratio <= P95_RATIO_LIMIT, "value": None if ratio is None else round(ratio, 3),
               "detail": "no request was scheduled during a swap" if not during else None},
        "S3": {"met": all(e.ok for e in events) and sum(e.ok for e in loads) >= swap.min_swaps, "value": sum(e.ok for e in loads),
               "detail": [f"{e.kind} {e.version}: {e.error}" for e in events if not e.ok][:3]},
        "S4": {"met": not wrong_version, "value": len(wrong_version), "detail": sorted({r.served_model for r in wrong_version})[:3]},
    }
    return {
        "requests": {"steady": len([r for r in steady if r.scheduled >= spec.warmup_s]), "swapping": len(m), "during_swaps": len(during), "outside_swaps": len(outside)},
        "latency_p95_ms": {"steady": _round(steady_p95), "during_swaps": _round(during_p95), "outside_swaps": _round(outside_p95)},
        "latency_p50_ms": {"steady": _round(pct(_lat_ms(steady), .5)), "during_swaps": _round(pct(_lat_ms(during), .5))},
        "p95_ratio_during_vs_steady": None if ratio is None else round(ratio, 3),
        "failed_requests": len(failed),
        "load_ms": {"n": len(load_ms), "p50": _round(pct(load_ms, .5)), "p95": _round(pct(load_ms, .95)), "max": _round(max(load_ms) if load_ms else None)},
        "unload_ms": {"n": len(unload_ms), "p50": _round(pct(unload_ms, .5)), "max": _round(max(unload_ms) if unload_ms else None)},
        "rules": rules, "passed": all(v["met"] for v in rules.values()),
    }


def _round(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x, 2)


def run_swap_study(spec: LoadSpec, *, adapters: Sequence[Tuple[str, str]], load: Callable[[str, str], None], unload: Callable[[str], None],
                   swap: SwapSpec = SwapSpec(), transport=None, keep_records: bool = False, cooldown_s: float = 2.0,
                   log: Callable[[str], None] = print) -> Dict[str, Any]:
    """``adapters``: [(name, path)], the first is loaded before both runs and serves the steady run; the rest are loaded in turn while swapping
    (cycling if the run outlasts the list; a re-load gets a new name ``<name>-r<k>`` so every load is a real load)."""
    if len(adapters) < 2:
        raise ValueError("the swap study needs at least two adapters")
    first_name, first_path = adapters[0]
    load(first_name, first_path)
    log(f"[swap] steady run: {spec.qps} req/s for {spec.duration_s:.0f}s on {first_name}")
    steady = asyncio.run(_run_level_async(replace(spec, model=first_name), transport))
    if cooldown_s:
        time.sleep(cooldown_s)

    events: List[SwapEvent] = []
    state = {"current": first_name, "loaded": [first_name]}
    first_at = swap.first_swap_s if swap.first_swap_s is not None else spec.warmup_s

    async def swapper(t0: float, clock: Callable[[], float]) -> None:
        k, i = 0, 1
        t_next = first_at
        while t_next < spec.duration_s:
            delay = t_next - (clock() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            name, path = adapters[i]
            rnd = k // (len(adapters) - 1)
            version = name if rnd == 0 else f"{name}-r{rnd}"
            ev = SwapEvent("load", version, clock() - t0)
            events.append(ev)
            try:
                await asyncio.to_thread(load, version, path)
                ev.ok = True
            except Exception as exc:                          # noqa: BLE001 - recorded; S3 fails
                ev.error = f"{type(exc).__name__}: {exc}"[:200]
            ev.end = clock() - t0
            if ev.ok:
                state["current"] = version
                state["loaded"].append(version)
                while len(state["loaded"]) > max(1, swap.keep_loaded):
                    old = state["loaded"].pop(0)
                    uev = SwapEvent("unload", old, clock() - t0)
                    events.append(uev)
                    try:
                        await asyncio.to_thread(unload, old)
                        uev.ok = True
                    except Exception as exc:                  # noqa: BLE001
                        uev.error = f"{type(exc).__name__}: {exc}"[:200]
                    uev.end = clock() - t0
            k += 1
            i = 1 + (k % (len(adapters) - 1))
            t_next += swap.swap_every_s

    log(f"[swap] swapping run: same rate, a new adapter every {swap.swap_every_s:.0f}s, keep {swap.keep_loaded} loaded")
    swapping = asyncio.run(_run_level_async(spec, transport, model_fn=lambda: state["current"], side_task=swapper))
    res = {"version": SWAP_STUDY_VERSION, "spec": spec.to_dict(), "swap": swap.to_dict(), "rules_text": RULES,
           "steady_summary": summarize(steady, replace(spec, model=first_name)), "swapping_summary": summarize(swapping, spec),
           "analysis": analyse(steady, swapping, events, spec, swap, first_name), "events": [asdict(e) for e in events]}
    if keep_records:
        res["records"] = {"steady": [asdict(r) for r in steady], "swapping": [asdict(r) for r in swapping]}
    a = res["analysis"]
    log(f"[swap] p95 steady {a['latency_p95_ms']['steady']} ms, during swaps {a['latency_p95_ms']['during_swaps']} ms; failed {a['failed_requests']}; "
        f"loads {a['load_ms']['n']} (p50 {a['load_ms']['p50']} ms); passed={a['passed']}")
    return res


def render_markdown(res: Dict[str, Any]) -> str:
    a = res["analysis"]
    lines = ["### Serving under adapter swaps", "",
             f"{res['spec']['qps']} req/s, {res['spec']['duration_s']} s per run, a new adapter every {res['swap']['swap_every_s']} s "
             f"(keep {res['swap']['keep_loaded']} loaded). Requests during a swap: {a['requests']['during_swaps']} of {a['requests']['swapping']}.", "",
             "| | steady | during swaps | outside swaps |", "|---|---|---|---|",
             f"| p95 latency (ms) | {a['latency_p95_ms']['steady']} | {a['latency_p95_ms']['during_swaps']} | {a['latency_p95_ms']['outside_swaps']} |",
             "", f"Adapter load: n={a['load_ms']['n']}, p50 {a['load_ms']['p50']} ms, p95 {a['load_ms']['p95']} ms, max {a['load_ms']['max']} ms. "
             f"Failed requests while swapping: {a['failed_requests']}.", "", "| Rule | Met | Value |", "|---|---|---|"]
    lines += [f"| {k} {res['rules_text'][k]} | {'yes' if v['met'] else 'NO'} | {v['value']} |" for k, v in a["rules"].items()]
    return "\n".join(lines) + "\n"
