"""Open-loop, fixed-QPS load test for any OpenAI-compatible completions server (``infinitune serve``, vLLM, llama.cpp, trtllm-serve).

Why open loop: a closed-loop tester (N clients, each waiting for its answer before sending the next) slows down when the server slows down, so
it never sees the queue a real user population builds up ("coordinated omission"). Here requests are sent on a fixed schedule (Poisson or
evenly spaced arrivals at the target rate) whether or not earlier ones have finished, and every latency is measured from the moment the
request was SCHEDULED, so time a request spent waiting because the load generator itself fell behind is counted, and the generator's own lag
is reported (a level where the generator lagged is marked inconclusive rather than passed).

Per load level it reports offered and achieved requests/s, end-to-end latency p50/p95/p99, time to first token p50/p95/p99 (streaming only:
the first SSE chunk that carries text), generated tokens/s, and the share of requests that were rejected with 429, failed, or timed out.
``sweep`` runs ascending levels, stops after the first level that misses the SLO, then bisects between the last passing and the first failing
level; the highest passing level is the maximum sustainable QPS at that SLO (divided by the GPU count for a per-GPU figure).

Everything here is measurement plumbing. It is tested against the SIMULATED engine (``serve/sim_backend.py``); numbers from that engine
describe its cost model, not hardware. Real numbers come only from a run against a real engine, recorded with its environment.
"""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import random
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence

LOADTEST_VERSION = 1


@dataclass(frozen=True)
class LoadSpec:
    url: str                                  # server base URL, e.g. http://127.0.0.1:8000
    prompts: Sequence[str]
    model: str = "promoted"
    qps: float = 1.0
    duration_s: float = 30.0                  # schedule length; requests still in flight at the end are waited for (up to timeout_s)
    warmup_s: float = 3.0                     # requests scheduled before this are sent but not counted
    max_tokens: int = 64
    stream: bool = True                       # streaming is needed for time to first token
    ignore_eos: bool = True                   # fixed output length, so engines are compared on the same work (vLLM and llama.cpp honour it)
    arrival: str = "poisson"                  # poisson | uniform
    seed: int = 0
    timeout_s: float = 60.0
    api_key: Optional[str] = None
    chat: bool = False                        # /v1/chat/completions instead of /v1/completions
    min_requests: int = 0                     # a level lasts long enough to measure about this many requests (a p95 of 9 requests is just the slowest one)
    max_lag_ms: float = 50.0                  # p99 client send lag above this makes a level inconclusive

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["prompts"] = {"n": len(self.prompts), "mean_words": round(sum(len(p.split()) for p in self.prompts) / max(1, len(self.prompts)), 1)}
        d.pop("api_key", None)
        return d


@dataclass(frozen=True)
class SLO:
    p95_latency_ms: float = 2000.0
    max_error_rate: float = 0.01              # 429s, HTTP errors, connection errors and timeouts together
    p95_ttft_ms: Optional[float] = None       # optional second latency bound (streaming only)
    min_goodput_ratio: float = 0.95           # achieved / offered requests per second

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RequestRecord:
    scheduled: float
    sent: float = math.nan
    first_token: float = math.nan
    done: float = math.nan
    outcome: str = "pending"                  # ok | rejected | http_error | timeout | conn_error
    status: Optional[int] = None
    tokens: int = 0                           # usage.completion_tokens when the server reports it, else streamed text chunks
    tokens_reported: bool = False             # the server said how many tokens it made; False: pieces of the stream were counted, and one piece can hold several tokens
    error: Optional[str] = None
    model: Optional[str] = None               # the model/adapter name the request asked for (set when it varies during a run)
    served_model: Optional[str] = None        # the ``model`` field of the answer, when the server reports one


def arrival_times(qps: float, duration_s: float, *, arrival: str = "poisson", seed: int = 0) -> List[float]:
    """Send offsets (seconds from the start). Poisson: exponential gaps with mean 1/qps; uniform: exactly 1/qps apart."""
    if qps <= 0 or duration_s <= 0:
        raise ValueError("qps and duration must be positive")
    if arrival == "uniform":
        n = int(math.floor(qps * duration_s + 1e-9))
        return [i / qps for i in range(n)]
    if arrival != "poisson":
        raise ValueError("arrival must be poisson or uniform")
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(qps)
        if t >= duration_s:
            return out
        out.append(t)


def pct(vals: Sequence[float], q: float) -> Optional[float]:
    """Nearest-rank percentile; None for no data."""
    s = sorted(v for v in vals if v is not None and not math.isnan(v))
    if not s:
        return None
    return s[max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))]


def _body(spec: LoadSpec, prompt: str, model: Optional[str] = None) -> Dict[str, Any]:
    b: Dict[str, Any] = {"model": model or spec.model, "max_tokens": spec.max_tokens, "temperature": 0.0, "stream": spec.stream}
    if spec.ignore_eos:
        b["ignore_eos"] = True
    if spec.stream:
        b["stream_options"] = {"include_usage": True}                 # vLLM reports token usage in the last chunk; others ignore it
    if spec.chat:
        b["messages"] = [{"role": "user", "content": prompt}]
    else:
        b["prompt"] = prompt
    return b


async def _one(client, spec: LoadSpec, rec: RequestRecord, prompt: str, t0: float, clock: Callable[[], float], model: Optional[str] = None) -> None:
    import httpx
    path = "/v1/chat/completions" if spec.chat else "/v1/completions"
    headers = {"Authorization": f"Bearer {spec.api_key}"} if spec.api_key else {}
    rec.sent = clock() - t0
    if model is not None:
        rec.model = model
    try:
        if spec.stream:
            async with client.stream("POST", spec.url.rstrip("/") + path, json=_body(spec, prompt, model), headers=headers) as r:
                rec.status = r.status_code
                if r.status_code != 200:
                    await r.aread()
                    rec.outcome = "rejected" if r.status_code == 429 else "http_error"
                    rec.error = r.text[:200]
                    rec.done = clock() - t0
                    return
                chunks, usage, failed = 0, None, None
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if obj.get("error"):
                        failed = str(obj["error"])[:200]
                        break
                    if obj.get("usage"):
                        usage = obj["usage"]
                    if obj.get("model") and rec.served_model is None:
                        rec.served_model = str(obj["model"])
                    ch = (obj.get("choices") or [{}])[0] if obj.get("choices") else {}
                    piece = (ch.get("delta") or {}).get("content") or ch.get("text") or ""
                    if piece:
                        chunks += 1
                        if math.isnan(rec.first_token):
                            rec.first_token = clock() - t0
                rec.done = clock() - t0
                if failed:
                    rec.outcome, rec.error = "http_error", failed
                    return
                rec.tokens, rec.tokens_reported = int((usage or {}).get("completion_tokens") or chunks), bool((usage or {}).get("completion_tokens"))
                rec.outcome = "ok"
        else:
            r = await client.post(spec.url.rstrip("/") + path, json=_body(spec, prompt, model), headers=headers)
            rec.done = clock() - t0
            rec.status = r.status_code
            if r.status_code != 200:
                rec.outcome = "rejected" if r.status_code == 429 else "http_error"
                rec.error = r.text[:200]
                return
            body = r.json() or {}
            rec.tokens = int((body.get("usage") or {}).get("completion_tokens") or 0)
            rec.tokens_reported = rec.tokens > 0
            rec.served_model = str(body["model"]) if body.get("model") else None
            rec.outcome = "ok"
    except httpx.ConnectTimeout as exc:                    # never connected (Windows retries a refused connect for ~2 s): not a slow server
        rec.done, rec.outcome, rec.error = clock() - t0, "conn_error", type(exc).__name__
    except httpx.TimeoutException as exc:
        rec.done, rec.outcome, rec.error = clock() - t0, "timeout", type(exc).__name__
    except (httpx.HTTPError, OSError) as exc:
        rec.done, rec.outcome, rec.error = clock() - t0, "conn_error", f"{type(exc).__name__}: {exc}"[:200]


async def _run_level_async(spec: LoadSpec, transport=None, *, model_fn: Optional[Callable[[], str]] = None,
                           side_task: Optional[Callable[[float, Callable[[], float]], Any]] = None) -> List[RequestRecord]:
    """``model_fn`` picks the model name at send time (the adapter-swap study routes traffic to the newest loaded adapter);
    ``side_task(t0, clock)`` is an async function started with the schedule and awaited at the end (the swapper)."""
    import httpx
    offsets = arrival_times(spec.qps, spec.duration_s, arrival=spec.arrival, seed=spec.seed)
    order = list(range(len(spec.prompts)))
    random.Random(spec.seed + 1).shuffle(order)
    recs = [RequestRecord(scheduled=t) for t in offsets]
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=256)
    kw: Dict[str, Any] = {"timeout": httpx.Timeout(spec.timeout_s, connect=min(10.0, spec.timeout_s)), "limits": limits}
    if transport is not None:
        kw["transport"] = transport
    clock = time.perf_counter
    async with httpx.AsyncClient(**kw) as client:
        tasks = []
        t0 = clock()
        side = asyncio.create_task(side_task(t0, clock)) if side_task is not None else None
        for i, rec in enumerate(recs):
            delay = rec.scheduled - (clock() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(_one(client, spec, rec, spec.prompts[order[i % len(order)]], t0, clock,
                                                  model_fn() if model_fn is not None else None)))
        if tasks:
            await asyncio.gather(*tasks)
        if side is not None:
            await side
    return recs


def summarize(recs: Sequence[RequestRecord], spec: LoadSpec, slo: Optional[SLO] = None) -> Dict[str, Any]:
    """Statistics over the requests scheduled after the warm-up. Latencies are from the scheduled time (coordinated-omission safe)."""
    m = [r for r in recs if r.scheduled >= spec.warmup_s]
    window = max(1e-9, spec.duration_s - spec.warmup_s)
    ok = [r for r in m if r.outcome == "ok"]
    counts = {k: sum(1 for r in m if r.outcome == k) for k in ("ok", "rejected", "http_error", "timeout", "conn_error")}
    n = len(m)
    lat = [(r.done - r.scheduled) * 1000 for r in ok]
    ttft = [(r.first_token - r.scheduled) * 1000 for r in ok if not math.isnan(r.first_token)]
    lag = [(r.sent - r.scheduled) * 1000 for r in m if not math.isnan(r.sent)]
    # achieved rate = completions the server delivered in a window as long as the measurement window but shifted later by the median latency,
    # divided by its length. A server that keeps up completes each request about one latency after it was scheduled, so the shifted window
    # sees the offered rate (an unshifted window would miss the requests still in flight at its end and under-count by latency / window).
    # An overloaded server stays busy past the shifted window, which then sees its true completion rate (its capacity).
    shift = statistics.median(lat) / 1000 if lat else 0.0
    in_win = [r for r in recs if r.outcome == "ok" and spec.warmup_s + shift <= r.done <= spec.duration_s + shift]
    span = window if in_win else None
    toks = sum(r.tokens for r in in_win)
    out: Dict[str, Any] = {
        "offered_qps": round(spec.qps, 4), "scheduled_requests": n, "measure_window_s": round(window, 3),
        "offered_qps_realised": round(n / window, 4),
        "achieved_qps": round(len(in_win) / span, 4) if span else 0.0,
        "counts": counts,
        "error_rate": round((n - len(ok)) / n, 4) if n else None,
        "rejected_rate": round(counts["rejected"] / n, 4) if n else None,
        "timeout_rate": round(counts["timeout"] / n, 4) if n else None,
        "latency_ms": {"p50": _r(pct(lat, .5)), "p95": _r(pct(lat, .95)), "p99": _r(pct(lat, .99)), "mean": _r(sum(lat) / len(lat)) if lat else None},
        "ttft_ms": {"p50": _r(pct(ttft, .5)), "p95": _r(pct(ttft, .95)), "p99": _r(pct(ttft, .99)), "n": len(ttft)} if spec.stream else None,
        "tokens_per_second": round(toks / span, 2) if span else 0.0,
        "mean_completion_tokens": round(sum(r.tokens for r in ok) / len(ok), 2) if ok else None,
        "tokens_counted_as": "reported by the server" if ok and all(r.tokens_reported for r in ok) else "pieces of the stream (too low: a piece can hold several tokens)",
        "client_lag_ms": {"p50": _r(pct(lag, .5)), "p99": _r(pct(lag, .99))},
        "first_errors": sorted({r.error for r in m if r.error})[:3],
    }
    if slo is not None:
        out["slo"] = judge(out, slo, spec)
    return out


def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x, 2)


def judge(s: Dict[str, Any], slo: SLO, spec: LoadSpec) -> Dict[str, Any]:
    """pass | fail | inconclusive, with every reason. Inconclusive = the load generator itself fell behind, so the server was not tested at this rate."""
    reasons: List[str] = []
    if not s["counts"]["ok"]:
        reasons.append("no request succeeded")
    p95 = s["latency_ms"]["p95"]
    if p95 is not None and p95 > slo.p95_latency_ms:
        reasons.append(f"p95 latency {p95:.0f} ms > {slo.p95_latency_ms:.0f} ms")
    if s["error_rate"] is not None and s["error_rate"] > slo.max_error_rate:
        reasons.append(f"error rate {s['error_rate']:.3f} > {slo.max_error_rate:.3f} (429 {s['counts']['rejected']}, errors {s['counts']['http_error'] + s['counts']['conn_error']}, timeouts {s['counts']['timeout']})")
    if slo.p95_ttft_ms is not None and s.get("ttft_ms") and s["ttft_ms"]["p95"] is not None and s["ttft_ms"]["p95"] > slo.p95_ttft_ms:
        reasons.append(f"p95 TTFT {s['ttft_ms']['p95']:.0f} ms > {slo.p95_ttft_ms:.0f} ms")
    ratio = s["achieved_qps"] / s["offered_qps_realised"] if s["offered_qps_realised"] else 0.0
    # a shortfall counts only when it is larger than counting noise (2 x sqrt of the expected count): with a few dozen requests a window
    # edge moves one or two completions in or out. A real overload also shows in latency, which the p95 check catches.
    expected = s["offered_qps_realised"] * s.get("measure_window_s", 0.0)
    shortfall = expected - s["achieved_qps"] * s.get("measure_window_s", 0.0)
    if ratio < slo.min_goodput_ratio and shortfall > 2.0 * math.sqrt(max(expected, 1.0)):
        reasons.append(f"achieved {s['achieved_qps']:.2f} of {s['offered_qps_realised']:.2f} offered req/s ({ratio:.0%} < {slo.min_goodput_ratio:.0%})")
    lag = s["client_lag_ms"]["p99"]
    if not reasons and lag is not None and lag > spec.max_lag_ms:
        return {"verdict": "inconclusive", "reasons": [f"the load generator lagged (p99 send lag {lag:.0f} ms > {spec.max_lag_ms:.0f} ms); use a faster client machine or fewer requests"]}
    return {"verdict": "fail" if reasons else "pass", "reasons": reasons}


def run_level(spec: LoadSpec, slo: Optional[SLO] = None, *, transport=None, keep_records: bool = False) -> Dict[str, Any]:
    recs = asyncio.run(_run_level_async(spec, transport))
    s = summarize(recs, spec, slo)
    if keep_records:
        s["records"] = [asdict(r) for r in recs]
    return s


def sweep(base: LoadSpec, levels: Sequence[float], slo: SLO, *, refine_steps: int = 2, gpus: int = 1, cooldown_s: float = 1.0,
          on_level: Optional[Callable[[Dict[str, Any]], None]] = None, runner: Optional[Callable[[LoadSpec, SLO], Dict[str, Any]]] = None, start_at: Optional[float] = None) -> Dict[str, Any]:
    """Ascending levels until one fails the SLO, then ``refine_steps`` bisection steps between the last pass and the first fail.

    ``max_qps_at_slo`` is the highest PASSING offered rate (None if none passed). If every level passed, the server was not saturated and the
    figure is only a lower bound (``saturated: false``). An inconclusive level neither passes nor fails; the sweep stops there because higher
    rates would lag even more. ``start_at``: begin at the first level that is at least this high, and go down only if that one fails; low levels last long, because each must see
    ``min_requests`` requests.
    """
    run = runner or (lambda spec, s: run_level(spec, s))
    rows: List[Dict[str, Any]] = []
    best, first_fail, stop_reason = None, None, None

    def go(q: float) -> str:
        r = run(replace(base, qps=q, seed=base.seed + len(rows), duration_s=max(base.duration_s, base.warmup_s + base.min_requests / q)), slo)
        r["qps"] = q
        rows.append(r)
        if on_level:
            on_level(r)
        if cooldown_s:
            time.sleep(cooldown_s)
        return r["slo"]["verdict"]

    up = sorted(levels)
    first = next((i for i, q in enumerate(up) if start_at is not None and q >= start_at), 0)
    for q in up[first:]:
        v = go(q)
        if v == "pass":
            best = q
        else:
            first_fail, stop_reason = q, v
            break
    if best is None and stop_reason == "fail":
        for q in reversed(up[:first]):
            v = go(q)
            if v == "pass":
                best = q
                break
            if v != "fail":
                stop_reason = v
                break
            first_fail = q
    if first_fail is not None and stop_reason == "fail" and best is not None:
        lo, hi = best, first_fail
        for _ in range(refine_steps):
            mid = round((lo + hi) / 2, 4)
            if mid in (lo, hi):
                break
            v = go(mid)
            if v == "pass":
                lo = best = mid
            elif v == "fail":
                hi = first_fail = mid
            else:
                break
    out = {"loadtest_version": LOADTEST_VERSION, "spec": base.to_dict(), "slo": slo.to_dict(), "levels": rows, "gpus": gpus,
           "max_qps_at_slo": best, "first_failing_qps": first_fail, "saturated": first_fail is not None and stop_reason == "fail",
           "stopped_by": stop_reason}
    out["max_qps_per_gpu_at_slo"] = round(best / gpus, 4) if best is not None and gpus else None
    if best is not None:
        at = next(r for r in rows if r["qps"] == best)
        out["at_max"] = {k: at[k] for k in ("achieved_qps", "latency_ms", "ttft_ms", "tokens_per_second", "error_rate")}
    return out


def render_markdown(res: Dict[str, Any], title: str = "Load test") -> str:
    f = lambda x, d=0: "-" if x is None else f"{x:.{d}f}"          # noqa: E731
    spec, slo = res["spec"], res["slo"]
    L = [f"## {title}", "",
         f"Open-loop {spec['arrival']} arrivals, {'at least ' if spec.get('min_requests') else ''}{spec['duration_s']:.0f} s per level{', longer at low rates so that about ' + str(spec['min_requests']) + ' requests are measured' if spec.get('min_requests') else ''} ({spec['warmup_s']:.0f} s warm-up not counted), {spec['max_tokens']} output tokens"
         f"{' (ignore_eos)' if spec.get('ignore_eos') else ''}, {'streaming' if spec['stream'] else 'non-streaming'}, {spec['prompts']['n']} prompts "
         f"(mean {spec['prompts']['mean_words']} words). SLO: p95 latency <= {slo['p95_latency_ms']:.0f} ms, errors <= {slo['max_error_rate']:.1%}"
         + (f", p95 TTFT <= {slo['p95_ttft_ms']:.0f} ms" if slo.get("p95_ttft_ms") else "") + ". Latency is measured from the scheduled send time.", "",
         "| offered req/s | achieved req/s | p50 ms | p95 ms | p99 ms | TTFT p50 ms | TTFT p95 ms | tok/s | 429 | errors | timeouts | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(res["levels"], key=lambda x: x["qps"]):
        t = r.get("ttft_ms") or {}
        c = r["counts"]
        L.append(f"| {r['qps']:g} | {f(r['achieved_qps'], 2)} | {f(r['latency_ms']['p50'])} | {f(r['latency_ms']['p95'])} | {f(r['latency_ms']['p99'])} | {f(t.get('p50'))} | "
                 f"{f(t.get('p95'))} | {f(r['tokens_per_second'], 0)} | {c['rejected']} | {c['http_error'] + c['conn_error']} | {c['timeout']} | "
                 f"{r['slo']['verdict']}{': ' + '; '.join(r['slo']['reasons']) if r['slo']['reasons'] else ''} |")
    if any("pieces" in str(r.get("tokens_counted_as")) for r in res["levels"]):
        L += ["", "The server did not report token counts, so tok/s counts pieces of the stream and is too low."]
    best = res.get("max_qps_at_slo")
    if best is None:
        L += ["", "No level met the SLO."]
    else:
        L += ["", f"Maximum sustainable rate at this SLO: **{best:g} req/s** ({res['max_qps_per_gpu_at_slo']:g} per GPU over {res['gpus']} GPU(s))"
              + ("" if res["saturated"] else "; every level passed, so this is only a LOWER BOUND (raise the levels)") + "."]
    return "\n".join(L) + "\n"
