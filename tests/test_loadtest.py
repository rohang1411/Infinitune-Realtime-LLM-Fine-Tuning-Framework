"""Fixed-QPS load test: arrival schedules, statistics, SLO verdicts and the sweep, run over HTTP against the SIMULATED engine behind the real
serving API (no model runs; the simulated engine's numbers are not measurements). Also the API's admission control for continuous-batching
engines (direct dispatch, 429 past the in-flight limit, streaming counted too) and ignore_eos."""

import math
import time

import pytest
from fastapi.testclient import TestClient

from infinitune.serve import AdapterRouter, GenRequest, GenResult, ServingBackend, create_serving_app
from infinitune.serve.batcher import QueueFull
from infinitune.serve.dispatch import DirectDispatcher, InflightLimiter
from infinitune.serve.local_server import BackgroundServer
from infinitune.serve.loadtest import SLO, LoadSpec, RequestRecord, arrival_times, judge, pct, render_markdown, run_level, summarize, sweep
from infinitune.serve.sim_backend import SimBackend, SimParams

FAST = SimParams(max_num_seqs=4, prefill_s_per_token=0.0001, decode_base_s=0.002, decode_per_seq_s=0.0005)
PROMPTS = ["one two three four five six seven eight", "alpha beta gamma delta"]


def test_arrival_schedules_are_deterministic_and_have_the_asked_rate():
    a = arrival_times(50, 20, seed=3)
    assert a == arrival_times(50, 20, seed=3) and a != arrival_times(50, 20, seed=4)
    assert abs(len(a) / 20 - 50) < 50 * 0.1 and all(0 <= x < 20 for x in a) and a == sorted(a)
    u = arrival_times(4, 2.5, arrival="uniform")
    assert u == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25]
    with pytest.raises(ValueError):
        arrival_times(0, 1)
    with pytest.raises(ValueError):
        arrival_times(1, 1, arrival="bursty")


def test_nearest_rank_percentiles():
    vals = list(range(1, 101))
    assert pct(vals, .5) == 50 and pct(vals, .95) == 95 and pct(vals, .99) == 99 and pct(vals, 1.0) == 100
    assert pct([7.0], .95) == 7.0 and pct([], .5) is None and pct([float("nan"), 3.0], .5) == 3.0


def _rec(s, sent, first, done, outcome="ok", tokens=10):
    return RequestRecord(scheduled=s, sent=sent, first_token=first, done=done, outcome=outcome, tokens=tokens)


def test_latency_is_measured_from_the_scheduled_time_and_failures_are_counted_by_kind():
    spec = LoadSpec(url="http://x", prompts=["p"], qps=4, duration_s=3, warmup_s=1)
    recs = [_rec(0.5, 0.5, 0.6, 0.7),                                          # warm-up: not counted
            _rec(1.0, 1.0, 1.1, 1.2), _rec(1.25, 1.25, 1.3, 1.5),
            _rec(1.5, 1.9, 2.0, 2.1),                                          # sent 400 ms late by the client: the 600 ms counts, not 200
            _rec(2.0, 2.0, math.nan, 2.01, "rejected", 0), _rec(2.5, 2.5, math.nan, 2.6, "timeout", 0)]
    s = summarize(recs, spec)
    assert s["scheduled_requests"] == 5 and s["counts"] == {"ok": 3, "rejected": 1, "http_error": 0, "timeout": 1, "conn_error": 0}
    assert s["error_rate"] == 0.4 and s["rejected_rate"] == 0.2 and s["timeout_rate"] == 0.2
    assert s["latency_ms"]["p99"] == pytest.approx(600, abs=1e-6) and s["latency_ms"]["p50"] == pytest.approx(250, abs=1e-6)
    assert s["ttft_ms"]["p95"] == pytest.approx(500, abs=1e-6) and s["client_lag_ms"]["p99"] == pytest.approx(400, abs=1e-6)
    # window shifted by the median latency (250 ms) to [1.25, 3.25] s: the ok completions at 1.5 and 2.1 s fall in it -> 2 over 2 s
    assert s["achieved_qps"] == pytest.approx(2 / 2)


def test_slo_verdicts_pass_fail_and_inconclusive():
    spec = LoadSpec(url="http://x", prompts=["p"], qps=2, duration_s=11, warmup_s=1, max_lag_ms=50)
    good = [_rec(1 + i * 0.5, 1 + i * 0.5, 1.05 + i * 0.5, 1.2 + i * 0.5) for i in range(20)]
    s = summarize(good, spec, SLO(p95_latency_ms=500))
    assert s["slo"]["verdict"] == "pass" and s["slo"]["reasons"] == []
    slow = summarize(good, spec, SLO(p95_latency_ms=100))
    assert slow["slo"]["verdict"] == "fail" and "p95 latency" in slow["slo"]["reasons"][0]
    ttft = summarize(good, spec, SLO(p95_latency_ms=500, p95_ttft_ms=10))
    assert ttft["slo"]["verdict"] == "fail" and "TTFT" in ttft["slo"]["reasons"][0]
    errs = good[:-2] + [_rec(10.0, 10.0, math.nan, 10.1, "http_error", 0), _rec(10.5, 10.5, math.nan, 10.6, "conn_error", 0)]
    assert "error rate" in summarize(errs, spec, SLO(p95_latency_ms=500))["slo"]["reasons"][0]
    lagging = [_rec(r.scheduled, r.scheduled + 0.2, r.first_token + 0.2, r.done + 0.2) for r in good]
    v = summarize(lagging, spec, SLO(p95_latency_ms=5000))["slo"]
    assert v["verdict"] == "inconclusive" and "load generator lagged" in v["reasons"][0]
    assert judge(summarize([], spec), SLO(), spec)["verdict"] == "fail"


def test_goodput_check_catches_a_server_at_half_rate_but_not_counting_noise():
    spec = LoadSpec(url="http://x", prompts=["p"], qps=10, duration_s=11, warmup_s=1)
    # 100 requests offered over 10 s; the server completes one every 0.2 s (half the rate), so latency grows as the backlog builds
    half = [_rec(1 + 0.1 * i, 1 + 0.1 * i, 1 + 0.2 * i, 1 + 0.2 * i + 0.01) for i in range(100)]
    v = summarize(half, spec, SLO(p95_latency_ms=60_000))
    assert v["achieved_qps"] == pytest.approx(5.0, abs=0.3) and v["slo"]["verdict"] == "fail" and "achieved" in v["slo"]["reasons"][0]
    # a shortfall of a couple of requests out of ~14 is counting noise, not overload
    short = LoadSpec(url="http://x", prompts=["p"], qps=7, duration_s=2.5, warmup_s=0.5)
    few = [_rec(0.5 + i / 7, 0.5 + i / 7, 0.55 + i / 7, 0.6 + i / 7) for i in range(14)] + [_rec(2.45, 2.45, 2.9, 3.4)]
    w = summarize(few, short, SLO(p95_latency_ms=2000))
    assert w["achieved_qps"] < 0.95 * w["offered_qps_realised"] and w["slo"]["verdict"] == "pass"


def _fake_runner(capacity):
    def run(spec, slo):
        ok = spec.qps <= capacity
        return {"qps": spec.qps, "achieved_qps": min(spec.qps, capacity), "latency_ms": {"p50": 100, "p95": 150 if ok else 9000, "p99": 200}, "ttft_ms": None,
                "tokens_per_second": 10.0, "error_rate": 0.0, "counts": {"ok": 10, "rejected": 0, "http_error": 0, "timeout": 0, "conn_error": 0},
                "slo": {"verdict": "pass" if ok else "fail", "reasons": [] if ok else ["slow"]}}
    return run


def test_sweep_stops_at_the_first_failure_and_bisects_between_pass_and_fail():
    base = LoadSpec(url="http://x", prompts=["p"])
    r = sweep(base, [1, 2, 4, 8, 16], SLO(), refine_steps=3, gpus=2, cooldown_s=0, runner=_fake_runner(6.0))
    tried = [lv["qps"] for lv in r["levels"]]
    assert tried[:4] == [1, 2, 4, 8] and 16 not in tried                       # stopped after the first failing level
    assert tried[4:] == [6.0, 7.0, 6.5]                                         # bisection between 4 (pass) and 8 (fail)
    assert r["max_qps_at_slo"] == 6.0 and r["first_failing_qps"] == 6.5 and r["saturated"] is True and r["max_qps_per_gpu_at_slo"] == 3.0
    assert r["at_max"]["latency_ms"]["p95"] == 150 and "6 req/s" in render_markdown(r)
    allpass = sweep(base, [1, 2], SLO(), cooldown_s=0, runner=_fake_runner(100))
    assert allpass["max_qps_at_slo"] == 2 and allpass["saturated"] is False and "LOWER BOUND" in render_markdown(allpass)
    none = sweep(base, [5, 10], SLO(), cooldown_s=0, runner=_fake_runner(1))
    assert none["max_qps_at_slo"] is None and none["max_qps_per_gpu_at_slo"] is None and "No level met the SLO" in render_markdown(none)


def test_every_level_measures_enough_requests_and_low_rates_are_tried_only_when_needed():
    seen = []

    def run(cap):
        inner = _fake_runner(cap)
        return lambda spec, slo: seen.append((spec.qps, spec.duration_s)) or inner(spec, slo)
    base = LoadSpec(url="http://x", prompts=["p"], duration_s=30, warmup_s=5, min_requests=100)
    r = sweep(base, [0.25, 0.5, 1, 2, 4, 8], SLO(), refine_steps=0, cooldown_s=0, runner=run(3), start_at=1.0)
    assert seen == [(1, 105.0), (2, 55.0), (4, 30)] and r["max_qps_at_slo"] == 2 and "about 100 requests" in render_markdown(r)      # 0.25 and 0.5 would have cost 10 minutes and said nothing
    seen.clear()
    r = sweep(base, [0.25, 0.5, 1, 2], SLO(), refine_steps=0, cooldown_s=0, runner=run(0.3), start_at=1.0)
    assert [q for q, _ in seen] == [1, 0.5, 0.25] and r["max_qps_at_slo"] == 0.25 and r["first_failing_qps"] == 0.5 and r["saturated"] is True


def test_a_limit_below_one_unloaded_request_is_said_without_sending_load(monkeypatch):
    from infinitune.bench import load_study as LS
    ctx = {"prompts": ["p"], "duration_s": 1, "warmup_s": 0, "max_tokens": 4, "seed": 0, "timeout_s": 5, "slo_p95_ms": 2000.0, "max_error_rate": 0.01, "prime_requests": 3, "gpus": 1, "levels": [1]}
    monkeypatch.setattr(LS, "_prime", lambda spec, n: [20.0, 8.1, 7.9])                             # the first request of a fresh server does not count
    monkeypatch.setattr("infinitune.serve.loadtest.sweep", lambda *a, **k: pytest.fail("load was sent"))
    r = LS._sweep("http://x", ctx, "v1", "PEFT")
    assert r["max_qps_at_slo"] is None and r["unloaded_latency_ms"] == 7900.0 and "no request rate can meet it" in r["infeasible"]
    row = LS.summary_rows({"engines": [{"engine": "peft", "status": "ok", "paths": {"via_infinitune": r}}]})[0]
    assert row["infeasible"] and row["max_qps_at_slo"] is None


def test_answers_of_another_length_than_asked_are_an_alarm(monkeypatch):
    from infinitune.bench import guards as GD, load_study as LS
    ctx = {"prompts": ["p"], "duration_s": 1, "warmup_s": 0, "max_tokens": 128, "seed": 0, "timeout_s": 5, "slo_p95_ms": 2000.0, "max_error_rate": 0.01, "gpus": 1, "levels": [1], "refine_steps": 0, "cooldown_s": 0}

    def fake(spec, levels, slo, on_level=None, **k):
        on_level({"qps": 1, "achieved_qps": 1.0, "latency_ms": {"p95": 1}, "error_rate": 0, "slo": {"verdict": "pass"}, "mean_completion_tokens": 40.0, "tokens_counted_as": "reported by the server"})
    monkeypatch.setattr("infinitune.serve.loadtest.sweep", fake)
    rec = LS._record("vllm", lambda: LS._sweep("http://x", ctx, "v1", "vLLM"))
    assert rec["status"] == GD.STATUS_ALARM and GD.is_alarm(rec["reason"]) and "40.0 tokens" in rec["reason"]


@pytest.fixture
def sim_server():
    backend = SimBackend(FAST, adapters=["v1"])
    app = create_serving_app(backend, AdapterRouter("v1"), max_inflight=64)
    with BackgroundServer(app) as srv:
        yield srv.url, backend
    backend.close()


def test_light_load_against_the_simulated_engine_passes_with_streamed_ttft(sim_server):
    url, backend = sim_server
    spec = LoadSpec(url=url, prompts=PROMPTS, model="v1", qps=10, duration_s=2.5, warmup_s=0.5, max_tokens=8)
    s = run_level(spec, SLO(p95_latency_ms=2000))
    assert s["slo"]["verdict"] == "pass", s
    assert s["counts"]["ok"] == s["scheduled_requests"] > 5 and s["mean_completion_tokens"] == 8      # ignore_eos: exactly max_tokens chunks
    assert 0 < s["ttft_ms"]["p50"] < s["latency_ms"]["p50"]
    ns = run_level(LoadSpec(url=url, prompts=PROMPTS, model="v1", qps=5, duration_s=1.5, warmup_s=0.2, max_tokens=4, stream=False), SLO(p95_latency_ms=2000))
    assert ns["counts"]["ok"] > 0 and ns["ttft_ms"] is None and ns["mean_completion_tokens"] == 4


def test_overload_beyond_the_inflight_limit_is_rejected_with_429_and_counted():
    slow = SimParams(max_num_seqs=1, prefill_s_per_token=0.0, decode_base_s=0.02, decode_per_seq_s=0.0)
    backend = SimBackend(slow, adapters=["v1"])
    app = create_serving_app(backend, AdapterRouter("v1"), max_inflight=2)
    try:
        with BackgroundServer(app) as srv:
            s = run_level(LoadSpec(url=srv.url, prompts=PROMPTS, model="v1", qps=60, duration_s=1.0, warmup_s=0.0, max_tokens=10), SLO(p95_latency_ms=5000))
            m = __import__("httpx").get(srv.url + "/metrics").text
    finally:
        backend.close()
    assert s["counts"]["rejected"] > 0 and s["slo"]["verdict"] == "fail" and "429" in s["slo"]["reasons"][0]
    assert 'infinitune_rejected_total{adapter="v1"}' in m and 'quantile="0.99"' in m


def test_unknown_server_is_a_connection_error_not_a_crash():
    from infinitune.serve.local_server import free_port
    s = run_level(LoadSpec(url=f"http://127.0.0.1:{free_port()}", prompts=PROMPTS, qps=5, duration_s=0.6, warmup_s=0.0, timeout_s=2), SLO())
    assert s["counts"]["conn_error"] == s["scheduled_requests"] > 0 and s["slo"]["verdict"] == "fail"


class Continuous(ServingBackend):
    name = "fake-continuous"
    continuous_batching = True

    def __init__(self):
        import threading
        self.seen = []
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(8)
        self.stream_started, self.stream_release = threading.Event(), threading.Event()
        self.hold = threading.Event()
        self.hold.set()                              # cleared by a test that needs requests to stay in flight

    def apply_adapter(self, version, uri, digest=None):
        pass

    def versions(self):
        return ["v1"]

    def submit_one(self, req):
        if req.adapter not in ("v1", None):
            raise KeyError(req.adapter)
        self.seen.append(req)

        def work():
            self.hold.wait(10)
            time.sleep(0.05)
            return GenResult(text="ok", prompt_tokens=1, completion_tokens=req.max_new_tokens, adapter=req.adapter, ttft_seconds=0.01)
        return self.pool.submit(work)

    def generate_batch(self, requests):
        return [self.submit_one(r).result() for r in requests]

    def stream(self, req):
        self.stream_started.set()
        self.stream_release.wait(10)                 # held open until the test lets it finish, so slot use does not depend on timing
        yield "x"


def test_direct_dispatcher_limits_inflight_and_releases_on_completion_and_on_refusal():
    be = Continuous()
    be.hold.clear()                                                            # a and b stay in flight until released
    d = DirectDispatcher(be, max_inflight=2)
    a, b = d.submit(GenRequest(prompt="a", adapter="v1")), d.submit(GenRequest(prompt="b", adapter="v1"))
    with pytest.raises(QueueFull):
        d.submit(GenRequest(prompt="c", adapter="v1"))
    be.hold.set()
    a.result(5), b.result(5)
    deadline = time.monotonic() + 5                                            # the slot is released by a done-callback, just after result()
    while d.limiter.inflight and time.monotonic() < deadline:
        time.sleep(0.005)
    assert d.limiter.inflight == 0 and d.stats()["rejected"] == 1 and d.stats()["peak_inflight"] == 2
    with pytest.raises(KeyError):
        d.submit(GenRequest(prompt="d", adapter="nope"))
    assert d.limiter.inflight == 0                                             # a refused request does not leak a slot
    lim = InflightLimiter(1)
    assert lim.try_acquire() and not lim.try_acquire()
    lim.release()
    assert lim.try_acquire()
    with pytest.raises(ValueError):
        InflightLimiter(0)


def test_api_uses_direct_dispatch_for_continuous_engines_and_limits_streams_too():
    be = Continuous()
    app = create_serving_app(be, AdapterRouter("v1"), max_inflight=1)
    with BackgroundServer(app) as srv:
        import httpx
        h = httpx.get(srv.url + "/healthz").json()
        assert h["batcher"]["mode"] == "direct" and h["streams"]["max_inflight"] == 1
        r = httpx.post(srv.url + "/v1/completions", json={"model": "v1", "prompt": "hi", "max_tokens": 3, "ignore_eos": True})
        assert r.status_code == 200 and r.json()["usage"]["completion_tokens"] == 3 and be.seen[-1].ignore_eos is True
        import threading
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("first", httpx.post(srv.url + "/v1/completions", json={"model": "v1", "prompt": "s", "stream": True}, timeout=10)))
        t.start()
        assert be.stream_started.wait(10)                                      # the first stream holds the only slot now
        second = httpx.post(srv.url + "/v1/completions", json={"model": "v1", "prompt": "s", "stream": True}, timeout=10)
        be.stream_release.set()
        t.join()
        assert out["first"].status_code == 200 and second.status_code == 429      # the stream slot was taken
        assert httpx.post(srv.url + "/v1/completions", json={"model": "v1", "prompt": "s", "ignore_eos": "yes"}).status_code == 400


def test_simulated_engine_schedules_like_continuous_batching():
    p = SimParams(max_num_seqs=2, prefill_s_per_token=0.0, decode_base_s=0.01, decode_per_seq_s=0.0)
    be = SimBackend(p, adapters=["v1"])
    try:
        t0 = time.perf_counter()
        futs = [be.submit_one(GenRequest(prompt="x", max_new_tokens=5, adapter="v1")) for _ in range(4)]
        res = [f.result(5) for f in futs]
        took = time.perf_counter() - t0
        assert all(r.completion_tokens == 5 and r.ttft_seconds is not None for r in res)
        assert took >= 0.09                                                    # at least two waves of 5 steps of 10 ms (sleep can only overrun)
        # concurrency is checked by the engine's own count, not by wall time: CI runners on macOS and Windows overrun short sleeps a lot
        assert be.engine.max_running_seen == 2 and be.health()["simulated"] is True
        assert list(be.stream(GenRequest(prompt="y", max_new_tokens=3))) == [" tok1", " tok2", " tok3"]
        with pytest.raises(KeyError):
            be.generate_batch([GenRequest(prompt="z", adapter="missing")])
    finally:
        be.close()
    fut = be.engine.submit(GenRequest(prompt="late", max_new_tokens=50))
    be.engine.close()
    with pytest.raises(RuntimeError, match="engine stopped"):
        fut.result(2)


def test_peft_style_backends_still_get_the_micro_batcher():
    class Static(ServingBackend):
        def apply_adapter(self, *a, **k):
            pass

        def versions(self):
            return ["v1"]

        def generate_batch(self, reqs):
            return [GenResult(text="s", prompt_tokens=1, completion_tokens=1, adapter=r.adapter) for r in reqs]
    with TestClient(create_serving_app(Static(), AdapterRouter("v1"), max_inflight=4)) as c:
        h = c.get("/healthz").json()
        assert h["batcher"].get("mode") != "direct" and "mean_batch" in h["batcher"]
