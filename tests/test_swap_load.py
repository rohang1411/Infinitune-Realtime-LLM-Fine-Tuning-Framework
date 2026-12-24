"""Test 9 plumbing: open-loop load while adapters are loaded and unloaded at run time, against a FAKE vLLM-like server.

The fake server answers /v1/completions (streaming, naming the adapter in ``model``), /v1/load_lora_adapter and /v1/unload_lora_adapter, and refuses
an unknown adapter with 404, as vLLM does. Numbers from it describe the fake, never hardware.
"""
from __future__ import annotations

import asyncio
import json
import math

import pytest
from fastapi import FastAPI, Body
from fastapi.responses import JSONResponse, Response, StreamingResponse

from infinitune.serve import swap_load as SW
from infinitune.serve.loadtest import LoadSpec, RequestRecord
from infinitune.serve.local_server import BackgroundServer
from infinitune.serve.remote_backends import VllmBackend


def fake_vllm(*, load_s: float = 0.05, slow_during_load_s: float = 0.0, token_s: float = 0.002, tokens: int = 4):
    app = FastAPI()
    loaded = {"base"}
    loading = {"n": 0}

    @app.post("/v1/load_lora_adapter")
    async def load(body=Body(...)):
        name = body["lora_name"]
        if name in loaded:
            return JSONResponse({"error": {"message": f"The lora adapter '{name}' has already been loaded."}}, status_code=400)
        loading["n"] += 1
        await asyncio.sleep(load_s)
        loaded.add(name)
        loading["n"] -= 1
        return Response(status_code=200, content=f"Success: LoRA adapter '{name}' added successfully.")          # vLLM 0.35 answers with a sentence, not JSON

    @app.post("/v1/unload_lora_adapter")
    async def unload(body=Body(...)):
        name = body["lora_name"]
        if name not in loaded:
            return JSONResponse({"error": {"message": f"The lora adapter '{name}' cannot be found."}}, status_code=404)
        loaded.discard(name)
        return Response(status_code=200, content=f"Success: LoRA adapter '{name}' removed successfully.")

    @app.post("/v1/completions")
    async def completions(body=Body(...)):
        name = body.get("model")
        if name not in loaded:
            return JSONResponse({"error": {"message": f"model {name} not found"}}, status_code=404)

        async def gen():
            for _ in range(tokens):
                await asyncio.sleep(token_s + (slow_during_load_s if loading["n"] else 0.0))
                yield "data: " + json.dumps({"model": name, "choices": [{"text": "x"}]}) + "\n\n"
            yield "data: " + json.dumps({"model": name, "choices": [], "usage": {"completion_tokens": tokens}}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/health")
    async def health():
        return Response(status_code=200)

    return app


def _run(url, *, swap, duration=6.0, qps=20.0):
    b = VllmBackend(url, base_model="base")
    try:
        spec = LoadSpec(url=url, prompts=["hello there"], qps=qps, duration_s=duration, warmup_s=0.5, max_tokens=4, seed=1, timeout_s=10)
        adapters = [(f"v{i}", f"/adapters/v{i}") for i in range(1, 5)]
        return SW.run_swap_study(spec, adapters=adapters, load=lambda n, p: b._register(n, p), unload=b.unload, swap=swap, cooldown_s=0, log=lambda m: None)
    finally:
        b.close()


def test_swaps_under_load_with_a_cheap_load_pass_every_rule():
    with BackgroundServer(fake_vllm()) as srv:
        res = _run(srv.url, swap=SW.SwapSpec(swap_every_s=0.5, keep_loaded=2, grace_s=0.2, min_swaps=8))
    a = res["analysis"]
    assert a["rules"]["S1"]["met"] and a["failed_requests"] == 0
    assert a["rules"]["S3"]["met"] and a["load_ms"]["n"] >= 8
    assert a["rules"]["S4"]["met"]
    assert a["requests"]["during_swaps"] > 0
    loads = [e for e in res["events"] if e["kind"] == "load"]
    assert len({e["version"] for e in loads}) == len(loads)          # cycling re-loads get fresh names
    assert any(e["kind"] == "unload" for e in res["events"])
    assert "Serving under adapter swaps" in SW.render_markdown(res)


def test_the_latency_rule_on_exact_records():
    """S2 without a clock: the verdict must follow the numbers alone, on both sides of the limit."""
    def recs(latency):
        return [RequestRecord(scheduled=t / 10, sent=t / 10, done=t / 10 + latency(t / 10), outcome="ok", served_model="v1") for t in range(10, 60)]
    ev = [SW.SwapEvent("load", "v2", 2.0, 2.9, True), SW.SwapEvent("load", "v3", 4.0, 4.9, True)]
    spec = LoadSpec(url="http://x", prompts=["hi"], qps=10, duration_s=6, warmup_s=1.0, max_tokens=4)
    for factor, met in ((1.05, True), (1.2, False), (20.0, False)):
        a = SW.analyse(recs(lambda t: 0.1), recs(lambda t: 0.1 * (factor if SW.in_windows(t, SW.swap_windows(ev, 0.0)) else 1.0)), ev, spec, SW.SwapSpec(grace_s=0.0, min_swaps=2), "v1")
        assert a["p95_ratio_during_vs_steady"] == pytest.approx(factor, abs=0.002)
        assert a["rules"]["S2"]["met"] is met and a["passed"] is met


def test_a_slow_engine_during_loads_shows_up_in_the_requests_sent_during_loads():
    """The live path. A stalled CI machine can raise the p95 of the steady part above the injected delay (seen on a macOS runner), so this looks at the median and the exact rule is tested above."""
    with BackgroundServer(fake_vllm(load_s=0.25, slow_during_load_s=0.05)) as srv:
        res = _run(srv.url, swap=SW.SwapSpec(swap_every_s=0.6, keep_loaded=2, grace_s=0.1, min_swaps=5))
    a = res["analysis"]
    assert a["latency_p50_ms"]["during_swaps"] > 2 * a["latency_p50_ms"]["steady"]
    assert a["rules"]["S2"]["met"] is (a["p95_ratio_during_vs_steady"] <= SW.P95_RATIO_LIMIT)


def test_failed_loads_fail_s3():
    def load(n, p):
        raise RuntimeError("vLLM refused")
    with BackgroundServer(fake_vllm()) as srv:
        b = VllmBackend(srv.url, base_model="base")
        spec = LoadSpec(url=srv.url, prompts=["hi"], qps=10, duration_s=3, warmup_s=0.2, max_tokens=4, timeout_s=10)
        res = SW.run_swap_study(spec, adapters=[("v1", "/a/v1"), ("v2", "/a/v2")], load=lambda n, p: b._register(n, p) if n == "v1" else load(n, p),
                                unload=b.unload, swap=SW.SwapSpec(swap_every_s=1.0, min_swaps=1), cooldown_s=0, log=lambda m: None)
        b.close()
    a = res["analysis"]
    assert not a["rules"]["S3"]["met"] and a["failed_requests"] == 0           # traffic stays on the version that is loaded


def test_answer_from_an_unloaded_version_breaks_s4():
    ev = [SW.SwapEvent("load", "v2", 1.0, 1.1, True), SW.SwapEvent("unload", "v1", 1.2, 1.25, True)]
    ok = RequestRecord(scheduled=2.0, sent=2.0, done=2.1, outcome="ok", served_model="v2")
    bad = RequestRecord(scheduled=2.0, sent=2.0, done=2.1, outcome="ok", served_model="v1")
    early = RequestRecord(scheduled=0.5, sent=0.5, done=0.6, outcome="ok", served_model="v1")
    assert SW._version_ok(ok, ev, "v1") and SW._version_ok(early, ev, "v1")
    assert not SW._version_ok(bad, ev, "v1")


def test_windows_include_grace():
    w = SW.swap_windows([SW.SwapEvent("load", "v2", 1.0, 1.5, True), SW.SwapEvent("load", "v3", 4.0, math.nan, False)], grace_s=0.5)
    assert w == [(1.0, 2.0), (4.0, 4.5)]
    assert SW.in_windows(1.9, w) and not SW.in_windows(2.1, w)


def test_needs_two_adapters():
    with pytest.raises(ValueError):
        SW.run_swap_study(LoadSpec(url="http://x", prompts=["a"]), adapters=[("v1", "p")], load=lambda n, p: None, unload=lambda n: None)


def test_load_study_swap_phase_against_the_fake_engine(tmp_path):
    from infinitune.bench.load_study import _swap_phase
    bundle = tmp_path / "v1"
    bundle.mkdir()
    (bundle / "adapter_config.json").write_text("{}")
    ctx = {"bundles": {"v1": str(bundle)}, "out_dir": str(tmp_path / "out"), "prompts": ["a b c"], "warmup_s": 0.3, "max_tokens": 4, "seed": 1,
           "timeout_s": 10.0, "swap_every_s": 0.5, "swap_duration_s": 4.0, "swap_adapters": 3, "base_model": "base"}
    with BackgroundServer(fake_vllm()) as srv:
        res = _swap_phase(srv.url, ctx, {"max_qps_at_slo": 30.0})
    assert res["status"] == "ok", res
    assert res["spec"]["qps"] == 15.0                                   # half the measured maximum
    assert (tmp_path / "out" / "swap_adapters" / "s3" / "adapter_config.json").is_file()
    assert res["analysis"]["rules"]["S1"]["met"] and "Serving under adapter swaps" in res["markdown"]


def test_load_study_swap_phase_without_a_passing_level_is_not_run(tmp_path):
    from infinitune.bench.load_study import _swap_phase
    res = _swap_phase("http://127.0.0.1:9", {"swap_every_s": 5}, {"max_qps_at_slo": None})
    assert res["status"] == "not_run"
