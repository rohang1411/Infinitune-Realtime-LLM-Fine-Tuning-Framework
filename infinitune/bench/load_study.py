"""Load-test study: fixed-QPS open-loop load against the OpenAI-compatible serving layer, one engine at a time, and the maximum request rate per
GPU that meets a p95 latency SLO. Compared with the capacity estimator's prediction, before and after calibrating it on the light-load levels.

Engines:
  * ``peft``: ``infinitune serve`` with the in-process PEFT reference engine, one LoRA adapter. The load is streamed, and this engine answers streamed requests ONE AT A TIME (its
    micro-batches serve only requests that are not streamed), so its numbers say nothing about batched PEFT serving.
  * ``vllm``: a real vLLM server (separate virtual environment) with the same adapter, measured twice: through ``infinitune serve --backend vllm``
    (what a client of this project sees) and directly against vLLM (so the API layer's own cost is visible).
  * ``simulated``: the simulated continuous-batching engine (``serve/sim_backend.py``) behind the same API. It runs no model; it exists so the
    whole study can be run and tested on a CPU. Its numbers describe its cost model and are never a measurement of hardware.

Nothing is filled in: an engine that is missing or fails is recorded as ``not_run`` or ``error`` with the reason and its log tail. The estimator's
figures are labelled as estimates. One model, one GPU type, one prompt mix and fixed-length outputs: the result says nothing about other
models, long contexts or other traffic shapes.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from infinitune.bench import tasks as T
from infinitune.fsio import atomic_write_text, read_json
from infinitune.bench.env import gpu_name
from infinitune.bench.guards import STATUS_ALARM, Alarm, MeasurementStop, stop_on
from infinitune.provenance import Provenance

LOADTEST_RESULT_VERSION = 1
ENGINES = ("peft", "vllm")
MIN_REQUESTS = 100                      # measured requests per level; the first run judged a level by 9 requests, whose "p95" was simply the slowest one
START_AT = 1.0
DEFAULT_LEVELS = (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


def _say(msg: str) -> None:
    print(f"[loadtest {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _NotRun(Exception):
    pass


def _prime(spec, n: int) -> List[float]:
    """``n`` requests one after another before anything is measured, and how long each took. A fresh process answers its first request much more slowly than the rest (GPU kernels, caches), and
    at 0.25 req/s that one request alone would decide the p95 of the first level, which would end the sweep."""
    import http.client
    import urllib.request
    from infinitune.serve.loadtest import _body
    took = []
    for i in range(n):
        t = time.perf_counter()
        req = urllib.request.Request(spec.url.rstrip("/") + "/v1/completions", data=json.dumps(_body(spec, spec.prompts[i % len(spec.prompts)])).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=max(120.0, spec.timeout_s)) as r:               # noqa: S310 - the server this study started
                r.read()
        except (OSError, http.client.HTTPException) as exc:          # a server that cannot answer shows in the sweep, with its error
            _say(f"warm-up request failed: {type(exc).__name__}: {exc}"[:200])
            break
        took.append(round(time.perf_counter() - t, 3))
    return took


def _sweep(url: str, ctx: Dict[str, Any], model: str, label: str) -> Dict[str, Any]:
    from infinitune.serve.loadtest import SLO, LoadSpec, render_markdown, sweep
    spec = LoadSpec(url=url, prompts=ctx["prompts"], model=model, duration_s=ctx["duration_s"], warmup_s=ctx["warmup_s"], max_tokens=ctx["max_tokens"],
                    stream=True, ignore_eos=True, seed=ctx["seed"], timeout_s=ctx["timeout_s"], min_requests=int(ctx.get("min_requests", 0)))
    slo = SLO(p95_latency_ms=ctx["slo_p95_ms"], max_error_rate=ctx["max_error_rate"], p95_ttft_ms=ctx.get("slo_ttft_p95_ms"))

    def show(r: Dict[str, Any]) -> None:
        _say(f"{label} {r['qps']:g} req/s: achieved {r['achieved_qps']:.2f}, p95 {r['latency_ms']['p95']} ms, TTFT p95 {(r.get('ttft_ms') or {}).get('p95')} ms, "
             f"errors {r['error_rate']} -> {r['slo']['verdict']}")
        made = r.get("mean_completion_tokens")
        if made is not None and r.get("tokens_counted_as") == "reported by the server" and abs(made - spec.max_tokens) > 0.02 * spec.max_tokens:
            stop_on([Alarm("loadtest/output_length", f"{label}: the answers have {made:.1f} tokens on average although every request asks for exactly {spec.max_tokens}. The latencies are for other work than planned")])
    primed = _prime(spec, int(ctx.get("prime_requests", 0)))
    if primed:
        _say(f"{label}: {len(primed)} unmeasured warm-up requests took {primed} s")
    alone = min(primed[1:]) * 1000 if len(primed) > 1 else None        # one request on an idle, warm server
    if alone is not None and alone > slo.p95_latency_ms:
        why = f"one request on the idle server already takes {alone:.0f} ms, more than the limit of {slo.p95_latency_ms:.0f} ms, so no request rate can meet it. No load was sent"
        _say(f"{label}: {why}")
        return {"spec": spec.to_dict(), "slo": slo.to_dict(), "levels": [], "gpus": ctx["gpus"], "max_qps_at_slo": None, "max_qps_per_gpu_at_slo": None, "first_failing_qps": None, "saturated": None,
                "infeasible": why, "unloaded_latency_ms": round(alone, 1), "markdown": f"## {label}\n\nNOT POSSIBLE AT THIS LIMIT: {why}.\n", "warm_up_request_s": primed}
    res = sweep(spec, ctx["levels"], slo, refine_steps=ctx["refine_steps"], gpus=ctx["gpus"], cooldown_s=ctx["cooldown_s"], on_level=show, start_at=ctx.get("start_at"))
    res["markdown"] = render_markdown(res, title=label)
    res["warm_up_request_s"] = primed
    return res


def _capacity(ctx: Dict[str, Any], sweep_res: Dict[str, Any], *, cost_model=None) -> Dict[str, Any]:
    """The estimator's prediction for this engine's model and GPU, uncalibrated and calibrated on the sweep's light-load levels."""
    from infinitune.serve import capacity as C
    w = C.Workload(prompt_tokens=ctx["prompt_tokens"], output_tokens=ctx["max_tokens"], slo_p95_ms=ctx["slo_p95_ms"], slo_ttft_p95_ms=ctx.get("slo_ttft_p95_ms"))
    out: Dict[str, Any] = {"workload": w.__dict__}
    try:
        if cost_model is None:
            from infinitune.fit.check import resolve_arch
            arch, _, _ = resolve_arch(ctx["base_model"])
            gpu = C.gpu_spec(ctx["gpu"]) if ctx.get("gpu") else None
            if gpu is None:
                raise _NotRun("no GPU: the hardware estimator needs a catalog GPU")
            cost_model = C.cost_model_from_hardware(arch, gpu, w, max_num_seqs=ctx.get("max_num_seqs", 256))
        out["uncalibrated"] = {k: v for k, v in C.predict(cost_model, w).items() if k != "curve"}
        cal, rep = C.calibrate(cost_model, w, sweep_res)
        out["calibration"] = cal.to_dict()
        out["check"] = rep
    except _NotRun as exc:
        out["status"] = "not_run"
        out["reason"] = str(exc)
    except Exception as exc:                                         # noqa: BLE001 - the estimate is secondary; the measurement stands without it
        out["status"] = "error"
        out["reason"] = f"{type(exc).__name__}: {exc}"[:500]
    else:
        out["status"] = "ok"
    return out


# ----- engines -----------------------------------------------------------------------------------------------------------------------------------------------

def _serve_cmd(ctx: Dict[str, Any], port: int, *, backend: str = "peft", server_url: Optional[str] = None) -> List[str]:
    cmd = [sys.executable, "-m", "infinitune.cli", "serve", ctx["base_model"], "-a", f"v1={ctx['bundles']['v1']}", "--port", str(port),
           "--max-inflight", str(ctx["max_inflight"]), "--backend", backend]
    if backend == "peft":
        cmd += ["--device", ctx["device"], "--max-batch", str(ctx["peft_max_batch"]), "--max-seq-length", str(ctx["max_seq_length"])]
    if server_url:
        cmd += ["--server-url", server_url]
    return cmd


def _run_simulated(ctx: Dict[str, Any]) -> Dict[str, Any]:
    from infinitune.serve import AdapterRouter, create_serving_app
    from infinitune.serve.capacity import cost_model_from_sim
    from infinitune.serve.local_server import BackgroundServer
    from infinitune.serve.sim_backend import SimBackend, SimParams
    params = ctx.get("sim_params") or SimParams()
    backend = SimBackend(params, adapters=["v1"])
    try:
        app = create_serving_app(backend, AdapterRouter("v1"), max_inflight=ctx["max_inflight"])
        with BackgroundServer(app) as srv:
            sw = _sweep(srv.url, ctx, "v1", "simulated engine (no model)")
    finally:
        backend.close()
    return {"device": "cpu", "simulated": True, "sim_params": params.to_dict(), "paths": {"via_infinitune": sw},
            "capacity": _capacity({**ctx, "prompt_tokens": ctx["sim_prompt_tokens"]}, sw, cost_model=cost_model_from_sim(params)),
            "note": "SIMULATED engine: no model ran. These numbers test the load generator and the estimator against a known cost model; they are not a measurement."}


def _cached(ctx: Dict[str, Any], part: str, fn: Callable[[], Dict[str, Any]], keep: Callable[[Dict[str, Any]], bool] = lambda r: True) -> Dict[str, Any]:
    """One measured part of the study, kept in ``parts/<part>.json``, so a killed study continues with the parts that are missing. A kept part is used only if it was measured with
    the same settings on the same GPU model; it carries the time it was measured."""
    path = Path(ctx["out_dir"]) / "parts" / f"{part}.json"
    prev = read_json(path)
    if prev and prev.get("part_key") == ctx.get("part_key") and ctx.get("part_key"):
        _say(f"{part}: measured at {prev['measured_at']}, kept")
        return prev["result"]
    r = fn()
    if keep(r) and ctx.get("part_key"):
        atomic_write_text(path, json.dumps({"part_key": ctx["part_key"], "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "result": r}, default=str))
    return r


def _run_peft(ctx: Dict[str, Any]) -> Dict[str, Any]:
    from infinitune.bench.serving_study import ServerProcess, _free_port
    port = _free_port()
    log = Path(ctx["out_dir"]) / "peft_api.log"
    with ServerProcess(_serve_cmd(ctx, port), log, health_url=f"http://127.0.0.1:{port}/healthz", startup_timeout=900.0):
        sw = _sweep(f"http://127.0.0.1:{port}", ctx, "v1", "PEFT engine via infinitune serve")
    return {"device": ctx["device"], "paths": {"via_infinitune": sw}, "log": str(log),
            "capacity": {"status": "not_applicable", "reason": "the estimator models continuous-batching engines; the PEFT reference engine answers streamed requests one at a time"},
            "note": "Reference engine. The load is streamed, and this engine answers streamed requests one at a time, so a new request waits for all earlier ones. Compared with vLLM this shows sequential against batched serving, not two engines doing the same."}


def _run_vllm(ctx: Dict[str, Any]) -> Dict[str, Any]:
    from infinitune.bench.serving_study import ServerProcess, _free_port, python_has, vllm_command
    from infinitune.serve.remote_backends import VllmBackend
    py = ctx.get("vllm_python") or sys.executable
    version = python_has(py, "vllm")
    if version is None:
        raise _NotRun(f"vLLM is not importable by {py}; install it in its own virtual environment and pass its python (--vllm-python)")
    if ctx["device"] != "cuda":
        raise _NotRun("vLLM needs a CUDA GPU")
    vport, aport = _free_port(), _free_port()
    vlog, alog = Path(ctx["out_dir"]) / "vllm_server.log", Path(ctx["out_dir"]) / "vllm_api.log"
    cmd = vllm_command(py, ctx["base_model"], vport, max_len=ctx["max_seq_length"] + ctx["max_tokens"] + 64, gpu_util=ctx["vllm_gpu_util"])
    out: Dict[str, Any] = {"device": "cuda", "version": version, "log": str(vlog), "paths": {}, "vllm_args": cmd[2:]}
    with ServerProcess(cmd, vlog, env={"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}, health_url=f"http://127.0.0.1:{vport}/health",
                       startup_timeout=ctx.get("startup_timeout", 900.0)):
        vurl = f"http://127.0.0.1:{vport}"
        with ServerProcess(_serve_cmd(ctx, aport, backend="vllm", server_url=vurl), alog, health_url=f"http://127.0.0.1:{aport}/healthz", startup_timeout=300.0):
            out["paths"]["via_infinitune"] = _cached(ctx, "vllm_via_infinitune", lambda: _sweep(f"http://127.0.0.1:{aport}", ctx, "v1", "vLLM via infinitune serve"))
        if ctx.get("vllm_direct", True):
            b = VllmBackend(vurl, base_model=ctx["base_model"])          # loads the verified adapter into vLLM under the name v1 (already there: harmless re-load)
            try:
                try:
                    b.apply_adapter("v1", ctx["bundles"]["v1"])
                except Exception as exc:                              # noqa: BLE001 - vLLM answers 400 when the name is already loaded
                    out["direct_adapter_note"] = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                b.close()
            out["paths"]["direct"] = _cached(ctx, "vllm_direct", lambda: _sweep(vurl, ctx, "v1", "vLLM direct (no infinitune layer)"))
        if ctx.get("swap_every_s"):
            out["swap"] = _cached(ctx, "vllm_swap", lambda: _swap_phase(vurl, ctx, out["paths"].get("direct") or out["paths"]["via_infinitune"]), keep=lambda r: r.get("status") == "ok")
    out["capacity"] = _capacity(ctx, out["paths"].get("direct") or out["paths"]["via_infinitune"])
    return out


def _swap_phase(vurl: str, ctx: Dict[str, Any], sweep_res: Dict[str, Any]) -> Dict[str, Any]:
    """Test 9: the same adapter copied to several folders, loaded one after another into vLLM while open-loop load runs at half the measured
    maximum rate at the SLO (or ``swap_qps``). Copies, so every load reads its files and registers a new adapter; the weights are the same,
    which does not matter for timing. Recorded, never raised: a failure here must not lose the sweep results."""
    import shutil
    from infinitune.serve import swap_load as SW
    from infinitune.serve.loadtest import LoadSpec
    from infinitune.serve.remote_backends import VllmBackend
    try:
        best = sweep_res.get("max_qps_at_slo")
        qps = ctx.get("swap_qps") or (round(best * 0.5, 3) if best else None)
        if not qps:
            return {"status": "not_run", "reason": "no load level met the SLO, so there is no rate to test swaps at (pass swap_qps)"}
        src = Path(ctx["bundles"]["v1"])
        root = Path(ctx["out_dir"]) / "swap_adapters"
        adapters = []
        for i in range(1, int(ctx.get("swap_adapters", 6)) + 1):
            d = root / f"s{i}"
            if not d.is_dir():
                shutil.copytree(src, d)
            adapters.append((f"s{i}", str(d.resolve())))
        spec = LoadSpec(url=vurl, prompts=ctx["prompts"], qps=float(qps), duration_s=float(ctx.get("swap_duration_s", 120.0)), warmup_s=ctx["warmup_s"],
                        max_tokens=ctx["max_tokens"], stream=True, ignore_eos=True, seed=ctx["seed"] + 101, timeout_s=ctx["timeout_s"])
        swap = SW.SwapSpec(swap_every_s=float(ctx["swap_every_s"]), keep_loaded=2, grace_s=1.0,
                           min_swaps=max(1, int((spec.duration_s - spec.warmup_s) // float(ctx["swap_every_s"])) - 1))
        b = VllmBackend(vurl, base_model=ctx["base_model"])
        try:
            res = SW.run_swap_study(spec, adapters=adapters, load=lambda n, pth: b._register(n, pth), unload=b.unload, swap=swap, log=_say)
        finally:
            b.close()
        res["status"] = "ok"
        res["markdown"] = SW.render_markdown(res)
        return res
    except Exception as exc:                                        # noqa: BLE001 - recorded with the reason
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:500]}


_RUNNERS = {"simulated": _run_simulated, "peft": _run_peft, "vllm": _run_vllm}


def _record(engine: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.time()
    try:
        r = fn()
        r.setdefault("status", "ok")
    except _NotRun as exc:
        r = {"status": "not_run", "reason": str(exc)}
    except MeasurementStop as exc:
        r = {"status": STATUS_ALARM, "reason": str(exc)}
    except Exception as exc:                                         # noqa: BLE001 - an engine failing is a result; the others still run
        import traceback
        r = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:1500], "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-3000:]}
        print(r["traceback"], file=sys.stderr, flush=True)
    r["engine"], r["wall_seconds"] = engine, round(time.time() - t0, 1)
    return r


def _existing_bundle(root: Path) -> Optional[Dict[str, str]]:
    from infinitune.export.adapter import verify_adapter
    d = Path(root) / "bench" / "serving_adapters" / "v1"
    return {"v1": str(d.resolve())} if d.is_dir() and not verify_adapter(d) else None


def run_load_study(root: Path, *, engines: Sequence[str] = ENGINES, levels: Sequence[float] = DEFAULT_LEVELS, slo_p95_ms: float = 2000.0,
                   slo_ttft_p95_ms: Optional[float] = None, max_error_rate: float = 0.01, duration_s: float = 30.0, warmup_s: float = 5.0, max_tokens: int = 128,
                   refine_steps: int = 2, steps: int = 60, seed: int = T.SEED, device: Optional[str] = None, precision: Optional[str] = None,
                   vllm_python: Optional[str] = None, vllm_direct: bool = True, vllm_gpu_util: float = 0.85, quick: bool = False, max_inflight: int = 512,
                   peft_max_batch: int = 16, gpus: Optional[int] = None, sim_params=None, preset: Optional[str] = None, name: Optional[str] = None,
                   loaders: Optional[Dict[str, Callable]] = None, tokenizer=None, model_factory: Optional[Callable[[], Any]] = None,
                   runners: Optional[Dict[str, Callable]] = None, cooldown_s: float = 2.0, swap_every_s: float = 10.0, swap_duration_s: float = 120.0,
                   swap_qps: Optional[float] = None) -> Dict[str, Any]:
    from infinitune.bench.env import capture_environment
    from infinitune.bench.serving_study import PRESET, prepare_adapters
    from infinitune.train.executor import _device
    if quick:
        levels, duration_s, warmup_s, max_tokens, steps, refine_steps = [lv for lv in levels if lv <= 4][:4] or [0.5, 1, 2, 4], min(duration_s, 8.0), min(warmup_s, 2.0), min(max_tokens, 16), min(steps, 12), min(refine_steps, 1)
        swap_every_s, swap_duration_s = (min(swap_every_s, 3.0) if swap_every_s else 0.0), min(swap_duration_s, 15.0)
    dev = _device(device)
    name = name or "loadtest" + ("_quick" if quick else "")
    out_dir = Path(root) / "bench" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    env = capture_environment()
    n_gpus = gpus
    if n_gpus is None:
        try:
            import torch
            n_gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
        except Exception:                                            # noqa: BLE001
            n_gpus = 1
    cfg = {"engines": list(engines), "levels": list(levels), "slo_p95_ms": slo_p95_ms, "slo_ttft_p95_ms": slo_ttft_p95_ms, "max_error_rate": max_error_rate,
           "duration_s": duration_s, "warmup_s": warmup_s, "max_tokens": max_tokens, "refine_steps": refine_steps, "adapter_steps": steps, "gpus": n_gpus,
           "max_inflight": max_inflight, "peft_max_batch": peft_max_batch, "vllm_gpu_util": vllm_gpu_util, "arrival": "poisson", "stream": True, "ignore_eos": True,
           "swap_every_s": swap_every_s, "swap_duration_s": swap_duration_s, "swap_qps": swap_qps, "prime_requests": 3, "min_requests": 0 if quick else MIN_REQUESTS, "start_at": None if quick else START_AT}
    t0 = time.time()
    res: Dict[str, Any] = {"status": "error", "kind": "loadtest", "loadtest_result_version": LOADTEST_RESULT_VERSION, "name": name, "quick": quick, "seed": seed,
                           "device": dev, "environment": env, "config": cfg, "engines": []}
    res["provenance"] = Provenance.capture(seed=seed, config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()).to_dict()
    real = [e for e in engines if e in ("peft", "vllm")]                 # the engines that serve a real model need a trained adapter
    ctx: Dict[str, Any] = {**cfg, "levels": list(levels), "seed": seed, "device": dev, "out_dir": str(out_dir), "timeout_s": max(60.0, slo_p95_ms / 1000 * 10),
                           "cooldown_s": cooldown_s, "vllm_python": vllm_python, "vllm_direct": vllm_direct, "gpu": gpu_name(env),
                           "sim_params": sim_params, "prompts": None}
    if real:
        try:
            bundles = None if (loaders or model_factory) else _existing_bundle(Path(root))
            if bundles is None:
                ad = prepare_adapters(Path(root), preset=preset or PRESET, steps=steps, seed=seed, device=dev if device else None, precision=precision, loaders=loaders,
                                      tokenizer=tokenizer, model_factory=model_factory)
                bundles, prompts, base, msl = ad["bundles"], ad["prompts"], ad["base_model"], ad["max_seq_length"]
            else:
                from dataclasses import replace
                from infinitune.bench.presets import get_preset
                p = replace(get_preset(preset or PRESET), eval_rows=32)
                _, ev = T.load_task(p, seed, loaders)
                prompts, base, msl = [str(r.get("prompt") or r.get("input")) for r in ev], p.model, p.max_seq_length
                _say(f"reusing the verified adapter bundle {bundles['v1']}")
        except Exception as exc:                                     # noqa: BLE001 - recorded; no real engine can run without an adapter
            res["reason"] = f"adapter: {type(exc).__name__}: {exc}"
            _write(out_dir, res, t0)
            return res
        ctx.update(bundles=bundles, prompts=prompts, base_model=base, max_seq_length=msl)
        res["adapters"] = {"base_model": base, "bundles": bundles}
        ctx["prompt_tokens"] = _mean_prompt_tokens(base, prompts, tokenizer)
    if "simulated" in engines:
        sim_prompts = ctx["prompts"] or [f"Write a short note about item {i} and why it matters to the reader today." for i in range(16)]
        ctx["prompts"] = ctx["prompts"] or sim_prompts
        from infinitune.serve.sim_backend import SimParams
        sp = sim_params or SimParams()
        ctx["sim_prompt_tokens"] = max(1, round(sum(len(p.split()) for p in ctx["prompts"]) / len(ctx["prompts"]) * sp.tokens_per_word))
    table = {**_RUNNERS, **(runners or {})}
    ctx["part_key"] = hashlib.sha256(json.dumps([cfg, seed, gpu_name(env), ctx.get("base_model"), _bundle_sha(ctx.get("bundles"))], sort_keys=True, default=str).encode()).hexdigest()
    for eng in engines:
        _say(f"engine {eng}")
        res["engines"].append(_cached(ctx, f"engine_{eng}", lambda e=eng: _record(e, lambda: table[e](ctx)), keep=lambda r: r.get("status") == "ok"))
        e = res["engines"][-1]
        _say(f"{eng}: {e['status']} {e.get('reason') or ''}"[:300])
        _write(out_dir, res, t0)                                     # after every engine, so a disconnect keeps what finished
        if e["status"] == STATUS_ALARM:
            break
    res["status"] = "ok" if any(e["status"] == "ok" for e in res["engines"]) else "error"
    _write(out_dir, res, t0)
    return res


def _bundle_sha(bundles: Optional[Dict[str, str]]) -> Optional[str]:
    try:
        return hashlib.sha256((Path((bundles or {})["v1"]) / "adapter_model.safetensors").read_bytes()).hexdigest()
    except (KeyError, OSError):
        return None


def _mean_prompt_tokens(base: str, prompts: Sequence[str], tokenizer=None) -> int:
    try:
        tok = tokenizer
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(base)
        n = [len(tok(p)["input_ids"]) for p in prompts]
        return max(1, round(sum(n) / len(n)))
    except Exception:                                                # noqa: BLE001 - fall back to a word count (labelled in the workload)
        return max(1, round(sum(len(p.split()) for p in prompts) / max(1, len(prompts)) * 1.3))


def _write(out_dir: Path, res: Dict[str, Any], t0: float) -> None:
    res["wall_seconds"] = round(time.time() - t0, 1)
    atomic_write_text(out_dir / "report.md", render_report(res))
    atomic_write_text(out_dir / "loadtest_result.json", json.dumps(res, indent=2, default=str))


def summary_rows(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One row per engine and path: the headline numbers (used by the report and by the studies ledger)."""
    rows = []
    for e in res.get("engines", []):
        if e.get("status") != "ok":
            rows.append({"engine": e["engine"], "path": "-", "status": e.get("status"), "reason": e.get("reason")})
            continue
        for path, sw in (e.get("paths") or {}).items():
            at = sw.get("at_max") or {}
            rows.append({"engine": e["engine"], "path": path, "status": "ok", "simulated": bool(e.get("simulated")), "device": e.get("device"),
                         "max_qps_at_slo": sw.get("max_qps_at_slo"), "max_qps_per_gpu_at_slo": sw.get("max_qps_per_gpu_at_slo"), "saturated": sw.get("saturated"), "infeasible": sw.get("infeasible"),
                         "p95_ms_at_max": (at.get("latency_ms") or {}).get("p95"), "ttft_p95_ms_at_max": (at.get("ttft_ms") or {}).get("p95"),
                         "tokens_per_second_at_max": at.get("tokens_per_second"), "levels": len(sw.get("levels") or [])})
    return rows


def render_report(res: Dict[str, Any]) -> str:
    cfg = res["config"]
    f = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"          # noqa: E731
    hw = gpu_name(res.get("environment")) or "CPU"
    missing = [e["engine"] for e in res.get("engines", []) if e.get("status") != "ok"]
    L = [f"# Load test: maximum request rate at a p95 latency SLO ({res['status']}{', INCOMPLETE: ' + ', '.join(missing) + ' did not run' if missing else ''}{', QUICK smoke run: not a result' if res.get('quick') else ''})", "",
         f"Base model {(res.get('adapters') or {}).get('base_model', '-')} with one LoRA adapter. Hardware: {hw}; {cfg['gpus']} GPU(s). Open-loop Poisson arrivals, "
         f"{'at least ' if cfg.get('min_requests') else ''}{cfg['duration_s']:.0f} s per level, {cfg['max_tokens']} output tokens per request (ignore_eos), streaming. SLO: p95 end-to-end latency <= {cfg['slo_p95_ms']:.0f} ms"
         + (f" and p95 TTFT <= {cfg['slo_ttft_p95_ms']:.0f} ms" if cfg.get("slo_ttft_p95_ms") else "") + f", errors (429, failures, timeouts) <= {cfg['max_error_rate']:.0%}."
         + (f" Each server first answered {cfg['prime_requests']} unmeasured warm-up requests." if cfg.get("prime_requests") else ""), ""]
    if res.get("reason"):
        L += [f"FAILED: {res['reason']}", ""]
    L += ["| engine | path | status | max req/s at SLO | per GPU | p95 ms there | TTFT p95 ms there | tok/s there | saturated |", "|---|---|---|---|---|---|---|---|---|"]
    for r in summary_rows(res):
        if r["status"] != "ok":
            L.append(f"| {r['engine']} | - | {r['status']}: {str(r.get('reason'))[:100]} | | | | | | |")
            continue
        L.append(f"| {r['engine']}{' (SIMULATED)' if r['simulated'] else ''} | {r['path']} | ok | {f(r['max_qps_at_slo'], 2)} | {f(r['max_qps_per_gpu_at_slo'], 2)} | "
                 f"{f(r['p95_ms_at_max'], 0)} | {f(r['ttft_p95_ms_at_max'], 0)} | {f(r['tokens_per_second_at_max'], 0)} | {'no rate can meet the limit' if r.get('infeasible') else 'yes' if r['saturated'] else 'no (lower bound)'} |")
    for e in res.get("engines", []):
        if e.get("status") != "ok":
            continue
        if e.get("note"):
            L += ["", f"{e['engine']}: {e['note']}"]
        for sw in (e.get("paths") or {}).values():
            L += ["", sw.get("markdown", "")]
        swp = e.get("swap") or {}
        if swp.get("status") == "ok":
            L += ["", swp["markdown"]]
        elif swp:
            L += ["", f"Adapter-swap phase for {e['engine']}: {swp.get('status')}: {swp.get('reason')}"]
        cap = e.get("capacity") or {}
        if cap.get("status") == "ok":
            ck = cap["check"]
            L += ["", f"Capacity estimator for {e['engine']} (ESTIMATE): uncalibrated {f(ck['uncalibrated_qps_at_slo'], 2)} req/s at the SLO; calibrated on levels "
                  f"{ck['fit_levels']} -> {f(ck['predicted_qps_at_slo'], 2)} req/s; measured {f(ck['measured_max_qps_at_slo'], 2)} "
                  f"(error {f((ck.get('relative_error') or 0) * 100, 0)}%, uncalibrated {f((ck.get('uncalibrated_relative_error') or 0) * 100, 0)}%; "
                  f"{'out of sample' if ck['independent'] else 'NOT independent: fitted on every passing level'})."]
        elif cap:
            L += ["", f"Capacity estimator for {e['engine']}: {cap.get('status')}: {cap.get('reason')}"]
    return "\n".join(L) + "\n"
