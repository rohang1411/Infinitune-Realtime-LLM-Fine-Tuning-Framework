"""Serving study: the same two LoRA adapters served by the in-process PEFT backend, a real vLLM server, and a real llama.cpp server, driven through the
project's own ``ServingBackend`` classes (``PeftBackend``, ``VllmBackend``, ``LlamaCppBackend``).

For every engine that could be started it records, and only records what was measured:
  * the time to load the first adapter and the time to load a second one while the engine is running (the "hot-swap" cost; llama.cpp loads both at start-up
    and switches by scale, so its figure is the switch, and the result says so),
  * throughput (requests/s and generated tokens/s) at several request concurrencies, over waves of simultaneous requests,
  * the latency of the first request after the swap against the steady state, and a mixed batch that names both adapters,
  * how often the greedy output equals the PEFT backend's output for the same prompt (numerics differ between engines, so equality is not expected everywhere).

An engine that is not installed, fails to start, or fails a request is recorded as ``not_run`` or ``error`` with the reason and the tail of its log. Nothing is
filled in. llama.cpp is built for CPU here, so its numbers are not comparable with the GPU engines and are labelled with the device. One model size, one GPU type,
greedy decoding, short prompts: it says nothing about large models, long contexts or heavy load.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from infinitune.bench import tasks as T
from infinitune.bench.env import gpu_name
from infinitune.bench.presets import build_config, get_preset
from infinitune.provenance import Provenance
from infinitune.serve.backend import GenRequest, ServingBackend

SERVING_RESULT_VERSION = 1
PRESET = "alpaca-qwen0.5b"
ENGINES = ("peft", "vllm", "llamacpp")


def _say(msg: str) -> None:
    print(f"[serving {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----- measurements (engine independent) -------------------------------------------------------------------------------------------------------------------

def measure_throughput(backend: ServingBackend, prompts: Sequence[str], *, adapter: Optional[str], concurrency: int, n_requests: int, max_new_tokens: int) -> Dict[str, Any]:
    """``n_requests`` greedy requests sent in waves of ``concurrency`` simultaneous ones. Failed requests are counted and excluded from the token total."""
    reqs = [GenRequest(prompt=prompts[i % len(prompts)], max_new_tokens=max_new_tokens, temperature=0.0, adapter=adapter) for i in range(n_requests)]
    waves, tokens, errors, first_error = [], 0, 0, None
    t0 = time.perf_counter()
    for i in range(0, len(reqs), concurrency):
        t1 = time.perf_counter()
        out = backend.generate_batch(reqs[i:i + concurrency])
        waves.append(time.perf_counter() - t1)
        for r in out:
            if r.error:
                errors += 1
                first_error = first_error or r.error
            else:
                tokens += r.completion_tokens
    secs = time.perf_counter() - t0
    waves.sort()
    return {"concurrency": concurrency, "requests": n_requests, "seconds": round(secs, 3), "requests_per_second": round((n_requests - errors) / secs, 3), "completion_tokens": tokens,
            "tokens_per_second": round(tokens / secs, 2), "errors": errors, "first_error": first_error, "wave_seconds_median": round(statistics.median(waves), 4),
            "wave_seconds_p95": round(waves[min(len(waves) - 1, int(0.95 * len(waves)))], 4)}


def measure_swap(backend: ServingBackend, second_version: str, second_uri: str, first_version: str, prompts: Sequence[str], *, max_new_tokens: int, load: bool = True) -> Dict[str, Any]:
    """Load a second adapter into the running engine (``load=False`` when the engine already has it, e.g. llama.cpp) and time what a client sees."""
    out: Dict[str, Any] = {}
    t0 = time.perf_counter()
    if load:
        backend.apply_adapter(second_version, second_uri)
    out["second_adapter_load_seconds"] = round(time.perf_counter() - t0, 3)

    def one(adapter: str) -> float:
        t = time.perf_counter()
        r = backend.generate_batch([GenRequest(prompt=prompts[0], max_new_tokens=max_new_tokens, temperature=0.0, adapter=adapter)])[0]
        if r.error:
            raise RuntimeError(r.error)
        return time.perf_counter() - t
    out["first_request_after_swap_seconds"] = round(one(second_version), 4)
    steady = [one(second_version) for _ in range(3)]
    out["steady_request_seconds_median"] = round(statistics.median(steady), 4)
    mixed = [GenRequest(prompt=prompts[i % len(prompts)], max_new_tokens=max_new_tokens, temperature=0.0, adapter=(first_version if i % 2 == 0 else second_version)) for i in range(8)]
    t1 = time.perf_counter()
    res = backend.generate_batch(mixed)
    out["mixed_batch_seconds"] = round(time.perf_counter() - t1, 4)
    out["mixed_batch_errors"] = sum(1 for r in res if r.error)
    return out


def agreement(reference: Sequence[str], other: Sequence[str]) -> Dict[str, Any]:
    """How often an engine's greedy text equals the reference's, and how far the texts agree before they differ. Different numerics are expected to differ sometimes."""
    n = min(len(reference), len(other))
    if n == 0:
        return {"n": 0, "exact_match": None, "mean_common_prefix_fraction": None, "examples": []}
    exact, fracs, ex = 0, [], []
    for a, b in zip(reference, other):
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        exact += a == b
        fracs.append(k / max(len(a), len(b), 1))
        if a != b and len(ex) < 3:
            ex.append({"reference": a[:200], "engine": b[:200], "common_prefix_chars": k})
    return {"n": n, "exact_match": round(exact / n, 4), "mean_common_prefix_fraction": round(sum(fracs) / n, 4), "examples": ex}


def _engine_run(backend: ServingBackend, bundles: Dict[str, str], prompts: Sequence[str], *, concurrency: Sequence[int], n_requests: int, max_new_tokens: int, n_agree: int,
                swap_loads: bool = True) -> Dict[str, Any]:
    """Everything measured for one engine that is up. The caller starts and stops the engine."""
    out: Dict[str, Any] = {}
    t0 = time.perf_counter()
    backend.apply_adapter("v1", bundles["v1"])
    out["first_adapter_load_seconds"] = round(time.perf_counter() - t0, 3)
    backend.generate_batch([GenRequest(prompt=prompts[0], max_new_tokens=8, temperature=0.0, adapter="v1")])                    # warm-up (compilation, caches)
    texts = backend.generate_batch([GenRequest(prompt=p, max_new_tokens=32, temperature=0.0, adapter="v1") for p in prompts[:n_agree]])
    out["greedy_texts_v1"] = [r.text for r in texts]
    out["greedy_errors"] = sum(1 for r in texts if r.error)
    out["throughput"] = [measure_throughput(backend, prompts, adapter="v1", concurrency=c, n_requests=n_requests, max_new_tokens=max_new_tokens) for c in concurrency]
    out["swap"] = measure_swap(backend, "v2", bundles["v2"], "v1", prompts, max_new_tokens=max_new_tokens, load=swap_loads)
    return out


# ----- running servers --------------------------------------------------------------------------------------------------------------------------------------

class ServerProcess:
    """A server started as a subprocess with its output kept in a log file, waited on until a health URL answers, and always stopped."""

    def __init__(self, cmd: List[str], log_path: Path, *, env: Optional[Dict[str, str]] = None, health_url: str, startup_timeout: float = 600.0, cwd: Optional[str] = None):
        self.cmd, self.log_path, self.env, self.health_url, self.timeout, self.cwd = cmd, Path(log_path), env, health_url, startup_timeout, cwd
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(self.cmd, stdout=self._log, stderr=subprocess.STDOUT, env={**os.environ, **(self.env or {})}, cwd=self.cwd)
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"the server exited with code {self.proc.returncode} before it was ready; log tail:\n{self.log_tail()}")
            try:
                with urllib.request.urlopen(self.health_url, timeout=3) as r:                       # noqa: S310 - a loopback address chosen by this module
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(1.0)
        raise TimeoutError(f"the server was not ready after {self.timeout:.0f} s; log tail:\n{self.log_tail()}")

    def log_tail(self, n: int = 40) -> str:
        try:
            return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=30)
        try:
            self._log.close()
        except Exception:                                           # noqa: BLE001 - closing a log
            pass

    def __enter__(self) -> "ServerProcess":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()


def vllm_command(python: str, model: str, port: int, *, max_len: int = 1024, gpu_util: float = 0.5, dtype: str = "half", max_rank: int = 64) -> List[str]:
    return [python, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(port), "--enable-lora", "--max-lora-rank", str(max_rank), "--max-loras", "2",
            "--max-model-len", str(max_len), "--gpu-memory-utilization", str(gpu_util), "--dtype", dtype]


def llama_server_command(binary: str, base_gguf: str, lora_ggufs: Sequence[str], port: int, *, ctx: int = 1024) -> List[str]:
    cmd = [binary, "-m", base_gguf, "--port", str(port), "-c", str(ctx), "--host", "127.0.0.1"]
    for g in lora_ggufs:
        cmd += ["--lora", g]
    return cmd


def _free_port() -> int:
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def python_has(python: str, module: str) -> Optional[str]:
    """The module's version if ``python`` can import it, else None."""
    try:
        r = subprocess.run([python, "-c", f"import {module}; print(getattr({module}, '__version__', 'unknown'))"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None


# ----- adapters -------------------------------------------------------------------------------------------------------------------------------------------

def prepare_adapters(root: Path, *, preset: str = PRESET, steps: int = 60, seed: int = T.SEED, device: Optional[str] = None, precision: Optional[str] = None,
                     loaders: Optional[Dict[str, Callable]] = None, tokenizer=None, model_factory: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
    """Train two short LoRA adapters (different seeds, different rows) and export them as verified bundles; returns their folders and some prompts."""
    from infinitune.config import resolve
    from infinitune.export.adapter import export_adapter, verify_adapter
    from infinitune.store import RunStore
    from infinitune.train.executor import execute_run
    p = replace(get_preset(preset), max_steps=steps, few_shot_k=0, train_rows=None, eval_rows=32)
    bundles: Dict[str, str] = {}
    prompts: List[str] = []
    store = RunStore(Path(root) / "serving_store")
    try:
        for name, sd in (("v1", seed), ("v2", seed + 1)):
            records, ev = T.load_task(p, sd, loaders)
            if not prompts:
                prompts = [str(r.get("prompt") or r.get("input")) for r in ev]
            raw = build_config(p, device=device, precision=precision, seed=sd, save_every=10 ** 9)
            raw["evaluation"] = {"eval_interval": 10 ** 9}
            cfg = resolve(raw=raw).data
            rid = store.create_run(cfg, name=name)
            for st in ("validating", "fit_check", "queued"):
                store.transition(rid, st)
            _say(f"training adapter {name} ({steps} steps)")
            s = execute_run(store, rid, records=records, tokenizer=tokenizer, model=model_factory() if model_factory else None, max_dev_gen=0)
            if s.get("status") != "ok":
                raise RuntimeError(f"adapter {name} did not train: {s.get('reason')}")
            d = store.path(rid)
            export_adapter(d / "checkpoints" / "final", d / "bundle", base_model=cfg["model"]["name"], base_revision=cfg["model"].get("revision"), template_hash=s["template_hash"],
                           config=cfg, metrics={}, provenance=s.get("provenance"))
            problems = verify_adapter(d / "bundle")
            if problems:
                raise RuntimeError(f"adapter {name} bundle failed verification: {problems}")
            dest = Path(root) / "bench" / "serving_adapters" / name
            shutil.rmtree(dest, ignore_errors=True)
            shutil.copytree(d / "bundle", dest)                    # outside the run store, so the study can be re-run and the bundles are easy to find
            bundles[name] = str(dest.resolve())
    finally:
        store.close()
    return {"base_model": p.model, "bundles": bundles, "prompts": prompts, "max_seq_length": p.max_seq_length}


# ----- engines --------------------------------------------------------------------------------------------------------------------------------------------

def _record(engine: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.time()
    try:
        r = fn()
        r.setdefault("status", "ok")
    except _NotRun as exc:
        r = {"status": "not_run", "reason": str(exc)}
    except Exception as exc:                                        # noqa: BLE001 - an engine failing is a result; the others still run
        import traceback
        r = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:1500], "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-3000:]}
        print(r["traceback"], file=sys.stderr, flush=True)
    r["engine"], r["wall_seconds"] = engine, round(time.time() - t0, 1)
    return r


class _NotRun(Exception):
    pass


def _run_peft(ctx: Dict[str, Any]) -> Dict[str, Any]:
    from infinitune.serve.peft_backend import PeftBackend
    dev = ctx["device"]
    kw = {"dtype": "float16"} if dev == "cuda" else {"dtype": "float32"}
    backend = PeftBackend(ctx["base_model"], device=dev, max_seq_length=ctx["max_seq_length"], **kw)
    try:
        r = _engine_run(backend, ctx["bundles"], ctx["prompts"], concurrency=ctx["concurrency"], n_requests=ctx["n_requests"], max_new_tokens=ctx["max_new_tokens"], n_agree=ctx["n_agree"])
    finally:
        del backend
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:                                           # noqa: BLE001
            pass
    r["device"], r["precision"], r["version"] = dev, kw["dtype"], None
    return r


def _run_vllm(ctx: Dict[str, Any]) -> Dict[str, Any]:
    from infinitune.serve.remote_backends import VllmBackend
    py = ctx.get("vllm_python") or sys.executable
    version = python_has(py, "vllm")
    if version is None:
        raise _NotRun(f"vLLM is not importable by {py}; install it (a separate virtual environment keeps it from replacing the training stack's torch) and pass its python")
    if ctx["device"] != "cuda":
        raise _NotRun("vLLM needs a CUDA GPU")
    port = _free_port()
    log = Path(ctx["out_dir"]) / "vllm_server.log"
    srv = ServerProcess(vllm_command(py, ctx["base_model"], port, max_len=ctx["max_seq_length"] + 512), log, env={"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"},
                        health_url=f"http://127.0.0.1:{port}/health", startup_timeout=ctx.get("startup_timeout", 900.0))
    with srv:
        backend = VllmBackend(f"http://127.0.0.1:{port}", base_model=ctx["base_model"], workers=max(ctx["concurrency"]) + 4, timeout=300.0)
        try:
            r = _engine_run(backend, ctx["bundles"], ctx["prompts"], concurrency=ctx["concurrency"], n_requests=ctx["n_requests"], max_new_tokens=ctx["max_new_tokens"], n_agree=ctx["n_agree"])
        finally:
            backend.close()
    r["device"], r["precision"], r["version"], r["log"] = "cuda", "half", version, str(log)
    return r


def _git(*args: str, cwd: Optional[Path] = None) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=cwd, timeout=1200).stdout.strip()


def build_llama_cpp(dest: Path) -> Dict[str, str]:
    """Clone and build llama.cpp (CPU) into ``dest``. Returns the commit, the server binary and the two converter scripts."""
    dest = Path(dest)
    if not (dest / "convert_hf_to_gguf.py").is_file():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(dest)], check=True, timeout=1200)
    exe = next((p for p in (dest / "build" / "bin" / "llama-server", dest / "build" / "bin" / "Release" / "llama-server.exe") if p.is_file()), None)
    if exe is None:
        subprocess.run(["cmake", "-S", str(dest), "-B", str(dest / "build"), "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DCMAKE_BUILD_TYPE=Release"], check=True, timeout=1200)
        subprocess.run(["cmake", "--build", str(dest / "build"), "--target", "llama-server", "-j", str(os.cpu_count() or 2)], check=True, timeout=3600)
        exe = dest / "build" / "bin" / "llama-server"
    return {"commit": _git("rev-parse", "HEAD", cwd=dest), "server": str(exe), "convert_hf": str(dest / "convert_hf_to_gguf.py"), "convert_lora": str(dest / "convert_lora_to_gguf.py")}


def _run_llamacpp(ctx: Dict[str, Any]) -> Dict[str, Any]:
    from infinitune.serve.remote_backends import LlamaCppBackend
    if not ctx.get("llama_cpp_dir"):
        raise _NotRun("no llama.cpp checkout was given (llama_cpp_dir); it is cloned and built into that folder when given")
    if shutil.which("cmake") is None and not (Path(ctx["llama_cpp_dir"]) / "build" / "bin" / "llama-server").is_file():
        raise _NotRun("cmake is not installed, so llama.cpp cannot be built")
    from huggingface_hub import snapshot_download
    tools = build_llama_cpp(Path(ctx["llama_cpp_dir"]))
    work = Path(ctx["out_dir"]).parents[1] / "serving_work" / "gguf"          # outside bench/, so the large GGUF files are not in the results zip
    work.mkdir(parents=True, exist_ok=True)
    base_dir = snapshot_download(ctx["base_model"])
    base_gguf, ggufs = work / "base-f16.gguf", []
    if not base_gguf.is_file():
        subprocess.run([sys.executable, tools["convert_hf"], base_dir, "--outfile", str(base_gguf), "--outtype", "f16"], check=True, timeout=1800)
    llama_bundles: Dict[str, str] = {}
    for v, bundle in ctx["bundles"].items():
        out = work / f"{v}.gguf"
        if not out.is_file():
            subprocess.run([sys.executable, tools["convert_lora"], bundle, "--base", base_dir, "--outfile", str(out), "--outtype", "f16"], check=True, timeout=1800)
        ggufs.append(str(out))
        lb = work / f"bundle_{v}"                                   # the verified bundle plus its GGUF adapter: the backend checks the bundle and finds the .gguf beside it
        shutil.rmtree(lb, ignore_errors=True)
        shutil.copytree(bundle, lb)
        shutil.copy2(out, lb / out.name)
        llama_bundles[v] = str(lb)
    port = _free_port()
    log = Path(ctx["out_dir"]) / "llama_server.log"
    srv = ServerProcess(llama_server_command(tools["server"], str(base_gguf), ggufs, port, ctx=ctx["max_seq_length"] + 512), log, health_url=f"http://127.0.0.1:{port}/health", startup_timeout=600.0)
    with srv:
        backend = LlamaCppBackend(f"http://127.0.0.1:{port}", base_model=ctx["base_model"], workers=max(ctx["concurrency"]) + 4, timeout=600.0)
        try:
            # both adapters are loaded at start-up; "loading" a version only switches its scale, which is what a swap costs on this engine
            r = _engine_run(backend, llama_bundles, ctx["prompts"], concurrency=ctx["concurrency"], n_requests=ctx["n_requests"], max_new_tokens=ctx["max_new_tokens"], n_agree=ctx["n_agree"])
        finally:
            backend.close()
    r["device"], r["precision"], r["version"], r["log"] = "cpu", "f16", tools["commit"], str(log)
    r["note"] = "llama.cpp was built for CPU: its throughput is not comparable with the GPU engines. Adapters are loaded at start-up; the swap figure is a scale switch."
    return r


_RUNNERS = {"peft": _run_peft, "vllm": _run_vllm, "llamacpp": _run_llamacpp}


def run_serving_study(root: Path, *, engines: Sequence[str] = ENGINES, steps: int = 60, concurrency: Sequence[int] = (1, 4, 16), n_requests: int = 48, max_new_tokens: int = 64,
                      n_agree: int = 24, seed: int = T.SEED, device: Optional[str] = None, precision: Optional[str] = None, vllm_python: Optional[str] = None,
                      llama_cpp_dir: Optional[str] = None, quick: bool = False, loaders: Optional[Dict[str, Callable]] = None, tokenizer=None,
                      model_factory: Optional[Callable[[], Any]] = None, preset: str = PRESET, runners: Optional[Dict[str, Callable]] = None, name: Optional[str] = None) -> Dict[str, Any]:
    from infinitune.bench.env import capture_environment
    from infinitune.train.executor import _device
    if quick:
        steps, concurrency, n_requests, max_new_tokens, n_agree = min(steps, 12), (1, 4), 8, 16, 4
    dev = _device(device)
    name = name or "serving" + ("_quick" if quick else "")
    out_dir = Path(root) / "bench" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = {"preset": preset, "adapter_steps": steps, "concurrency": list(concurrency), "n_requests": n_requests, "max_new_tokens": max_new_tokens, "n_agree": n_agree, "engines": list(engines)}
    res: Dict[str, Any] = {"status": "error", "kind": "serving", "serving_result_version": SERVING_RESULT_VERSION, "name": name, "quick": quick, "seed": seed, "device": dev,
                           "environment": capture_environment(), "config": cfg, "engines": []}
    res["provenance"] = Provenance.capture(seed=seed, config_hash=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()).to_dict()
    try:
        ad = prepare_adapters(Path(root), preset=preset, steps=steps, seed=seed, device=dev if device else None, precision=precision, loaders=loaders, tokenizer=tokenizer, model_factory=model_factory)
    except Exception as exc:                                        # noqa: BLE001 - recorded; no engine can run without adapters
        res["reason"] = f"adapters: {type(exc).__name__}: {exc}"
        _write(out_dir, res, t0)
        return res
    res["adapters"] = {"base_model": ad["base_model"], "bundles": ad["bundles"]}
    ctx = {**ad, "device": dev, "out_dir": str(out_dir), "concurrency": list(concurrency), "n_requests": n_requests, "max_new_tokens": max_new_tokens, "n_agree": n_agree,
           "vllm_python": vllm_python, "llama_cpp_dir": llama_cpp_dir}
    table = {**_RUNNERS, **(runners or {})}
    for eng in engines:
        _say(f"engine {eng}")
        res["engines"].append(_record(eng, lambda e=eng: table[e](ctx)))
        _say(f"{eng}: {res['engines'][-1]['status']} {res['engines'][-1].get('reason') or ''}"[:300])
    ref = next((e for e in res["engines"] if e["engine"] == "peft" and e["status"] == "ok"), None)
    if ref is not None:
        res["reference_engine"] = "peft"                            # every engine's greedy texts stay in its entry, so the agreement can be re-checked from the file
        for e in res["engines"]:
            if e is not ref and e["status"] == "ok":
                e["agreement_with_peft"] = agreement(ref["greedy_texts_v1"], e["greedy_texts_v1"])
    res["status"] = "ok" if any(e["status"] == "ok" for e in res["engines"]) else "error"
    _write(out_dir, res, t0)
    return res


def _write(out_dir: Path, res: Dict[str, Any], t0: float) -> None:
    res["wall_seconds"] = round(time.time() - t0, 1)
    (out_dir / "serving_result.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(res), encoding="utf-8")


def render_report(res: Dict[str, Any]) -> str:
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"          # noqa: E731
    L = [f"# Serving study: PEFT, vLLM and llama.cpp on the same two adapters ({res['status']})", "",
         f"{(res.get('adapters') or {}).get('base_model')} + two LoRA adapters; greedy decoding; {res['config']['n_requests']} requests per concurrency level, "
         f"{res['config']['max_new_tokens']} new tokens. Hardware: {gpu_name(res.get('environment')) or 'CPU'}.", ""]
    if res.get("reason"):
        L += [f"FAILED: {res['reason']}", ""]
    L += ["| engine | status | device | adapter load s | second adapter s | first request after swap s | steady s | " + " | ".join(f"tok/s @{c}" for c in res["config"]["concurrency"]) + " | greedy equals PEFT |",
          "|" + "---|" * (8 + len(res["config"]["concurrency"]))]
    for e in res["engines"]:
        if e["status"] != "ok":
            L.append(f"| {e['engine']} | {e['status']}: {str(e.get('reason'))[:90]} | | | | | | " + "| " * len(res["config"]["concurrency"]) + "| |")
            continue
        sw, tp = e.get("swap") or {}, {t["concurrency"]: t for t in e.get("throughput", [])}
        ag = e.get("agreement_with_peft")
        L.append(f"| {e['engine']} | ok | {e.get('device')} | {f(e.get('first_adapter_load_seconds'), 2)} | {f(sw.get('second_adapter_load_seconds'), 2)} | {f(sw.get('first_request_after_swap_seconds'), 3)} | "
                 f"{f(sw.get('steady_request_seconds_median'), 3)} | " + " | ".join(f(tp.get(c, {}).get("tokens_per_second"), 0) for c in res["config"]["concurrency"]) + f" | {f(ag['exact_match'], 2) if ag else '(reference)' if e['engine'] == 'peft' else '-'} |")
    for e in res["engines"]:
        if e.get("note"):
            L.append(f"\n{e['engine']}: {e['note']}")
    return "\n".join(L) + "\n"
