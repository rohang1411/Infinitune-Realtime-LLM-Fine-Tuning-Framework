"""The ``infinitune`` command. Thin: every verb calls the same library function the service API and UI call.

    infinitune doctor                      measure this machine
    infinitune data inspect PATH           detect the format, read the data, report problems
    infinitune check CONFIG [--data PATH]  will it run here, what to change
    infinitune config explain|validate|schema
    infinitune eval plan CONFIG            which metrics apply and why
    infinitune ui                          local web UI (loopback only, per-launch token); results page at /results
    infinitune results build|summary       results dashboard as one shareable HTML file; headline numbers
    infinitune runs list|show
    infinitune serve BASE -a NAME=PATH     OpenAI-compatible serving of exported adapters
    infinitune quickstart                  write an example dataset + config and run `check` on it

Exit codes: 0 ok, 1 usage/input problem, 2 the answer is "no" (won't run, config invalid, data unusable) so scripts and CI can branch on it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Fit checks, data intake, task-aware evaluation, gated promotion.")
data_app = typer.Typer(no_args_is_help=True, help="Data intake.")
config_app = typer.Typer(no_args_is_help=True, help="Configuration.")
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation planning.")
runs_app = typer.Typer(no_args_is_help=True, help="Run store.")
app.add_typer(data_app, name="data")
app.add_typer(config_app, name="config")
app.add_typer(eval_app, name="eval")
app.add_typer(runs_app, name="runs")

DEFAULT_ROOT = Path.home() / ".infinitune"


def _say(text: str = "") -> None:
    try:
        typer.echo(text)
    except UnicodeEncodeError:                                  # legacy Windows consoles: degrade the arrows, never crash
        typer.echo(text.encode("ascii", "replace").decode("ascii"))


def _emit_json(obj: Any) -> None:
    _say(json.dumps(obj, indent=2, default=str, ensure_ascii=False))


def _load_tokenizer(name: Optional[str]):
    if not name:
        return None
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(name)
    except Exception as exc:                                    # noqa: BLE001
        typer.echo(f"warning: tokenizer {name!r} not loaded ({type(exc).__name__}); token counts will be estimated", err=True)
        return None


@app.command()
def doctor(json_out: bool = typer.Option(False, "--json"), no_probe: bool = typer.Option(False, "--no-probe", help="Skip the speed probes"),
           fix: bool = typer.Option(False, "--fix", help="Print the exact commands that would improve this machine's setup (nothing is installed or changed)")):
    """Measure this machine: memory, device, dtype support, matmul speed, disk."""
    from infinitune.fit.doctor import doctor as run_doctor, fix_suggestions
    m = run_doctor(probe=not no_probe)
    if json_out:
        return _emit_json({**m.to_dict(), **({"fixes": fix_suggestions(m)} if fix else {})})
    _say(m.describe())
    d = m.device
    _say(f"device {d.kind}: bf16 {'works' if d.bf16 else 'not available'}; fp32 {d.tflops_fp32 or 'not measured'} TFLOP/s; numbers from: {d.source}")
    if m.disk_free_bytes is not None:
        _say(f"free disk {m.disk_free_bytes / 1e9:.1f} GB")
    for name, p in m.probes.items():
        if p["status"] != "ok":
            _say(f"probe {name}: {p['status']} {p.get('error', p.get('reason', ''))}")
    for n in m.notes:
        _say(f"note: {n}")
    if fix:
        fixes = fix_suggestions(m)
        _say("\nSuggested fixes (nothing was installed or changed; run what you want yourself):" if fixes else "\nNothing to fix.")
        for f_ in fixes:
            _say(f"  - {f_['issue']}\n      {f_['command']}")


@data_app.command("ingest-media")
def data_ingest_media(paths: List[Path] = typer.Argument(..., help="Video/audio files or folders"), out: Path = typer.Option(..., "--out", help="Output JSONL (a .manifest.json is written beside it)"),
                      mode: str = typer.Option("cpt", help="cpt = {text} windows for continued pre-training; continuation = {prompt, completion} pairs of consecutive windows"),
                      engine: str = typer.Option("auto", help="auto | faster-whisper | transformers"), model: Optional[str] = typer.Option(None, help="Whisper size or model id (default: small)"),
                      language: Optional[str] = typer.Option(None, help="Force a language code, e.g. en"), window_s: float = typer.Option(60.0, help="Longest window of transcript per row (seconds)"),
                      redact_pii: bool = typer.Option(False, "--redact-pii", help="Mask e-mails, phone numbers, card numbers and similar in the transcript"),
                      max_seconds: Optional[float] = typer.Option(None, help="Only the first N seconds of each file"), json_out: bool = typer.Option(False, "--json")):
    """FFmpeg + Whisper: turn video or audio files into training rows (timed transcript windows with their source file hash)."""
    from infinitune.data.media import MediaError, get_transcriber, ingest_media
    try:
        tr = get_transcriber(engine, model, **({"language": language} if language else {}))
        m = ingest_media(paths, out, transcriber=tr, mode=mode, window_s=window_s, redact_pii=redact_pii, max_seconds=max_seconds)
    except (MediaError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1)
    if json_out:
        _emit_json(m)
        return
    for f in m["files"]:
        _say(f"{f['status']:<8} {Path(f['file']).name}: " + (f"{f.get('audio_seconds')} s audio, {f.get('kept_segments')}/{f.get('segments')} segments kept, {f.get('records')} rows"
                                                         if f["status"] == "ok" else str(f.get("reason"))))
    _say(f"{m['records']} rows -> {out} ({m['audio_seconds']:.0f} s of audio; dropped segments {m['dropped'] or 'none'}); manifest {out}.manifest.json")
    raise typer.Exit(0 if any(f["status"] == "ok" for f in m["files"]) else 2)


@data_app.command("inspect")
def data_inspect(path: str, expect: Optional[str] = typer.Option(None, help="Force a canonical format instead of detecting"), limit: Optional[int] = typer.Option(5000, help="Rows to read"),
                 max_seq: Optional[int] = typer.Option(None, help="Check truncation against this length"), tokenizer: Optional[str] = typer.Option(None, help="Model id for exact token counts"),
                 json_out: bool = typer.Option(False, "--json")):
    """Detect the format of PATH (file, folder or hf://dataset) and report problems before any training."""
    from infinitune.data.pipeline import profile_source
    r = profile_source(path, limit=limit, expect=expect, tokenizer=_load_tokenizer(tokenizer), max_seq_length=max_seq)
    if json_out:
        _emit_json(r)
    else:
        _say(f"Source     {r['source']}")
        if r["status"] in ("error", "empty", "unsupported"):
            _say(f"Result     {r['status']}: {r.get('error') or ''}")
        if "detection" in r:
            d = r["detection"]
            _say(f"Format     {d['canonical']} ({d['format']}) status {d['status']} confidence {d['confidence']:.0%}")
            for e in d["evidence"]:
                _say(f"           evidence: {e}")
            for q in d["questions"]:
                _say(f"           question: {q}")
        if r["status"] == "ok":
            _say(f"Rows       {r['n_rows']:,} usable; {r['dlq_read']['rejected'] + r['dlq_normalize']['rejected']} set aside")
            for k, v in r["profile"].items():
                _say(f"  {k:22s} {v}")
            for w in r["inspection"].get("warnings", []):
                _say(f"  [{w['severity']}] {w['message']}" + (f" -> {w['fix']}" if w.get("fix") else ""))
    raise typer.Exit(0 if r["status"] == "ok" else 2)


@app.command()
def check(config: Path, data: Optional[str] = typer.Option(None, help="Dataset path to measure (defaults to dataset.name when it is a local path)"),
          machine: Optional[str] = typer.Option(None, help="'local' (default), a catalog id such as t4, l4, a100_40, m4 (add --ram-gb), or cpu"),
          ram_gb: Optional[float] = typer.Option(None, help="RAM for a what-if machine"), offline: bool = typer.Option(False, help="Do not contact the Hub for config.json"),
          tokenizer: Optional[str] = typer.Option(None), json_out: bool = typer.Option(False, "--json")):
    """Will this config run on this machine? Prints a verdict, the biggest consumers, ranked fixes and bottlenecks."""
    from infinitune.config import ConfigError, resolve
    from infinitune.data.pipeline import profile_source
    from infinitune.fit.check import UnknownModel, resolve_machine, run_check
    try:
        res = resolve(config)
    except ConfigError as exc:
        _say("Config is not valid:")
        for i in exc.issues:
            _say(f"  {i['path'] or '<root>'}: {i['message']}" + (f" (did you mean '{i['suggestion']}'?)" if i.get("suggestion") else ""))
        raise typer.Exit(2)
    except (OSError, ValueError) as exc:
        typer.echo(f"cannot read {config}: {exc}", err=True)
        raise typer.Exit(1)
    source = data or (res.data["dataset"]["name"] if Path(res.data["dataset"]["name"]).exists() else None)
    profile = None
    if source:
        pr = profile_source(source, limit=5000, tokenizer=_load_tokenizer(tokenizer), max_seq_length=res.data["model"]["max_seq_length"])
        if pr["status"] == "ok":
            profile = pr["profile"]
        else:
            typer.echo(f"note: data at {source} was not profiled ({pr['status']}: {pr.get('error') or 'see `data inspect`'}); memory is estimated without data lengths", err=True)
    try:
        if machine in (None, "local"):
            spec: Any = None
        elif machine == "cpu":
            spec = {"cpu_ram_gb": ram_gb or 16}
        else:
            spec = {"id": machine, "ram_gb": ram_gb}
        mach = resolve_machine(spec)
        out = run_check(res.data, profile=profile, machine=mach, allow_network=not offline)
    except (UnknownModel, KeyError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1)
    if json_out:
        _emit_json(out)
    else:
        _say(out["text"])
    raise typer.Exit(2 if out["advice"]["verdict"] == "WONT_RUN" else 0)


@config_app.command("validate")
def config_validate(config: Path):
    """Validate a config (v1 files are migrated in memory; nothing is rewritten)."""
    from infinitune.config import ConfigError, resolve
    try:
        res = resolve(config)
    except ConfigError as exc:
        for i in exc.issues:
            _say(f"{i['path'] or '<root>'}: {i['message']}" + (f" (did you mean '{i['suggestion']}'?)" if i.get("suggestion") else ""))
        raise typer.Exit(2)
    for c in res.changes:
        _say(f"migrated: {c}")
    for w in res.warnings:
        _say(f"warning: {w}")
    _say(f"ok: config hash {res.config_hash}")


@config_app.command("explain")
def config_explain(config: Path, only: Optional[str] = typer.Option(None, help="Only fields under this dotted prefix"), json_out: bool = typer.Option(False, "--json")):
    """Show every setting, its value, which layer set it, and what it does."""
    from infinitune.config import explain, resolve
    rows = explain(resolve(config), only=only)
    if json_out:
        return _emit_json(rows)
    for r in rows:
        _say(f"{r['path']:42s} {str(r['value'])[:36]:36s} [{r['source']}]{' live' if r['live'] else ''}  {r['help']}")


@config_app.command("schema")
def config_schema():
    """Print the JSON Schema of the configuration."""
    from infinitune.config import json_schema
    _emit_json(json_schema())


@eval_app.command("plan")
def eval_plan(config: Path, canonical: Optional[str] = typer.Option(None, help="Canonical data type if already known"), json_out: bool = typer.Option(False, "--json")):
    """Which metrics apply to this task, which one is primary, and why each other one does not."""
    from infinitune.config import resolve
    from infinitune.eval.planner import derive_profile, plan_evals
    res = resolve(config)
    plan = plan_evals(derive_profile(res.data, None, canonical=canonical), mode=res.data["evaluation"]["mode"])
    if json_out:
        return _emit_json(plan.to_dict())
    _say(f"Primary    {plan.primary}  (alternative: {plan.primary_alternative})")
    _say(f"Guardrails {', '.join(plan.guardrails) or '-'}")
    for bucket in ("recommended", "optional", "not_applicable", "unavailable"):
        items = plan.group(bucket)
        if items:
            _say(f"{bucket.replace('_', ' ').title()}")
            for m in items:
                _say(f"  {m.id:22s} {m.reason}")
    for w in plan.warnings:
        _say(f"warning: {w}")


@app.command()
def probe(config: Path, steps: int = typer.Option(3, help="Real optimizer steps to run"), max_rows: int = typer.Option(200, help="Rows to read for the probe"),
          offline: bool = typer.Option(False, help="Do not contact the Hub for config.json"), json_out: bool = typer.Option(False, "--json")):
    """Run a few REAL steps in a child process, compare peak memory with the estimate, and record it so `check` becomes calibrated for this machine."""
    from infinitune.config import ConfigError, resolve
    from infinitune.fit.probe import default_log, probe as run_probe
    try:
        resolve(config)
        import yaml
        raw = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    except ConfigError as exc:
        _say("Config is not valid: " + "; ".join(f"{i['path'] or '<root>'}: {i['message']}" for i in exc.issues))
        raise typer.Exit(2)
    except (OSError, ValueError) as exc:
        typer.echo(f"cannot read {config}: {exc}", err=True)
        raise typer.Exit(1)
    res = run_probe(raw, steps=steps, max_rows=max_rows, log=default_log(), allow_network=not offline)
    if json_out:
        _emit_json(res)
    elif res["status"] == "ok":
        _say(f"estimated {res['predicted_gb']:.2f} GB, measured {res['measured_gb']:.2f} GB (ratio {res['ratio']:.2f}); step {res['step_seconds_median']:.2f}s, {res['tokens_per_second']:.0f} tokens/s")
        _say(f"calibration for this machine: n={res['calibration']['n']}, scale {res['calibration']['scale']:.2f}; logged to {default_log()}")
    else:
        _say(f"probe failed: {res['reason']}")
    raise typer.Exit(0 if res["status"] == "ok" else 2)


@app.command()
def ui(root: Path = typer.Option(DEFAULT_ROOT, help="Where runs and uploads live"), port: int = 8765, host: str = "127.0.0.1",
       allow_remote: bool = typer.Option(False, help="Allow a non-loopback address (trusted networks only)"), open_browser: bool = typer.Option(True, "--open/--no-open"),
       serving_url: Optional[str] = typer.Option(None, help="Loopback address of `infinitune serve` (e.g. http://127.0.0.1:8000) to enable the Playground"),
       serving_key: Optional[str] = typer.Option(None, envvar="INFINITUNE_API_KEY", help="API key of that server, if it needs one"),
       results: List[Path] = typer.Option([], "--results", help="Folder, zip or file of results for the Results page (repeatable; default: ./reports)")):
    """Start the local web UI (and the Results page at /results). Prints a one-time link containing this launch's access token."""
    from infinitune.service.app import serve
    serve(root, host=host, port=port, allow_remote=allow_remote, open_browser=open_browser, serving_url=serving_url, serving_key=serving_key,
          results_dirs=[str(p) for p in results] or None)


results_app = typer.Typer(no_args_is_help=True, help="Results dashboard: read result files and build a shareable page.")
app.add_typer(results_app, name="results")


@results_app.command("build")
def results_build(paths: List[Path] = typer.Argument(None, help="Folders, zips or files of results (default: ./reports)"),
                  out: Path = typer.Option(Path("infinitune_results.html"), "--out", help="Self-contained HTML file to write"),
                  json_out: Optional[Path] = typer.Option(None, "--json", help="Also write the data bundle as JSON")):
    """Write the Results page as ONE self-contained HTML file (data, styles and scripts inside): open it in any browser, email it, no server needed."""
    from infinitune.results import build_bundle, default_roots
    from infinitune.results.rows import RowStore
    from infinitune.results.static_export import write_static
    roots = [str(p) for p in paths] if paths else [str(p) for p in default_roots()]
    if not roots:
        typer.echo("no results found: pass a folder, zip or file (default is ./reports)", err=True)
        raise typer.Exit(1)
    files: dict = {}
    bundle = build_bundle(roots, row_files=files)
    bundle["rows"] = RowStore(bundle["tests"], files).offline()      # no server offline: all scores and a few answers go inside
    write_static(bundle, out)
    if json_out:
        json_out.write_text(json.dumps(bundle, default=str), encoding="utf-8")
    n_rows = sum(len(t["rows"]) for t in bundle["tables"].values())
    _say(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB): {len(bundle['tables'])} tables, {n_rows} rows, {len(bundle['facts'])} headline numbers from {len(bundle['sources'])} files")
    for w in bundle["warnings"][:20]:
        _say(f"  warning: {w}")


@results_app.command("summary")
def results_summary(paths: List[Path] = typer.Argument(None, help="Folders, zips or files of results (default: ./reports)"),
                    json_out: bool = typer.Option(False, "--json")):
    """Print each test's verdict, then the headline numbers (facts) the dashboard computes. --json: the numbers with the files they came from."""
    from infinitune.results import build_bundle, default_roots
    roots = [str(p) for p in paths] if paths else [str(p) for p in default_roots()]
    bundle = build_bundle(roots)
    if json_out:
        _emit_json({k: {**v, "sources": [bundle["sources"][i]["path"] for i in v["sources"]]} for k, v in bundle["facts"].items()})
        return
    for t in bundle["tests"]:
        _say(f"{t['name']}: {t['verdict']['label']}")
        _say(f"    {t['summary']}")
    _say("")
    for k, v in bundle["facts"].items():
        val = v["value"]
        shown = f"{v['k']} of {v['n']}" if "k" in v else (f"{v['lo']:.4g} to {v['hi']:.4g}" if "lo" in v else (f"{val:.4g}" if isinstance(val, float) else str(val)))
        _say(f"{k:24s} {shown:>18s}  {v['label']}")
    missing = sorted(set((bundle["registry"].get("facts") or {})) - set(bundle["facts"]))
    if missing:
        _say("not in the data (not run yet or not loaded): " + ", ".join(missing))


@app.command()
def serve(base_model: str = typer.Argument(..., help="Base model id, e.g. distilgpt2"),
          adapter: List[str] = typer.Option([], "--adapter", "-a", help="NAME=PATH to an exported adapter bundle (repeatable); the first is the promoted one"),
          canary: Optional[str] = typer.Option(None, help="NAME of a candidate adapter to canary"), canary_pct: float = typer.Option(0.0, help="Share of traffic (0-100) sent to the canary"),
          shadow: bool = typer.Option(False, help="Mirror requests to the candidate and discard its answers"),
          api_key: Optional[str] = typer.Option(None, envvar="INFINITUNE_API_KEY", help="Require this bearer key on /v1/*"),
          feedback_dir: Optional[Path] = typer.Option(None, help="Collect feedback events at POST /v1/feedback into this directory (PII is redacted on the way in)"),
          backend_kind: str = typer.Option("peft", "--backend", help="peft (in-process reference engine); vllm, llama.cpp, trtllm (trtllm-serve) or triton (Triton + TensorRT-LLM) drive a running server (triton/trtllm never run against real servers); simulated = no model, for load-test checks"),
          server_url: Optional[str] = typer.Option(None, help="With --backend vllm|llama.cpp: the engine's base URL, e.g. http://127.0.0.1:8001"),
          server_model: Optional[str] = typer.Option(None, help="With a remote backend: what that server calls the base model (default: the BASE_MODEL argument)"),
          host: str = "127.0.0.1", port: int = 8000, device: str = "cpu", max_batch: int = 8,
          dtype: Optional[str] = typer.Option(None, help="PEFT engine weights: float32 | float16 | bfloat16 (default: float16 on cuda, else float32)"),
          max_inflight: int = typer.Option(256, help="Requests in flight (queued or running) before the API answers 429"),
          max_seq_length: int = typer.Option(512, help="PEFT engine: longest prompt kept (tokens)")):
    """Serve adapters through an OpenAI-compatible API (reference PEFT engine: correct, not fast; or a remote engine; or the simulated engine for load-test checks)."""
    import uvicorn
    from infinitune.serve import AdapterRouter, create_serving_app
    from infinitune.serve.backend import AdapterRejected
    pairs = []
    for a in adapter:
        if "=" not in a:
            typer.echo(f"--adapter must look like NAME=PATH, got {a!r}", err=True)
            raise typer.Exit(1)
        name, path = a.split("=", 1)
        pairs.append((name, path))
    if not pairs:
        typer.echo("at least one --adapter NAME=PATH is required", err=True)
        raise typer.Exit(1)
    if host not in ("127.0.0.1", "localhost", "::1") and not api_key:
        typer.echo("refusing a non-loopback bind without --api-key", err=True)
        raise typer.Exit(1)
    if backend_kind == "peft":
        from infinitune.serve.peft_backend import PeftBackend
        backend = PeftBackend(base_model, device=device, dtype=dtype or ("float16" if device == "cuda" else "float32"), max_seq_length=max_seq_length)
    elif backend_kind in ("vllm", "llama.cpp", "trtllm"):
        if not server_url:
            typer.echo(f"--backend {backend_kind} needs --server-url", err=True)
            raise typer.Exit(1)
        from infinitune.serve.remote_backends import LlamaCppBackend, VllmBackend
        from infinitune.serve.trt_backends import TrtllmServeBackend
        cls = {"vllm": VllmBackend, "llama.cpp": LlamaCppBackend, "trtllm": TrtllmServeBackend}[backend_kind]
        backend = cls(server_url, base_model=base_model, base_model_alias=server_model, workers=max_inflight)
    elif backend_kind == "triton":
        if not server_url:
            typer.echo("--backend triton needs --server-url", err=True)
            raise typer.Exit(1)
        from infinitune.serve.trt_backends import TritonTrtllmBackend
        backend = TritonTrtllmBackend(server_url, base_model=base_model, triton_model=server_model or "ensemble", workers=max_inflight)
    elif backend_kind == "simulated":
        from infinitune.serve.sim_backend import SimBackend
        backend = SimBackend()
        typer.echo("SIMULATED engine: no model runs; numbers describe its cost model only (for load-test checks)", err=True)
    else:
        typer.echo(f"unknown --backend {backend_kind!r}: use peft, vllm, llama.cpp, trtllm, triton or simulated", err=True)
        raise typer.Exit(1)
    try:
        for name, path in pairs:
            backend.apply_adapter(name, path, pin=(name == pairs[0][0]))
    except AdapterRejected as exc:
        typer.echo(f"adapter rejected: {exc}", err=True)
        raise typer.Exit(2)
    router = AdapterRouter(pairs[0][0], candidate=canary, canary_pct=canary_pct, shadow=shadow)
    fb = None
    if feedback_dir:
        from infinitune.feedback.store import FeedbackStore
        fb = FeedbackStore(feedback_dir, redact=True)
    uvicorn.run(create_serving_app(backend, router, api_key=api_key, max_batch=max_batch, feedback=fb, max_inflight=max_inflight), host=host, port=port,
                log_level="warning", backlog=4096)


@runs_app.command("list")
def runs_list(root: Path = typer.Option(DEFAULT_ROOT / "runs"), state: Optional[str] = None):
    from infinitune.store import RunStore
    store = RunStore(root)
    rows = store.list_runs(state=state)
    for r in rows:
        _say(f"{r['run_id']}  {r['state']:10s} {r['name']}")
    if not rows:
        _say("no runs")
    store.close()


@runs_app.command("show")
def runs_show(run_id: str, root: Path = typer.Option(DEFAULT_ROOT / "runs")):
    from infinitune.store import RunNotFound, RunStore
    store = RunStore(root)
    try:
        _emit_json({"run": store.get(run_id), "last_events": store.log(run_id).read()[-10:]})
    except RunNotFound:
        typer.echo(f"no such run {run_id!r}", err=True)
        raise typer.Exit(1)
    finally:
        store.close()


def _load_raw(config: Path) -> Dict[str, Any]:
    import yaml
    from infinitune.config import ConfigError, resolve
    try:
        resolve(config)
        return yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    except ConfigError as exc:
        _say("Config is not valid: " + "; ".join(f"{i['path'] or '<root>'}: {i['message']}" for i in exc.issues))
        raise typer.Exit(2)
    except (OSError, ValueError) as exc:
        typer.echo(f"cannot read {config}: {exc}", err=True)
        raise typer.Exit(1)


@app.command()
def train(config: Path, root: Path = typer.Option(DEFAULT_ROOT, help="Where runs live"), name: Optional[str] = typer.Option(None, help="Run name"),
          resume: Optional[str] = typer.Option(None, help="Run id to resume from its latest checkpoint (config is taken from that run)"),
          offline: bool = typer.Option(False, help="Do not contact the Hub for config.json during the fit check"), json_out: bool = typer.Option(False, "--json")):
    """Fit-check, then train for real in this process. Ctrl+C ends the run as failed; `--resume RUN_ID` continues it from its newest periodic checkpoint (training.save_checkpoints.save_every_steps)."""
    from infinitune.config import resolve
    from infinitune.fit.check import resolve_machine, run_check
    from infinitune.store import RunStore
    from infinitune.train.executor import execute_run
    store = RunStore(Path(root) / "runs")
    try:
        if resume:
            rid = resume
            if store.get(rid)["state"] in ("failed", "stopped", "paused"):
                store.transition(rid, "queued", "resumed from the command line")
            summary = execute_run(store, rid, resume=True)
        else:
            raw = _load_raw(config)
            res = resolve(raw=raw)
            chk = run_check(raw, machine=resolve_machine(None), allow_network=not offline)
            adv = chk["advice"]
            if res.data["fit"]["mode"] == "block" and adv["verdict"] == "WONT_RUN":
                _say(chk["text"])
                _say("\nNot starting: the fit check says this will not run here (set fit.mode: warn to override).")
                raise typer.Exit(2)
            rid = store.create_run(res.data, name=name)
            for st in ("validating", "fit_check", "queued"):
                store.transition(rid, st)
            _say(f"run {rid}: {adv['verdict']} - training...")
            summary = execute_run(store, rid)
    except KeyboardInterrupt:
        store.request_stop(rid)
        _say(f"interrupted; resume with: infinitune train --resume {rid}")
        raise typer.Exit(130)
    finally:
        pass
    if json_out:
        _emit_json({"run_id": rid, "state": store.get(rid)["state"], "summary": summary})
    elif summary.get("status") == "ok":
        _say(f"done: {summary['steps']} steps, loss {summary['first_loss']:.3f} -> {summary['last_loss']:.3f}, {summary['tokens_per_second']:.0f} tokens/s, "
             f"peak {summary['peak_rss_gb']} GB (measured), state {store.get(rid)['state']}; run dir {store.path(rid)}")
    else:
        _say(f"run {rid} ended as {store.get(rid)['state']}: {summary.get('reason')}")
    store.close()
    raise typer.Exit(0 if summary.get("status") == "ok" else 2)


@app.command()
def cycle(config: Path, eval: Optional[Path] = typer.Option(None, "--eval", help="Trusted evaluation rows that never train the model (strongly recommended)"),
          root: Path = typer.Option(DEFAULT_ROOT, help="Where runs and the registry live"), min_n: int = typer.Option(200, help="Fewest evaluation rows the gate accepts"),
          superiority: bool = typer.Option(False, help="Require a significant improvement, not just non-inferiority"), margin: float = typer.Option(0.0, help="Allowed loss in the primary metric"),
          max_eval_rows: int = typer.Option(200), manual_promote: bool = typer.Option(False, help="Promote even if the gate refuses (recorded as manual)"), json_out: bool = typer.Option(False, "--json")):
    """Train a candidate, score it and the incumbent on the same trusted rows, and promote only if the gate allows it."""
    from infinitune.config import resolve
    from infinitune.eval.gate import GateConfig, ModelRegistry
    from infinitune.store import RunStore
    from infinitune.train.cycle import run_cycle
    from infinitune.train.executor import load_records
    raw = _load_raw(config)
    res = resolve(raw=raw)
    store = RunStore(Path(root) / "runs")
    reg_path = Path(root) / "registry.json"
    try:
        records = load_records(res.data)[0]
        eval_records = load_records({**res.data, "dataset": {**res.data["dataset"], "name": str(eval)}})[0] if eval else None
        if eval_records is None:
            _say("note: no --eval set given, so the run's own dev split is used; a trusted set that never trains the model catches poisoned data better")
        out = run_cycle(store, ModelRegistry.load(reg_path), res.data, records=records, gate=GateConfig(primary="auto", min_n=min_n, require_improvement=superiority,
                        noninferiority_margin=margin), eval_records=eval_records, max_eval_rows=max_eval_rows, registry_path=reg_path, manual_promote=manual_promote)
    finally:
        store.close()
    if json_out:
        _emit_json(out.to_dict())
    else:
        _say(f"{out.version or '-'} vs {out.incumbent}: candidate {out.candidate_score if out.candidate_score is not None else 'n/a'}, incumbent {out.incumbent_score if out.incumbent_score is not None else 'n/a'}")
        _say(("PROMOTED: " if out.promoted else "NOT promoted: ") + out.reason)
    raise typer.Exit(0 if out.ok else 2)


registry_app = typer.Typer(no_args_is_help=True, help="Model registry (promoted version, history).")
app.add_typer(registry_app, name="registry")


@registry_app.command("show")
def registry_show(root: Path = typer.Option(DEFAULT_ROOT), json_out: bool = typer.Option(False, "--json")):
    from infinitune.eval.gate import ModelRegistry
    reg = ModelRegistry.load(Path(root) / "registry.json")
    if json_out:
        return _emit_json(reg.to_dict())
    _say(f"promoted: {reg.promoted or 'none (the base model is the incumbent)'}")
    for v, m in reg.versions.items():
        _say(f"  {v}{' *' if v == reg.promoted else ''}  base {m['base_model']}  metrics {m['metrics']}")


@registry_app.command("promote")
def registry_promote(version: str, reason: str = typer.Option(..., help="Why the gate is being overridden (written to the audit trail)"), root: Path = typer.Option(DEFAULT_ROOT)):
    from infinitune.eval.gate import ModelRegistry
    path = Path(root) / "registry.json"
    reg = ModelRegistry.load(path)
    try:
        reg.promote(version, None, manual=True, actor="cli:" + reason[:200])
    except (KeyError, PermissionError) as exc:
        typer.echo(f"not promoted: {exc}", err=True)
        raise typer.Exit(2)
    reg.save(path)
    _say(f"promoted {version} (manual)")


@registry_app.command("rollback")
def registry_rollback(reason: str = typer.Option("", help="Why"), root: Path = typer.Option(DEFAULT_ROOT)):
    from infinitune.eval.gate import ModelRegistry
    path = Path(root) / "registry.json"
    reg = ModelRegistry.load(path)
    try:
        prev = reg.rollback(reason)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2)
    reg.save(path)
    _say(f"rolled back to {prev}")


@app.command("export")
def export_cmd(source: str = typer.Argument(..., help="A run id (its final checkpoint) or a registry version (e.g. v1)"), out: Path = typer.Option(..., help="Output directory"),
               merged: bool = typer.Option(False, help="Also merge the adapter into the base weights (Transformers safetensors)"),
               gguf: Optional[str] = typer.Option(None, help="With --merged: also convert to GGUF with this outtype (needs LLAMA_CPP_DIR), e.g. q8_0"),
               root: Path = typer.Option(DEFAULT_ROOT)):
    """Write a verified adapter bundle (manifest + SHA-256 per file), optionally merged weights and a GGUF file."""
    from infinitune.eval.gate import ModelRegistry
    from infinitune.export.adapter import export_adapter, verify_adapter
    from infinitune.export.merged import export_merged, gguf_plan, run_gguf
    from infinitune.store import RunNotFound, RunStore
    reg = ModelRegistry.load(Path(root) / "registry.json")
    if source in reg.versions and reg.versions[source].get("adapter_path"):
        bundle_src = Path(reg.versions[source]["adapter_path"])
        import shutil
        out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(bundle_src, out / "adapter", dirs_exist_ok=True)
    else:
        import yaml
        store = RunStore(Path(root) / "runs")
        try:
            d = store.path(source)
            summary = json.loads((d / "summary.json").read_text(encoding="utf-8")) if (d / "summary.json").is_file() else {}
            cfg = yaml.safe_load((d / "config.resolved.yaml").read_text(encoding="utf-8"))
            export_adapter(d / "checkpoints" / "final", out / "adapter", base_model=cfg["model"]["name"], base_revision=cfg["model"].get("revision"),
                           template_hash=summary.get("template_hash"), config=cfg, provenance=summary.get("provenance"))
        except (RunNotFound, FileNotFoundError) as exc:
            typer.echo(f"cannot export {source!r}: {exc}", err=True)
            raise typer.Exit(1)
        finally:
            store.close()
    problems = verify_adapter(out / "adapter")
    if problems:
        typer.echo("bundle failed verification: " + "; ".join(problems), err=True)
        raise typer.Exit(2)
    _say(f"adapter bundle verified: {out / 'adapter'}")
    if merged or gguf:
        info = export_merged(out / "adapter", out / "merged", overwrite=True)
        _say(f"merged weights: {out / 'merged'} (max logit difference vs adapter model {info['max_logit_diff_vs_adapter']:.1e})")
        if gguf:
            res = run_gguf(gguf_plan(out / "merged", out / "model.gguf", outtype=gguf))
            _say(f"gguf: {res['status']}" + (f" - {res.get('reason')}" if res["status"] != "ok" else f" {res['out_file']}"))
            if res["status"] != "ok":
                raise typer.Exit(2)


@app.command()
def reproduce(run_id: str, root: Path = typer.Option(DEFAULT_ROOT), json_out: bool = typer.Option(False, "--json")):
    """Re-run a finished run from its recorded config in a new run and compare the numbers. Differences are reported, never hidden."""
    import yaml
    from infinitune.store import RunNotFound, RunStore
    from infinitune.train.executor import execute_run
    store = RunStore(Path(root) / "runs")
    try:
        d = store.path(run_id)
        old = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        cfg = yaml.safe_load((d / "config.resolved.yaml").read_text(encoding="utf-8"))
    except (RunNotFound, FileNotFoundError) as exc:
        store.close()
        typer.echo(f"cannot reproduce {run_id!r}: {exc}", err=True)
        raise typer.Exit(1)
    if old.get("status") != "ok":
        store.close()
        typer.echo(f"run {run_id} did not finish OK ({old.get('reason')}); there is nothing to reproduce", err=True)
        raise typer.Exit(1)
    rid = store.create_run(cfg, name=f"reproduce-{run_id[:8]}")
    for st in ("validating", "fit_check", "queued"):
        store.transition(rid, st)
    new = execute_run(store, rid)
    store.close()
    keys = ("first_loss", "last_loss", "dev_loss", "dev_accuracy", "steps", "trainable_params")
    diffs = {k: {"original": old.get(k), "reproduced": new.get(k)} for k in keys if old.get(k) != new.get(k)}
    res = {"original": run_id, "reproduction": rid, "identical": not diffs, "differences": diffs,
           "note": "bitwise equality is only expected on the same device, library versions and seed; CPU runs are normally identical, GPU runs may differ in the last digits"}
    if json_out:
        _emit_json(res)
    else:
        _say("reproduced identically" if not diffs else "differences: " + json.dumps(diffs, default=str))
        _say(res["note"])
    raise typer.Exit(0 if not diffs else 2)


SAMPLE_ROWS = [
    ("The staff were warm and the soup arrived hot and fast.", "positive"), ("Cold food, a long wait, and nobody apologised.", "negative"),
    ("Great value, I would happily come back next week.", "positive"), ("The room smelled of smoke and the bed was lumpy.", "negative"),
    ("Clear instructions and it worked the first time.", "positive"), ("It broke after two days and support never replied.", "negative"),
]


@app.command()
def quickstart(directory: Path = typer.Option(Path("infinitune-quickstart"), help="Where to write the example files")):
    """Write a tiny example dataset (invented text) and config, then run `check` on them."""
    directory.mkdir(parents=True, exist_ok=True)
    csv = directory / "reviews.csv"
    lines = ["text,sentiment"]
    for i in range(40):
        t, s = SAMPLE_ROWS[i % len(SAMPLE_ROWS)]
        lines.append(f'"{t} (#{i})",{s}')
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = directory / "config.yaml"
    cfg.write_text(f"schema_version: 2\nmodel:\n  name: Qwen/Qwen2.5-0.5B-Instruct\n  precision: fp32\n  max_seq_length: 256\ndataset:\n  name: {csv.as_posix()}\ntraining:\n  batch_size: 4\n", encoding="utf-8")
    _say(f"wrote {csv} and {cfg}\n")
    check(cfg, data=str(csv), machine=None, ram_gb=None, offline=False, tokenizer=None, json_out=False)


@app.command("loadtest")
def loadtest_cmd(url: str = typer.Argument(..., help="Base URL of any OpenAI-compatible server: infinitune serve, vLLM, llama.cpp, trtllm-serve"),
                 model: str = typer.Option("promoted", help="The model / adapter name to request"), prompts: Optional[Path] = typer.Option(None, help="A text file, one prompt per line (default: built-in short prompts)"),
                 levels: str = typer.Option("0.5,1,2,4,8,16,32", help="Offered request rates, ascending (req/s)"), duration: float = typer.Option(30.0, help="Seconds per level"),
                 warmup: float = typer.Option(5.0, help="Seconds at the start of each level not counted"), max_tokens: int = typer.Option(128),
                 slo_p95_ms: float = typer.Option(2000.0), slo_ttft_p95_ms: Optional[float] = typer.Option(None), max_error_rate: float = typer.Option(0.01),
                 no_stream: bool = typer.Option(False, "--no-stream", help="Non-streaming requests (no time to first token)"), chat: bool = typer.Option(False, "--chat", help="Use /v1/chat/completions"),
                 no_ignore_eos: bool = typer.Option(False, "--no-ignore-eos", help="Let outputs stop at end-of-sequence (output length then varies)"),
                 api_key: Optional[str] = typer.Option(None, envvar="INFINITUNE_API_KEY"), gpus: int = typer.Option(1, help="GPUs behind the server, for the per-GPU figure"),
                 arrival: str = typer.Option("poisson", help="poisson | uniform"), out: Optional[Path] = typer.Option(None, help="Write the full result JSON here (and a .md beside it)"),
                 json_out: bool = typer.Option(False, "--json")):
    """Fixed-QPS open-loop load test of a running server: latency p50/p95/p99, time to first token, 429/error/timeout rates, and the highest rate that meets a p95 SLO."""
    from infinitune.serve.loadtest import SLO, LoadSpec, render_markdown, sweep
    try:
        lv = sorted(float(x) for x in levels.split(",") if x.strip())
    except ValueError:
        typer.echo("--levels must be comma-separated numbers", err=True)
        raise typer.Exit(1)
    plist = [l.strip() for l in prompts.read_text(encoding="utf-8").splitlines() if l.strip()] if prompts else \
        [f"Write two sentences about topic number {i}: why it matters and one common mistake people make." for i in range(32)]
    spec = LoadSpec(url=url, prompts=plist, model=model, duration_s=duration, warmup_s=warmup, max_tokens=max_tokens, stream=not no_stream, chat=chat,
                    ignore_eos=not no_ignore_eos, api_key=api_key, arrival=arrival, timeout_s=max(60.0, slo_p95_ms / 100))
    res = sweep(spec, lv, SLO(p95_latency_ms=slo_p95_ms, max_error_rate=max_error_rate, p95_ttft_ms=slo_ttft_p95_ms), gpus=gpus,
                on_level=lambda r: _say(f"{r['qps']:g} req/s: p95 {r['latency_ms']['p95']} ms, errors {r['error_rate']} -> {r['slo']['verdict']}"))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        out.with_suffix(".md").write_text(render_markdown(res), encoding="utf-8")
    if json_out:
        _emit_json(res)
    else:
        typer.echo(render_markdown(res))
    raise typer.Exit(0 if res["max_qps_at_slo"] is not None else 2)


@app.command("capacity")
def capacity_cmd(model: str = typer.Argument(..., help="Model id or local folder (its config.json gives the architecture)"), gpu: str = typer.Option("t4", help="Catalog GPU id, e.g. t4, l4, a100_80"),
                 prompt_tokens: int = typer.Option(256), output_tokens: int = typer.Option(128), slo_p95_ms: float = typer.Option(2000.0),
                 slo_ttft_p95_ms: Optional[float] = typer.Option(None), dtype: str = typer.Option("fp16", help="Weight precision: fp16 | bf16 | fp8 | int8 | int4"),
                 gpu_mem_util: float = typer.Option(0.9, help="Share of GPU memory the engine may use (vLLM --gpu-memory-utilization)"),
                 max_num_seqs: int = typer.Option(256, help="Engine limit on sequences in flight"), max_loras: int = typer.Option(1), lora_rank: int = typer.Option(16),
                 calibration: Optional[Path] = typer.Option(None, help="A calibration JSON saved earlier with --save-calibration"),
                 calibrate_from: Optional[Path] = typer.Option(None, help="A load-test result JSON (infinitune loadtest --out, or loadtest_result.json) to calibrate against"),
                 save_calibration: Optional[Path] = typer.Option(None, help="Write the fitted calibration here"),
                 json_out: bool = typer.Option(False, "--json")):
    """Serving capacity ESTIMATE: KV-cache memory, sequences in flight, and requests/s one GPU can serve within a p95 latency SLO."""
    from infinitune.fit.check import UnknownModel, resolve_arch
    from infinitune.serve import capacity as C
    try:
        arch, src, _ = resolve_arch(model)
        w = C.Workload(prompt_tokens, output_tokens, slo_p95_ms, slo_ttft_p95_ms)
        m = C.cost_model_from_hardware(arch, C.gpu_spec(gpu), w, dtype=dtype, gpu_mem_util=gpu_mem_util, max_num_seqs=max_num_seqs, max_loras=max_loras, lora_rank=lora_rank)
        cal = C.Calibration.load(calibration) if calibration else C.Calibration()
        check = None
        if calibrate_from:
            sw = json.loads(calibrate_from.read_text(encoding="utf-8"))
            if sw.get("kind") == "loadtest":                 # a study result: take the first real engine's sweep (direct to the engine when there is one)
                eng = next((e for e in sw.get("engines", []) if e.get("status") == "ok" and not e.get("simulated")), None)
                if eng is None:
                    raise ValueError("the load-test result has no engine that ran a real model")
                sw = (eng.get("paths") or {}).get("direct") or (eng.get("paths") or {}).get("via_infinitune")
            cal, check = C.calibrate(m, w, sw)
            if save_calibration:
                cal.save(save_calibration)
    except (UnknownModel, KeyError, ValueError) as exc:
        typer.echo(str(exc.args[0] if exc.args else exc), err=True)
        raise typer.Exit(1)
    p = C.predict(m, w, cal)
    p["architecture_source"] = src
    if check is not None:
        p["calibration_check"] = check
    if json_out:
        _emit_json(p)
    else:
        typer.echo(C.render_markdown(p))
        if check is not None:
            typer.echo(f"Calibration check: predicted {check['predicted_qps_at_slo']} req/s at the SLO vs measured {check['measured_max_qps_at_slo']} "
                       f"(error {check.get('relative_error')}; uncalibrated error {check.get('uncalibrated_relative_error')}; "
                       f"{'out of sample' if check['independent'] else 'NOT independent'})")
    raise typer.Exit(0 if p["fits"] else 2)


bench_app = typer.Typer(no_args_is_help=True, help="One-command benchmark presets: train, generate on held-out rows, score, compare with the base model.")
app.add_typer(bench_app, name="bench")


@bench_app.command("list")
def bench_list(json_out: bool = typer.Option(False, "--json")):
    """The presets, with their model, size and an honest time note."""
    from infinitune.bench import PRESETS
    rows = [{"id": p.id, "title": p.title, "model": p.model, "steps": p.max_steps, "eval_rows": p.eval_rows, "t4_minutes": p.est_minutes_t4} for p in PRESETS.values()]
    if json_out:
        _emit_json(rows)
        return
    for r in rows:
        _say(f"{r['id']:<18} {r['model']:<22} {r['steps']:>5} steps, {r['eval_rows']:>5} eval rows  | {r['title']}  | T4: {r['t4_minutes']}")


@bench_app.command("run")
def bench_run(preset: str, quick: bool = typer.Option(False, "--quick", help="A few minutes: same code path, far fewer steps and rows. A smoke check, not a result."),
              root: Path = typer.Option(DEFAULT_ROOT, help="Where runs and results live"), device: Optional[str] = typer.Option(None, help="cuda | cpu | mps (default: best available)"),
              precision: Optional[str] = typer.Option(None, help="fp32 | fp16 | bf16 (default: auto; a T4 gets fp16)"),
              seed: int = typer.Option(42, help="Training seed (training rows and randomness). The evaluation rows never change with it."),
              set_: Optional[List[str]] = typer.Option(None, "--set", help="Ablation: change one setting, e.g. --set lora_r=4 (repeatable)"),
              force: bool = typer.Option(False, help="Redo even if a finished result exists"), json_out: bool = typer.Option(False, "--json")):
    """Train a preset and score tuned vs base (and base with worked examples) on held-out rows. Writes result.json and report.md under ROOT/bench/<variant>/."""
    from infinitune.bench import get_preset, run_preset
    from infinitune.bench.presets import apply_overrides, parse_overrides
    try:
        overrides = parse_overrides(set_)
        apply_overrides(get_preset(preset.split(":")[0]), overrides)       # validate names and values before any download
    except (KeyError, ValueError) as exc:
        typer.echo(str(exc.args[0]), err=True)
        raise typer.Exit(1)
    res = run_preset(preset, root=Path(root), quick=quick, device=device, precision=precision, seed=seed, force=force, overrides=overrides)
    if json_out:
        _emit_json(res)
    elif res.get("status") == "ok":
        pc = res["evaluation"].get("paired_comparison") or {}
        _say(f"{res['preset']}: {res['evaluation']['primary_metric']} tuned vs base, paired delta {pc.get('delta_tuned_minus_base', float('nan')):+.4f} "
             f"(95% CI {pc.get('ci95')}); report: {Path(root) / 'bench' / res.get('variant', res['preset']) / 'report.md'}")
    else:
        _say(f"{res['preset']} FAILED: {res.get('reason')}")
    raise typer.Exit(0 if res.get("status") == "ok" else 2)


@bench_app.command("check")
def bench_check(presets: Optional[str] = typer.Option(None, help="Comma-separated preset ids (default: all)"), root: Path = typer.Option(DEFAULT_ROOT)):
    """Preflight in about a minute: environment, GPU mechanics, Hub access, and each preset's data and model files. Run this before a long benchmark."""
    from infinitune.bench.preflight import run_checks
    res = run_checks([s.strip() for s in presets.split(",")] if presets else None, Path(root))
    raise typer.Exit(0 if res["ok"] else 2)


@bench_app.command("ingest")
def bench_ingest(path: Path = typer.Argument(..., help="A results zip from Colab, a folder, or one result.json"), label: str = typer.Option("", help="What changed in this run, in a sentence"),
                 tags: str = typer.Option("", help="Comma-separated tags, e.g. 'baseline,seed2'"), ledger_dir: Path = typer.Option(Path("reports/ledger")),
                 results_md: Path = typer.Option(Path("reports/RESULTS.md")), raw_dir: Optional[Path] = typer.Option(Path("reports/raw"), help="Where the untouched original zip is kept")):
    """Add results to the append-only ledger (reports/ledger/runs.jsonl) and regenerate reports/RESULTS.md. Re-adding the same file does nothing."""
    from infinitune.bench import ledger
    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    res = ledger.ingest(path, ledger_dir, label, tag_list)
    from infinitune.bench import studies
    studies_dir = Path(ledger_dir).parent / "studies"
    gres = studies.ingest_studies(path, studies_dir, label, tag_list)
    if gres["added"] or gres["skipped_duplicates"] or (studies_dir / "index.jsonl").is_file():
        (Path(ledger_dir).parent / "STUDIES.md").write_text(studies.render_studies_md(studies_dir), encoding="utf-8")
        _say(f"studies (gate cycles, training speed): added {len(gres['added'])}, already present {len(gres['skipped_duplicates'])} -> {Path(ledger_dir).parent / 'STUDIES.md'}")
    res["added"] = res["added"] + gres["added"]                     # so the raw-zip manifest also lists the gate entries
    kept = ledger.archive_raw(Path(path), raw_dir, label, tag_list, res) if raw_dir else None
    if kept:
        _say(f"original zip kept as {kept}")
    n = ledger.regenerate(ledger_dir, results_md)
    _say(f"ledger: added {len(res['added'])}, already present {len(res['skipped_duplicates'])}; {n} entries in total -> {results_md}")


@bench_app.command("ledger")
def bench_ledger(ledger_dir: Path = typer.Option(Path("reports/ledger")), results_md: Path = typer.Option(Path("reports/RESULTS.md")),
                 rescore: str = typer.Option("", help="Task whose saved outputs are scored again with the current scorer, e.g. gsm8k; the changes go to corrections.jsonl"),
                 reason: str = typer.Option("", help="Why (required with --rescore; printed in RESULTS.md)")):
    """Regenerate reports/RESULTS.md from the ledger."""
    from infinitune.bench import ledger
    if rescore:
        if not reason:
            raise typer.BadParameter("--rescore needs --reason")
        _say(f"{len(ledger.rescore(ledger_dir, rescore, reason))} runs corrected -> {Path(ledger_dir) / ledger.CORRECTIONS}")
    _say(f"{ledger.regenerate(ledger_dir, results_md)} entries -> {results_md}")


@bench_app.command("campaign")
def bench_campaign(names: str = typer.Argument("core", help="Comma-separated campaign names: core, seeds, ablations, qlora, scale; studies: gate, gate-confirm, throughput, serving, loadtest"), root: Path = typer.Option(DEFAULT_ROOT),
                   quick: bool = typer.Option(False, "--quick"), device: Optional[str] = typer.Option(None), precision: Optional[str] = typer.Option(None),
                   budget_minutes: Optional[float] = typer.Option(None, help="Stop starting new runs after this many minutes (a running one is not interrupted)"),
                   list_only: bool = typer.Option(False, "--list", help="Print the runs and the estimated time, then stop"), force: bool = typer.Option(False)):
    """Run a named batch of benchmark runs in priority order. Finished runs are skipped, so after a disconnect just start it again."""
    import time as _time
    from infinitune.bench import run_preset
    from infinitune.bench.campaigns import get_campaign, total_minutes
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    studies = [n for n in wanted if n in ("gate", "gate-confirm", "throughput", "serving", "loadtest")]            # the studies have their own commands; naming them here runs them with default settings
    try:
        items = [it for n in wanted if n not in studies for it in get_campaign(n)]
    except KeyError as exc:
        typer.echo(str(exc.args[0]), err=True)
        raise typer.Exit(1)
    _say(f"{len(items)} runs, about {total_minutes(items)} min on a T4 (planning estimate from the first measured runs)")
    if list_only:
        for i, it in enumerate(items, 1):
            _say(f"{i:>2}. {it.label()}  (~{it.est_minutes} min)")
        raise typer.Exit(0)
    t0, results = _time.time(), []
    for i, it in enumerate(items, 1):
        if budget_minutes is not None and (_time.time() - t0) / 60 > budget_minutes:
            _say(f"budget of {budget_minutes} min used; not starting {it.label()}")
            results.append({"preset": it.label(), "status": "not_run", "reason": "time budget used"})
            continue
        _say(f"[{i}/{len(items)}] {it.label()}  (elapsed {(_time.time() - t0) / 60:.0f} min)")
        results.append(run_preset(it.preset, root=Path(root), quick=quick, device=device, precision=precision, seed=it.seed, force=force, overrides=it.overrides))
    for r in results:
        _say(f"{r.get('variant', r['preset']):<48} {r['status']:<8} {r.get('reason') or ''}"[:200])
    study_ok = True
    for st in studies:
        _say(f"study {st} (default settings)")
        if st in ("gate", "gate-confirm"):
            from infinitune.bench.gate_cycles import CONFIRM, run_gate_cycles
            sr = run_gate_cycles(Path(root), device=device, precision=precision, quick=quick, budget_minutes=budget_minutes, **(CONFIRM if st == "gate-confirm" else {}))
        elif st == "throughput":
            from infinitune.bench.throughput import run_throughput
            sr = run_throughput(Path(root), device=device, precision=precision, quick=quick)
        elif st == "loadtest":
            from infinitune.bench.load_study import run_load_study
            sr = run_load_study(Path(root), device=device, precision=precision, quick=quick)
        else:
            from infinitune.bench.serving_study import run_serving_study
            sr = run_serving_study(Path(root), device=device, precision=precision, quick=quick)
        _say(f"study {st}: status {sr['status']}; report {Path(root) / 'bench' / sr['name'] / 'report.md'}")
        study_ok = study_ok and sr["status"] in ("ok", "incomplete")
    raise typer.Exit(0 if all(r["status"] in ("ok", "not_run") for r in results) and study_ok else 2)


@bench_app.command("gate")
def bench_gate(root: Path = typer.Option(DEFAULT_ROOT), reps: int = typer.Option(3, help="Cycles per damage level"), seed: int = typer.Option(42),
               margin: float = typer.Option(0.0, help="Non-inferiority margin: accuracy points a new model may lose and still be promoted. A sweep over other margins is computed offline either way."),
               quick: bool = typer.Option(False, "--quick", help="A smoke check: a dozen steps, 40 trusted rows, one cycle per level. Not a result."),
               device: Optional[str] = typer.Option(None), precision: Optional[str] = typer.Option(None),
               budget_minutes: Optional[float] = typer.Option(None, help="Stop starting new cycles after this many minutes")):
    """Gate cycles on real fine-tunes: train clean and damaged candidates (flipped labels, too few steps) against a promoted incumbent and count what the gate does. Resumable."""
    from infinitune.bench.gate_cycles import run_gate_cycles
    res = run_gate_cycles(Path(root), device=device, precision=precision, seed=seed, reps=reps, margin=margin, quick=quick, budget_minutes=budget_minutes)
    for s in res.get("summary", []):
        _say(f"{s['damage']:<28} cycles={s['cycles']} promoted={s['promoted']} refused={s['refused']} mean_delta={s['mean_delta']}")
    _say(f"status {res['status']}: {Path(root) / 'bench' / res['name'] / 'report.md'}")
    raise typer.Exit(0 if res["status"] in ("ok", "incomplete") else 2)


@bench_app.command("throughput")
def bench_throughput(root: Path = typer.Option(DEFAULT_ROOT), presets: str = typer.Option("e2e-gpt2-medium,gsm8k-qwen0.5b", help="Comma-separated preset ids"),
                     steps: int = typer.Option(60), rounds: int = typer.Option(2, help="Alternating rounds per system; the median is reported"), seed: int = typer.Option(42),
                     quick: bool = typer.Option(False, "--quick", help="A smoke check (8 steps, one round). Not a result."), device: Optional[str] = typer.Option(None),
                     precision: Optional[str] = typer.Option(None)):
    """Training speed (tokens/s) and peak GPU memory of the InfiniTune executor vs a plain Hugging Face Trainer + PEFT on the same model, rows and adapter."""
    from infinitune.bench.throughput import run_throughput
    res = run_throughput(Path(root), presets=tuple(x.strip() for x in presets.split(",") if x.strip()), steps=steps, rounds=rounds, seed=seed, device=device, precision=precision, quick=quick)
    for c in res["cases"]:
        _say(f"{c['preset']}: {c.get('error') or c.get('summary')}")
    _say(f"status {res['status']}: {Path(root) / 'bench' / res['name'] / 'report.md'}")
    raise typer.Exit(0 if res["status"] == "ok" else 2)


@bench_app.command("serving")
def bench_serving(root: Path = typer.Option(DEFAULT_ROOT), engines: str = typer.Option("peft,vllm,llamacpp", help="Comma-separated: peft, vllm, llamacpp"), steps: int = typer.Option(60, help="Training steps for each of the two adapters"),
                  vllm_python: Optional[str] = typer.Option(None, help="Python of an environment that has vLLM installed (default: this one)"),
                  llama_cpp_dir: Optional[str] = typer.Option(None, help="Where to clone and build llama.cpp; without it the llama.cpp engine is recorded as not run"),
                  quick: bool = typer.Option(False, "--quick", help="A smoke check (few steps and requests). Not a result."), seed: int = typer.Option(42), device: Optional[str] = typer.Option(None),
                  precision: Optional[str] = typer.Option(None)):
    """Serve the same two LoRA adapters with the PEFT backend, a real vLLM server and a real llama.cpp server; time adapter loading, swapping and throughput, and compare greedy outputs."""
    from infinitune.bench.serving_study import run_serving_study
    res = run_serving_study(Path(root), engines=tuple(x.strip() for x in engines.split(",") if x.strip()), steps=steps, seed=seed, device=device, precision=precision, vllm_python=vllm_python,
                            llama_cpp_dir=llama_cpp_dir, quick=quick)
    for e in res["engines"]:
        _say(f"{e['engine']:<9} {e['status']:<8} {e.get('reason') or ''}"[:200])
    _say(f"status {res['status']}: {Path(root) / 'bench' / res['name'] / 'report.md'}")
    raise typer.Exit(0 if res["status"] == "ok" else 2)


@bench_app.command("loadtest")
def bench_loadtest(root: Path = typer.Option(DEFAULT_ROOT), engines: str = typer.Option("peft,vllm", help="Comma-separated: peft, vllm, simulated (no model; for checks)"),
                   slo_p95_ms: float = typer.Option(2000.0, help="p95 end-to-end latency SLO in milliseconds"), slo_ttft_p95_ms: Optional[float] = typer.Option(None, help="Optional p95 time-to-first-token SLO (ms)"),
                   levels: str = typer.Option(",".join(str(x) for x in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)), help="Offered request rates to try, ascending (req/s)"),
                   duration: float = typer.Option(30.0, help="Seconds per level"), max_tokens: int = typer.Option(128, help="Output tokens per request (fixed with ignore_eos)"),
                   max_error_rate: float = typer.Option(0.01, help="Largest share of 429s, failures and timeouts that still meets the SLO"),
                   vllm_python: Optional[str] = typer.Option(None, help="Python of an environment that has vLLM installed"), no_direct: bool = typer.Option(False, "--no-direct", help="Skip the direct-to-vLLM sweep"),
                   steps: int = typer.Option(60, help="Training steps for the adapter (reused if the serving study already made one)"),
                   quick: bool = typer.Option(False, "--quick", help="A smoke check (short levels, few tokens). Not a result."), seed: int = typer.Option(42),
                   device: Optional[str] = typer.Option(None), precision: Optional[str] = typer.Option(None),
                   swap_every: float = typer.Option(10.0, help="vLLM only: after the sweeps, load a new adapter every N seconds under load (test 9); 0 turns it off"),
                   swap_duration: float = typer.Option(120.0, help="Seconds of each swap-phase run (steady, then swapping)"),
                   swap_qps: Optional[float] = typer.Option(None, help="Request rate for the swap phase (default: half the measured maximum at the SLO)")):
    """Fixed-QPS open-loop load test of the OpenAI-compatible serving layer: p50/p95/p99 latency, TTFT, 429/error rate, and the maximum request rate per GPU at a p95 SLO."""
    from infinitune.bench.load_study import run_load_study, summary_rows
    try:
        lv = sorted(float(x) for x in levels.split(",") if x.strip())
    except ValueError:
        typer.echo("--levels must be comma-separated numbers", err=True)
        raise typer.Exit(1)
    res = run_load_study(Path(root), engines=tuple(x.strip() for x in engines.split(",") if x.strip()), levels=lv, slo_p95_ms=slo_p95_ms, slo_ttft_p95_ms=slo_ttft_p95_ms,
                         max_error_rate=max_error_rate, duration_s=duration, max_tokens=max_tokens, vllm_python=vllm_python, vllm_direct=not no_direct, steps=steps,
                         quick=quick, seed=seed, device=device, precision=precision, swap_every_s=swap_every, swap_duration_s=swap_duration, swap_qps=swap_qps)
    for r in summary_rows(res):
        _say(f"{r['engine']:<10} {r['path']:<15} {r['status']:<8} " + (f"max {r['max_qps_at_slo']} req/s at the SLO ({r['max_qps_per_gpu_at_slo']} per GPU)" if r["status"] == "ok" else str(r.get("reason")))[:200])
    _say(f"status {res['status']}: {Path(root) / 'bench' / res['name'] / 'report.md'}")
    raise typer.Exit(0 if res["status"] == "ok" else 2)


@bench_app.command("all")
def bench_all(presets: Optional[str] = typer.Option(None, help="Comma-separated preset ids (default: every preset in order)"), quick: bool = typer.Option(False, "--quick"),
              root: Path = typer.Option(DEFAULT_ROOT), device: Optional[str] = typer.Option(None), precision: Optional[str] = typer.Option(None),
              budget_minutes: Optional[float] = typer.Option(None, help="Stop starting new presets after this many minutes (a running one is not interrupted)"),
              force: bool = typer.Option(False)):
    """Run several presets one after another; finished ones are skipped, so a disconnected session can simply be started again."""
    import time as _time
    from infinitune.bench import PRESETS, run_preset
    ids = [s.strip() for s in presets.split(",")] if presets else list(PRESETS)
    t0, results = _time.time(), []
    for pid in ids:
        if budget_minutes is not None and (_time.time() - t0) / 60 > budget_minutes:
            _say(f"budget of {budget_minutes} min used; not starting {pid}")
            results.append({"preset": pid, "status": "not_run", "reason": "time budget used"})
            continue
        results.append(run_preset(pid, root=Path(root), quick=quick, device=device, precision=precision, force=force))
    for r in results:
        _say(f"{r['preset']:<24} {r['status']:<8} {r.get('reason') or ''}"[:200])
    raise typer.Exit(0 if all(r["status"] in ("ok", "not_run") for r in results) else 2)


def main(argv: Optional[List[str]] = None) -> None:
    app(args=argv, prog_name="infinitune")


if __name__ == "__main__":
    main(sys.argv[1:])

