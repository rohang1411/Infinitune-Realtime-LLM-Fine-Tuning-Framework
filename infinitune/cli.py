"""The ``infinitune`` command. Thin: every verb calls the same library function the service API and UI call.

    infinitune doctor                      measure this machine
    infinitune data inspect PATH           detect the format, read the data, report problems
    infinitune check CONFIG [--data PATH]  will it run here, what to change
    infinitune config explain|validate|schema
    infinitune eval plan CONFIG            which metrics apply and why
    infinitune ui                          local web UI (loopback only, per-launch token)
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
def doctor(json_out: bool = typer.Option(False, "--json"), no_probe: bool = typer.Option(False, "--no-probe", help="Skip the speed probes")):
    """Measure this machine: memory, device, dtype support, matmul speed, disk."""
    from infinitune.fit.doctor import doctor as run_doctor
    m = run_doctor(probe=not no_probe)
    if json_out:
        return _emit_json(m.to_dict())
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
       allow_remote: bool = typer.Option(False, help="Allow a non-loopback address (trusted networks only)"), open_browser: bool = typer.Option(True, "--open/--no-open")):
    """Start the local web UI. Prints a one-time link containing this launch's access token."""
    from infinitune.service.app import serve
    serve(root, host=host, port=port, allow_remote=allow_remote, open_browser=open_browser)


@app.command()
def serve(base_model: str = typer.Argument(..., help="Base model id, e.g. distilgpt2"),
          adapter: List[str] = typer.Option([], "--adapter", "-a", help="NAME=PATH to an exported adapter bundle (repeatable); the first is the promoted one"),
          canary: Optional[str] = typer.Option(None, help="NAME of a candidate adapter to canary"), canary_pct: float = typer.Option(0.0, help="Share of traffic (0-100) sent to the canary"),
          shadow: bool = typer.Option(False, help="Mirror requests to the candidate and discard its answers"),
          api_key: Optional[str] = typer.Option(None, envvar="INFINITUNE_API_KEY", help="Require this bearer key on /v1/*"),
          host: str = "127.0.0.1", port: int = 8000, device: str = "cpu", max_batch: int = 8):
    """Serve adapters through an OpenAI-compatible API (reference PEFT engine: correct, not fast)."""
    import uvicorn
    from infinitune.serve import AdapterRouter, create_serving_app
    from infinitune.serve.peft_backend import AdapterRejected, PeftBackend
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
    backend = PeftBackend(base_model, device=device)
    try:
        for name, path in pairs:
            backend.apply_adapter(name, path, pin=(name == pairs[0][0]))
    except AdapterRejected as exc:
        typer.echo(f"adapter rejected: {exc}", err=True)
        raise typer.Exit(2)
    router = AdapterRouter(pairs[0][0], candidate=canary, canary_pct=canary_pct, shadow=shadow)
    uvicorn.run(create_serving_app(backend, router, api_key=api_key, max_batch=max_batch), host=host, port=port, log_level="warning")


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


def main(argv: Optional[List[str]] = None) -> None:
    app(args=argv, prog_name="infinitune")


if __name__ == "__main__":
    main(sys.argv[1:])
