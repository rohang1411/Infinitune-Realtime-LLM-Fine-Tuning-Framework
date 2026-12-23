"""Local service API.

Security model (a tool that reads local files and starts processes must not be drivable by a web page you happen to visit):

* binds to loopback by default (see ``serve``); the server refuses to start on a non-loopback address without ``--allow-remote``;
* every ``/api`` call needs the per-launch token (header ``X-Infinitune-Token``, ``Authorization: Bearer`` or the HttpOnly,
  SameSite=Strict cookie that ``GET /?token=...`` sets once);
* the ``Host`` header must be loopback or explicitly allowed (blocks DNS rebinding) and a present ``Origin`` must match;
* no GET changes state (the one exception is the bootstrap that sets the session cookie);
* request bodies are capped (JSON 2 MB, uploads configurable) and uploads are streamed to disk, never held in memory;
* errors are structured JSON and never carry tracebacks or file contents.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import urlparse

from fastapi import Body, FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse

from infinitune import __version__
from infinitune.catalog import load_catalog
from infinitune.config import ConfigError, field_meta, json_schema, resolve
from infinitune.config.resolve import explain
from infinitune.data.pipeline import profile_source
from infinitune.fit.check import UnknownModel, resolve_machine, run_check
from infinitune.fit.doctor import Machine, doctor
from infinitune.store import RunNotFound, RunStateError, RunStore, sse_stream

COOKIE = "infinitune_token"
LOOPBACK = {"localhost", "127.0.0.1", "::1", "[::1]"}
JSON_LIMIT = 2 * 1024 * 1024
STATIC = Path(__file__).resolve().parent / "static"
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def new_token() -> str:
    return secrets.token_urlsafe(32)


def _host_only(value: str) -> str:
    v = value.strip().lower()
    if v.startswith("["):
        return v[: v.index("]") + 1] if "]" in v else v
    return v.rsplit(":", 1)[0] if v.count(":") == 1 else v


def _err(status: int, code: str, message: str, **extra: Any) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, **extra}}, status_code=status, headers={"Cache-Control": "no-store"})


def create_app(root: str | Path, *, token: Optional[str] = None, allowed_hosts: Optional[List[str]] = None, max_upload_mb: float = 50.0,
               local_machine: Optional[Machine] = None, allow_network: bool = True, serving_url: Optional[str] = None, serving_key: Optional[str] = None,
               feedback_redact: bool = True, results_dirs: Optional[List[str]] = None) -> FastAPI:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    token = token or new_token()
    allowed = LOOPBACK | {h.lower() for h in (allowed_hosts or [])}
    store = RunStore(root / "runs")
    uploads = root / "uploads"
    uploads.mkdir(exist_ok=True)
    state: Dict[str, Any] = {"machine": local_machine, "lock": threading.Lock()}

    app = FastAPI(title="InfiniTune", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.token, app.state.store, app.state.root = token, store, root

    # ------------------------------------------------------------------ security middleware
    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = _host_only(request.headers.get("host", ""))
        if host not in allowed:
            return _err(421, "bad_host", f"host {host!r} is not allowed; the service only answers on loopback names")
        origin = request.headers.get("origin")
        if origin and origin != "null":
            oh = _host_only(urlparse(origin).netloc)
            if oh not in allowed:
                return _err(403, "bad_origin", "cross-origin requests are refused")
        elif origin == "null":
            return _err(403, "bad_origin", "opaque origins are refused")
        path = request.url.path
        if path.startswith("/api") and path != "/api/health":
            presented = request.headers.get("x-infinitune-token") or ""
            auth = request.headers.get("authorization", "")
            if not presented and auth.lower().startswith("bearer "):
                presented = auth[7:].strip()
            if not presented:
                presented = request.cookies.get(COOKIE, "")
            if not hmac.compare_digest(presented.encode(), token.encode()):
                return _err(401, "unauthorized", "missing or wrong token: open the link printed by `infinitune ui`")
            if request.method not in ("GET", "HEAD", "OPTIONS"):
                declared = request.headers.get("content-length")
                limit = int(max_upload_mb * 1024 * 1024) if path == "/api/data/upload" else JSON_LIMIT
                if declared and declared.isdigit() and int(declared) > limit:
                    return _err(413, "too_large", f"body exceeds {limit // (1024 * 1024)} MB")
        resp = await call_next(request)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        if path.startswith("/api"):
            resp.headers["Cache-Control"] = "no-store"
        else:
            resp.headers.setdefault("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
        return resp

    @app.exception_handler(ConfigError)
    async def _config_error(_: Request, exc: ConfigError):
        return _err(422, "invalid_config", str(exc), issues=exc.issues)

    @app.exception_handler(RunNotFound)
    async def _nf(_: Request, exc: RunNotFound):
        return _err(404, "run_not_found", "no such run")

    @app.exception_handler(RunStateError)
    async def _st(_: Request, exc: RunStateError):
        return _err(409, "bad_state", str(exc))

    @app.exception_handler(UnknownModel)
    async def _um(_: Request, exc: UnknownModel):
        return _err(422, "unknown_model", str(exc))

    @app.exception_handler(ValueError)
    async def _ve(_: Request, exc: ValueError):
        return _err(400, "bad_request", str(exc)[:500])

    @app.exception_handler(Exception)
    async def _any(_: Request, exc: Exception):
        return _err(500, "internal_error", f"{type(exc).__name__}: the service hit an unexpected error (details are in the server log)")

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    def index(request: Request, token_q: Optional[str] = Query(None, alias="token")):
        if token_q is not None:
            if not hmac.compare_digest(token_q.encode(), token.encode()):
                return _err(401, "unauthorized", "wrong token")
            r = RedirectResponse("/", status_code=303)
            r.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/")
            return r
        return FileResponse(STATIC / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/results", include_in_schema=False)
    def results_page(token_q: Optional[str] = Query(None, alias="token")):
        if token_q is not None:
            if not hmac.compare_digest(token_q.encode(), token.encode()):
                return _err(401, "unauthorized", "wrong token")
            r = RedirectResponse("/results", status_code=303)
            r.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/")
            return r
        return FileResponse(STATIC / "results.html", media_type="text/html; charset=utf-8")

    @app.get("/results-next", include_in_schema=False)
    def results_next_page(token_q: Optional[str] = Query(None, alias="token")):
        """The redesigned results page, built beside the old one until it replaces it."""
        if token_q is not None:
            if not hmac.compare_digest(token_q.encode(), token.encode()):
                return _err(401, "unauthorized", "wrong token")
            r = RedirectResponse("/results-next", status_code=303)
            r.set_cookie(COOKIE, token, httponly=True, samesite="strict", path="/")
            return r
        return FileResponse(STATIC / "results2.html", media_type="text/html; charset=utf-8")

    @app.get("/static/{name}", include_in_schema=False)
    def static(name: str):
        p = (STATIC / name).resolve()
        if STATIC.resolve() not in p.parents or not p.is_file():
            return _err(404, "not_found", "no such file")
        return FileResponse(p)

    # ------------------------------------------------------------------ api: info
    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__}

    def _machine(refresh: bool = False) -> Machine:
        with state["lock"]:
            if refresh or state["machine"] is None:
                state["machine"] = doctor(cache_dir=str(root), probe=True)
            return state["machine"]

    @app.get("/api/machine")
    def machine():
        return _machine().to_dict()

    @app.post("/api/machine/refresh")
    def machine_refresh():
        return _machine(refresh=True).to_dict()

    @app.get("/api/catalog/models")
    def catalog_models():
        return load_catalog("model_catalog")["models"]

    @app.get("/api/catalog/hardware")
    def catalog_hw():
        return {k: v for k, v in load_catalog("hardware_catalog").items() if k in ("nvidia", "apple", "colab")}

    @app.get("/api/config/schema")
    def schema():
        return json_schema()

    @app.get("/api/config/field")
    def field(path: str):
        try:
            return field_meta(path)
        except KeyError:
            return _err(404, "no_such_field", f"no config field {path!r}")

    # ------------------------------------------------------------------ api: config / data / fit
    @app.post("/api/config/resolve")
    def config_resolve(body: Dict[str, Any] = Body(...)):
        res = resolve(raw=body.get("raw") or {}, template=body.get("template"), overrides=body.get("overrides") or [])
        return {"config": res.data, "config_hash": res.config_hash, "changes": res.changes, "warnings": res.warnings, "explain": explain(res)}

    @app.post("/api/data/upload")
    async def upload(request: Request, filename: str = Query(...)):
        name = SAFE_NAME.sub("_", Path(filename).name)[:120] or "upload"
        d = uploads / secrets.token_hex(8)
        d.mkdir()
        dest, sha, size, cap = d / name, hashlib.sha256(), 0, int(max_upload_mb * 1024 * 1024)
        with dest.open("wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > cap:
                    f.close()
                    dest.unlink(missing_ok=True)
                    d.rmdir()
                    return _err(413, "too_large", f"upload exceeds {max_upload_mb:g} MB")
                sha.update(chunk)
                f.write(chunk)
        return {"upload_id": d.name, "path": str(dest), "bytes": size, "sha256": sha.hexdigest()}

    def _source(body: Dict[str, Any]) -> Any:
        if body.get("upload_id"):
            uid = SAFE_NAME.sub("", str(body["upload_id"]))
            files = [p for p in (uploads / uid).glob("*") if p.is_file()] if uid else []
            if not files:
                raise ValueError("unknown upload_id")
            return files[0]
        if body.get("path"):
            return body["path"]
        if body.get("rows") is not None:
            return body["rows"]
        raise ValueError("give 'path', 'upload_id' or 'rows'")

    @app.post("/api/data/profile")
    def data_profile(body: Dict[str, Any] = Body(...)):
        return profile_source(_source(body), limit=body.get("limit", 5000), expect=body.get("expect"), max_seq_length=body.get("max_seq_length"),
                              label_map=body.get("label_map"), max_bad_row_rate=body.get("max_bad_row_rate", 0.02),
                              sample=max(0, min(int(body.get("sample", 0)), 50)))

    @app.post("/api/check")
    def check(body: Dict[str, Any] = Body(...)):
        mach = resolve_machine(body.get("machine"), local=_machine() if body.get("machine") in (None, "local") else None)
        return run_check(body["config"], profile=body.get("profile"), machine=mach, allow_network=allow_network, budget_hours=body.get("budget_hours"))

    @app.post("/api/eval/plan")
    def eval_plan(body: Dict[str, Any] = Body(...)):
        from infinitune.eval.planner import derive_profile, plan_evals
        res = resolve(raw=body["config"])
        prof = derive_profile(res.data, body.get("inspection"), canonical=body.get("canonical"))
        return plan_evals(prof, mode=res.data["evaluation"]["mode"], select=body.get("select"), force=body.get("force"), primary=body.get("primary")).to_dict()

    # ------------------------------------------------------------------ api: runs
    @app.get("/api/runs")
    def runs(state_: Optional[str] = Query(None, alias="state"), limit: int = 100):
        return store.list_runs(state=state_, limit=min(max(limit, 1), 500))

    @app.post("/api/runs")
    def create_run(body: Dict[str, Any] = Body(...)):
        """Validate, fit-check and register a run. It waits in ``queued`` unless the body says ``"execute": true``, which trains it in a background thread (one run at a time)."""
        res = resolve(raw=body["config"], overrides=body.get("overrides") or [])
        mach = resolve_machine(body.get("machine"), local=_machine() if body.get("machine") in (None, "local") else None)
        chk = run_check(body["config"], profile=body.get("profile"), machine=mach, allow_network=allow_network)
        adv = chk["advice"]
        if res.data["fit"]["mode"] == "block" and adv["verdict"] == "WONT_RUN":
            return _err(409, "wont_run", adv["headline"], advice=adv)
        rid = store.create_run(res.data, name=body.get("name"), doctor=mach.to_dict())
        store.transition(rid, "validating")
        store.transition(rid, "fit_check", fit=adv["verdict"])
        store.transition(rid, "queued", "waiting for an executor")
        if body.get("execute"):
            from infinitune.train.executor import start_in_thread
            if start_in_thread(store, rid):
                return {"run_id": rid, "state": store.get(rid)["state"], "advice": adv, "executor": "thread"}
            store.emit(rid, "note", {"executor": "busy", "message": "Another run is executing in this process; this one stays queued."})
            return {"run_id": rid, "state": store.get(rid)["state"], "advice": adv, "executor": "busy"}
        store.emit(rid, "note", {"executor": "not_started", "message": "Registered and validated. Pass \"execute\": true to train it in this process (sft, cpt and classification; single process)."})
        return {"run_id": rid, "state": store.get(rid)["state"], "advice": adv, "executor": "not_started"}

    @app.get("/api/runs/{run_id}")
    def run_get(run_id: str):
        return store.get(run_id)

    @app.post("/api/runs/{run_id}/stop")
    def run_stop(run_id: str):
        store.get(run_id)
        store.request_stop(run_id)
        return {"requested": True}

    @app.get("/api/runs/{run_id}/metrics")
    def run_metrics(run_id: str, last: Optional[int] = None):
        store.get(run_id)
        return store.read_metrics(run_id, last=last)

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str, request: Request, after: int = 0):
        store.get(run_id)
        last_id = request.headers.get("last-event-id")
        after = int(last_id) if last_id and last_id.isdigit() else after
        sub = store.bus.subscribe(run_id)
        stop = threading.Event()

        def gen() -> Iterator[str]:
            try:
                yield from sse_stream(store.log(run_id), sub, after_id=after, heartbeat=10.0, stop=stop)
            finally:
                stop.set()
                sub.close()
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    # ------------------------------------------------------------------ api: background jobs (probe, cycle) and the model registry
    jobs: Dict[str, Dict[str, Any]] = {}
    registry_path = root / "registry.json"

    def _start_job(kind: str, fn) -> Dict[str, Any]:
        from infinitune.train.executor import start_exclusive
        jid = secrets.token_hex(6)
        job = {"job_id": jid, "kind": kind, "state": "running", "started": time.time(), "result": None}

        def work():
            try:
                job["result"] = fn()
                job["state"] = "done"
            except BaseException as exc:                                    # noqa: BLE001 - the job reports the failure; the service stays up
                job["state"], job["result"] = "failed", {"status": "error", "reason": f"{type(exc).__name__}: {str(exc)[:400]}"}
            job["finished"] = time.time()
        if not start_exclusive(f"{kind}-{jid}", work):
            return {"error": {"code": "busy", "message": "another run, probe or cycle is executing in this process; wait for it to finish"}}
        jobs[jid] = job
        return job

    @app.post("/api/probe")
    def probe_start(body: Dict[str, Any] = Body(...)):
        """Run a few real steps in a child process and compare peak memory with the estimate. Returns a job to poll at /api/jobs/{id}."""
        from infinitune.fit.probe import default_log, probe as run_probe
        resolve(raw=body["config"])                                         # reject an invalid config before spawning anything
        job = _start_job("probe", lambda: run_probe(body["config"], steps=int(body.get("steps", 3)), max_rows=int(body.get("max_rows", 200)),
                                                    log=default_log(), allow_network=allow_network))
        return _err(409, "busy", job["error"]["message"]) if "error" in job else job

    @app.post("/api/cycles")
    def cycle_start(body: Dict[str, Any] = Body(...)):
        """Train a candidate, score it and the incumbent on the same trusted rows, and apply the promotion gate. Poll /api/jobs/{id}."""
        from infinitune.eval.gate import GateConfig, ModelRegistry
        from infinitune.train.cycle import run_cycle
        from infinitune.train.executor import load_records
        res = resolve(raw=body["config"], overrides=body.get("overrides") or [])
        g = body.get("gate") or {}
        known = set(GateConfig.__dataclass_fields__)
        bad = sorted(set(g) - known)
        if bad:
            raise ValueError(f"unknown gate field(s): {', '.join(bad)}")
        gate = GateConfig(**{"primary": "auto", **g})
        eval_path = body.get("eval_path")

        def work():
            records, _, lm, _ = load_records(res.data)
            eval_records = None
            if eval_path:
                ecfg = {**res.data, "dataset": {**res.data["dataset"], "name": eval_path}}
                eval_records = load_records(ecfg)[0]
            reg = ModelRegistry.load(registry_path)
            out = run_cycle(store, reg, res.data, records=records, gate=gate, eval_records=eval_records, max_eval_rows=int(body.get("max_eval_rows", 200)),
                            version=body.get("version"), registry_path=registry_path)
            return out.to_dict()
        job = _start_job("cycle", work)
        return _err(409, "busy", job["error"]["message"]) if "error" in job else job

    @app.get("/api/jobs/{job_id}")
    def job_get(job_id: str):
        job = jobs.get(SAFE_NAME.sub("", job_id))
        if not job:
            return _err(404, "job_not_found", "no such job (jobs are kept in memory until the service restarts)")
        return job

    @app.get("/api/registry")
    def registry_get():
        from infinitune.eval.gate import ModelRegistry
        return ModelRegistry.load(registry_path).to_dict()

    @app.post("/api/registry/promote")
    def registry_promote(body: Dict[str, Any] = Body(...)):
        """Manual promotion (overrides the gate; recorded as manual with the stated reason)."""
        from infinitune.eval.gate import ModelRegistry
        reason = str(body.get("reason") or "").strip()
        if not reason:
            raise ValueError("a manual promotion needs a reason; it is written to the audit trail")
        reg = ModelRegistry.load(registry_path)
        try:
            reg.promote(str(body["version"]), None, manual=True, actor="ui:" + reason[:200])
        except KeyError:
            return _err(404, "version_not_found", "no such version")
        except PermissionError as exc:
            return _err(409, "incompatible", str(exc))
        reg.save(registry_path)
        return {"promoted": reg.promoted}

    @app.post("/api/registry/rollback")
    def registry_rollback(body: Dict[str, Any] = Body(default={})):
        from infinitune.eval.gate import ModelRegistry
        reg = ModelRegistry.load(registry_path)
        try:
            prev = reg.rollback(str(body.get("reason") or "")[:200])
        except RuntimeError as exc:
            return _err(409, "nothing_to_roll_back", str(exc))
        reg.save(registry_path)
        return {"promoted": prev}

    # ------------------------------------------------------------------ api: results dashboard
    from infinitune.results import build_bundle, default_roots
    from infinitune.results.bundle import slim as slim_bundle
    from infinitune.results.rows import RowStore, Unknown
    from infinitune.results.readers import fingerprint as results_fingerprint
    res_uploads = root / "results_uploads"
    res_state: Dict[str, Any] = {"roots": [Path(p) for p in (results_dirs if results_dirs is not None else default_roots())], "bundle": None, "fp": None,
                                 "lock": threading.Lock()}

    def _res_roots() -> List[Path]:
        return res_state["roots"] + ([res_uploads] if res_uploads.is_dir() and any(res_uploads.iterdir()) else [])

    def _res_bundle() -> Dict[str, Any]:
        with res_state["lock"]:
            fp = results_fingerprint(_res_roots())
            if res_state["bundle"] is None or fp != res_state["fp"]:
                files: Dict[str, Any] = {}
                res_state["bundle"], res_state["fp"] = build_bundle(_res_roots(), row_files=files), fp
                res_state["rows"] = RowStore(res_state["bundle"]["tests"], files)
            return res_state["bundle"]

    def _res_rows() -> Any:
        _res_bundle()
        return res_state["rows"]

    @app.get("/api/results")
    def results_get(full: bool = Query(False)):
        """What the dashboard draws, rebuilt only when a result file changed (size or modification time). ``full`` adds every table's rows."""
        return _res_bundle() if full else slim_bundle(_res_bundle())

    @app.get("/api/results/table")
    def results_table(name: str = Query(...)):
        """Every row of one table, for the Data page."""
        table = _res_bundle()["tables"].get(name)
        if table is None:
            return _err(404, "not_found", f"no table called {name!r}")
        return {"name": name, **table}

    @app.get("/api/results/rows")
    def results_rows(test: str = Query(...)):
        """Every test item's score in every run of one test that saved its answers."""
        try:
            return _res_rows().scores(test)
        except Unknown as exc:
            return _err(404, "not_found", str(exc.args[0]))

    @app.get("/api/results/examples")
    def results_examples(test: str = Query(...), run: str = Query(...), vs: str = Query("prompted"), group: str = Query("fixed"), page: int = Query(0, ge=0, le=10_000)):
        """Saved answers of one group of test items (at most 20 a page), in a fixed shuffle."""
        try:
            return _res_rows().examples(test, run, vs, group, page)
        except Unknown as exc:
            return _err(404, "not_found", str(exc.args[0]))

    @app.get("/api/results/row")
    def results_row(test: str = Query(...), row: int = Query(..., ge=0)):
        """One test item with every run's answer to it."""
        try:
            return _res_rows().row(test, row)
        except Unknown as exc:
            return _err(404, "not_found", str(exc.args[0]))

    @app.get("/api/results/fingerprint")
    def results_fp():
        return {"fingerprint": results_fingerprint(_res_roots()), "roots": [str(p) for p in _res_roots()]}

    @app.post("/api/results/upload")
    async def results_upload(request: Request, filename: str = Query(...)):
        """Add a results file (zip, CSV, Excel, JSON, JSONL, Parquet, or a results_registry.yaml) to the dashboard."""
        name = SAFE_NAME.sub("_", Path(filename).name)[:120] or "results"
        ext = Path(name).suffix.lower()
        if ext not in (".zip", ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xlsx", ".xlsm", ".parquet", ".yaml", ".yml"):
            return _err(415, "unsupported", f"{ext or 'this file'} is not a results format (zip, csv, tsv, json, jsonl, xlsx, parquet, yaml)")
        res_uploads.mkdir(parents=True, exist_ok=True)
        dest, size, cap = res_uploads / name, 0, int(max_upload_mb * 1024 * 1024)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with tmp.open("wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > cap:
                    f.close()
                    tmp.unlink(missing_ok=True)
                    return _err(413, "too_large", f"upload exceeds {max_upload_mb:g} MB")
                f.write(chunk)
        tmp.replace(dest)
        return {"name": name, "bytes": size}

    @app.post("/api/results/folder")
    def results_folder(body: Dict[str, Any] = Body(...)):
        """Add a folder or file on this computer to the dashboard's sources (or replace them with ``"replace": true``)."""
        p = Path(str(body.get("path") or "")).expanduser()
        if not str(body.get("path") or "").strip() or not p.exists():
            raise ValueError(f"no such folder or file: {body.get('path')!r}")
        with res_state["lock"]:
            res_state["roots"] = [p] if body.get("replace") else [r for r in res_state["roots"] if r != p] + [p]
            res_state["bundle"] = None
        return {"roots": [str(r) for r in _res_roots()]}

    @app.post("/api/results/reset")
    def results_reset():
        """Forget uploaded results files and go back to the folders the service started with."""
        if res_uploads.is_dir():
            for f in res_uploads.iterdir():
                if f.is_file():
                    f.unlink()
        with res_state["lock"]:
            res_state["roots"] = [Path(p) for p in (results_dirs if results_dirs is not None else default_roots())]
            res_state["bundle"] = None
        return {"roots": [str(r) for r in _res_roots()]}

    # ------------------------------------------------------------------ api: feedback and the playground proxy
    from infinitune.feedback.schema import FeedbackError
    from infinitune.feedback.store import FeedbackStore
    fb = FeedbackStore(root / "feedback", redact=feedback_redact)
    play_url = None
    if serving_url:
        pu = urlparse(serving_url)
        if pu.scheme != "http" or _host_only(pu.netloc) not in LOOPBACK:
            raise ValueError("serving_url must be an http:// loopback address; the playground proxy never contacts other hosts")
        play_url = f"{pu.scheme}://{pu.netloc}"

    @app.post("/api/feedback")
    def feedback_ingest(body: Dict[str, Any] = Body(...)):
        try:
            return fb.ingest(body)
        except FeedbackError as exc:
            return _err(400, "invalid_event", str(exc))

    @app.get("/api/feedback/{tenant}")
    def feedback_summary(tenant: str):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", tenant):
            return _err(400, "bad_tenant", "tenant must match [A-Za-z0-9_.-]{1,64}")
        counts: Dict[str, int] = {}
        n = 0
        for ev in fb.events(tenant):
            n += 1
            t = (ev.get("signal") or {}).get("type", "?")
            counts[t] = counts.get(t, 0) + 1
        return {"tenant": tenant, "events": n, "by_signal": counts}

    @app.get("/api/playground/config")
    def playground_config():
        return {"enabled": play_url is not None, "url": play_url}

    @app.post("/api/playground")
    def playground(body: Dict[str, Any] = Body(...)):
        """Forward one chat request to the configured loopback serving address and return its answer unchanged."""
        if play_url is None:
            return _err(404, "playground_off", "no serving address is configured: start the UI with --serving-url http://127.0.0.1:8000 while `infinitune serve` runs")
        import urllib.error
        import urllib.request
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError("messages must be a non-empty list")
        payload = {k: body[k] for k in ("messages", "model", "max_tokens", "temperature") if k in body}
        req = urllib.request.Request(play_url + "/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {serving_key}"} if serving_key else {})})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:                 # noqa: S310 - scheme and host were pinned to loopback http above
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode("utf-8"))
            except ValueError:
                detail = {}
            return _err(502, "serving_error", f"the serving address answered {exc.code}", upstream=detail)
        except (urllib.error.URLError, OSError) as exc:
            return _err(502, "serving_unreachable", f"cannot reach {play_url}: {exc}")

    @app.on_event("shutdown")
    def _close():
        store.close()

    return app


def serve(root: str | Path, *, host: str = "127.0.0.1", port: int = 8765, token: Optional[str] = None, allow_remote: bool = False, open_browser: bool = False,
          serving_url: Optional[str] = None, serving_key: Optional[str] = None, results_dirs: Optional[List[str]] = None) -> None:
    import uvicorn
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback and not allow_remote:
        raise SystemExit(f"refusing to listen on {host}: the service reads local files and must stay on loopback. Pass --allow-remote to override on a trusted network.")
    token = token or new_token()
    app = create_app(root, token=token, allowed_hosts=[host] if allow_remote else None, serving_url=serving_url, serving_key=serving_key,
                     results_dirs=results_dirs)
    url = f"http://{host if ':' not in host else '[' + host + ']'}:{port}/?token={token}"
    print(f"InfiniTune UI: {url}\nResults dashboard: {url.replace('/?token=', '/results?token=')}\n"
          "(the token above is new for this launch; anyone who has it can use this service)", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    uvicorn.run(app, host=host, port=port, log_level="warning")
