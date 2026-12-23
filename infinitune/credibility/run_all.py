"""Run every credibility test in one go, unattended: in sequence, each in its own process, results saved after every step, nothing stops the chain.

Why this is a module and not notebook code: the failure handling has to be tested. Rules, all covered by tests/test_credibility_run_all.py:

* Every step is a separate OS process with a wall-clock limit and a "no output for too long" limit. A crash, a hang or a GPU out-of-memory ends that step only.
* A step is DONE only if the process ended normally AND its result file says so (status ok). An exit code alone is never trusted, a file alone is never trusted.
* Transient failures (network, a crash) are retried with a wait in between, up to ``max_attempts``; deterministic ones (out of GPU memory, the budget ceiling) are not.
* A failed step is recorded with its reason and the chain goes on. A step that needs another step's output is skipped with a plain reason when that output is missing.
* ``state.json`` is rewritten atomically after every change. Running the notebook again resumes: finished steps are skipped, an interrupted step starts again
  (the experiments inside resume from their own progress files).
* After every step: results copied to one folder, ingested, mirrored to Drive (if connected), zipped and offered for download. The mirror also runs every few minutes during a step.
* Nothing here interprets a result. SUMMARY.md only repeats what the result files say; a step that did not run says NOT RUN and has no numbers.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

STATE_VERSION = 1
DONE, DONE_GAPS, FAILED, SKIPPED, BUDGET, PENDING, RUNNING = "done", "done_with_gaps", "failed", "skipped", "stopped_budget", "pending", "running"
FINISHED_STATES = (DONE, DONE_GAPS)           # these are not run again
SKIP_REASON_NO_GPU = "no GPU in this session"
NON_RETRY_TEXT = ("out of memory", "CUDA out of memory", "CUBLAS_STATUS_ALLOC_FAILED")
TRANSIENT_TEXT = ("ConnectionError", "Connection reset", "Connection aborted", "Temporary failure", "Max retries exceeded", "Read timed out", "ReadTimeout", "HTTPError", "429", "502", "503", "504",
                  "Name or service not known", "TimeoutError", "RemoteDisconnected")
MIRROR_SKIP_SUFFIX = (".safetensors", ".bin", ".pt", ".ckpt", ".part", ".tmp")
MIRROR_MAX_BYTES = 200_000_000
PY = sys.executable


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- context and steps

@dataclasses.dataclass
class Ctx:
    root: Path                                   # everything of this run lives here (results/, logs/, state.json, work folders)
    repo: Path                                   # the repository checkout (cwd of every step)
    python: str = PY
    quick: bool = False                          # rehearsal: the small versions of the steps that have one; the clean-stream steps are skipped (they have no small version)
    clean_seeds: Tuple[int, ...] = (51, 52, 53)
    clean_max_gpu_hours: float = 3.5             # the ceiling pre-registered in PREREG-clean-stream.md; never raised here
    e2e_seeds: Tuple[int, ...] = (42,)
    gate_curve_budget_min: float = 270.0
    label: str = "credibility run-all"
    gpu: Optional[bool] = None                   # filled by preflight
    harness_python: Optional[str] = None         # filled lazily by the GSM8K step
    env: Dict[str, str] = dataclasses.field(default_factory=dict)

    @property
    def results(self) -> Path: return self.root / "results"
    @property
    def logs(self) -> Path: return self.root / "logs"
    @property
    def state_path(self) -> Path: return self.root / "state.json"
    @property
    def work_clean(self) -> Path: return self.root / "work_clean"
    @property
    def saves(self) -> Path: return self.root / "gs_saves"
    @property
    def zips(self) -> Path: return self.root / "zips"


@dataclasses.dataclass
class Verdict:
    state: str                                   # done | done_with_gaps | failed | stopped_budget
    note: str = ""
    retry: bool = True                           # only read when state is failed


@dataclasses.dataclass
class Step:
    id: str
    title: str
    est_hours: float
    timeout_h: float
    stall_min: float
    build: Callable[[Ctx], List[str]]
    judge: Callable[[Ctx, int, str], Verdict]    # (ctx, exit code, tail of the log) -> verdict
    gpu: bool = True
    needs: Tuple[str, ...] = ()
    precheck: Optional[Callable[[Ctx], Optional[str]]] = None       # a reason to skip the step, or None
    collect: Optional[Callable[[Ctx], None]] = None                  # copy this step's small result files into ctx.results
    prepare: Optional[Callable[[Ctx], None]] = None                  # best-effort work before each attempt (e.g. remove a leftover broker)
    headline: Optional[Callable[[Ctx], str]] = None                  # one line copied from the result file for SUMMARY.md
    max_attempts: int = 3
    results_dir: str = ""                                            # folder under ctx.results that holds this step's files (for the per-step zip)


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- small helpers

def say(msg: str) -> None:
    print(msg, flush=True)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def safely(what: str, fn: Callable[[], Any], default: Any = None) -> Any:
    """Bookkeeping (copying, zipping, uploading) must never stop the chain: report and go on."""
    try:
        return fn()
    except KeyboardInterrupt:
        raise
    except Exception as exc:                                              # noqa: BLE001
        say(f"[run_all] WARNING: {what} failed ({type(exc).__name__}: {exc}); the run goes on")
        return default


def now_s() -> float:
    return time.time()


def fmt_dur(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- running one process

@dataclasses.dataclass
class ProcResult:
    code: int
    why: str            # exit | timeout | stall | interrupted
    tail: str
    seconds: float


def run_process(cmd: Sequence[str], *, log_path: Path, timeout_s: float, stall_s: float, env: Optional[Dict[str, str]] = None, cwd: Optional[str] = None,
                on_tick: Optional[Callable[[float, float], None]] = None, tick_s: float = 30.0, echo: Callable[[str], None] = lambda s: print(s, end="", flush=True),
                header: str = "") -> ProcResult:
    """Run ``cmd`` in its own process group, show and log its output, kill it (whole group) after ``timeout_s`` or after ``stall_s`` without any output.
    ``on_tick(elapsed_s, since_output_s)`` is called about every ``tick_s`` from this thread. KeyboardInterrupt kills the group and is re-raised."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    q: "queue.Queue[Optional[str]]" = queue.Queue()
    t0 = now_s()
    tail: List[str] = []
    proc = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, cwd=cwd, start_new_session=True, errors="replace")

    def reader() -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                q.put(line)
        finally:
            q.put(None)
    threading.Thread(target=reader, daemon=True).start()

    def kill_group(sig: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(proc.pid), sig)

    why = "exit"
    last_out = t0
    last_tick = t0
    try:
        with log_path.open("a", encoding="utf-8") as fh:
            if header:
                fh.write(header + "\n")
            done = False
            while not done:
                try:
                    line = q.get(timeout=1.0)
                    if line is None:
                        done = True
                    else:
                        last_out = now_s()
                        echo(line)
                        fh.write(line)
                        tail.append(line)
                        if len(tail) > 80:
                            del tail[:20]
                except queue.Empty:
                    pass
                t = now_s()
                if t - last_tick >= tick_s and on_tick is not None:
                    safely("progress hook", lambda: on_tick(t - t0, t - last_out))
                    last_tick = now_s()
                if not done and t - t0 > timeout_s:
                    why = "timeout"
                elif not done and t - last_out > stall_s:
                    why = "stall"
                if why != "exit":
                    fh.write(f"\n[run_all] stopping this step: {why} ({'over ' + fmt_dur(timeout_s) + ' in total' if why == 'timeout' else 'no output for ' + fmt_dur(stall_s)})\n")
                    echo(f"\n[run_all] stopping this step: {why}\n")
                    kill_group(signal.SIGTERM)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=30)
                    kill_group(signal.SIGKILL)
                    break
    except KeyboardInterrupt:
        kill_group(signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=30)
        kill_group(signal.SIGKILL)
        raise
    finally:
        with contextlib.suppress(Exception):
            proc.wait(timeout=60)
    code = proc.returncode if proc.returncode is not None else -9
    return ProcResult(int(code), why, "".join(tail), now_s() - t0)


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- state

def new_state(ctx: Ctx, steps: Sequence[Step]) -> Dict[str, Any]:
    return {"version": STATE_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "quick": ctx.quick,
            "steps": {s.id: {"status": PENDING, "attempts": 0} for s in steps}, "events": []}


def load_state(ctx: Ctx, steps: Sequence[Step]) -> Dict[str, Any]:
    st = _read_json(ctx.state_path)
    fresh = new_state(ctx, steps)
    if not st or st.get("version") != STATE_VERSION or bool(st.get("quick")) != ctx.quick:
        if st:
            say("[run_all] an old state file of a different kind was found and set aside; starting a fresh list")
            safely("set old state aside", lambda: shutil.copy2(ctx.state_path, ctx.state_path.with_name("state.old.json")))
        return fresh
    for s in steps:
        st["steps"].setdefault(s.id, {"status": PENDING, "attempts": 0})
        if st["steps"][s.id]["status"] == RUNNING:                       # the session died while this step ran
            st["steps"][s.id].update(status=PENDING, reason="interrupted by a restart; starting it again")
    st.setdefault("events", [])
    return st


def save_state(ctx: Ctx, st: Dict[str, Any]) -> None:
    st["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    safely("write state.json", lambda: _atomic_write(ctx.state_path, json.dumps(st, indent=1)))


def event(st: Dict[str, Any], msg: str) -> None:
    st["events"].append({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "msg": msg})
    del st["events"][:-300]
    say(f"[run_all] {msg}")


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- mirror (Drive) and zips

def _mirror_ok(rel: Path, size: int) -> bool:
    if size > MIRROR_MAX_BYTES:
        return False
    if rel.parts and rel.parts[0] == "gs_saves":                          # the progress zip is what a fresh machine needs to continue the long run
        return rel.name == "progress_latest.zip"
    if rel.parts and rel.parts[0] in ("zips", "harness_venv", "work_clean", "hf_cache"):
        return False
    if rel.suffix in MIRROR_SKIP_SUFFIX:
        return False
    return True


def mirror(src: Path, dst: Optional[Path]) -> int:
    """Copy new or changed small files from ``src`` to ``dst`` (a Drive folder). Returns the number copied. Never raises."""
    if dst is None:
        return 0
    n = 0
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", "work_clean", "harness_venv", "hf_cache", "zips")]
            for fn in filenames:
                f = Path(dirpath) / fn
                try:
                    rel = f.relative_to(src)
                    size = f.stat().st_size
                    if not _mirror_ok(rel, size):
                        continue
                    t = dst / rel
                    if t.exists() and t.stat().st_size == size and t.stat().st_mtime >= f.stat().st_mtime:
                        continue
                    t.parent.mkdir(parents=True, exist_ok=True)
                    part = t.with_name(t.name + ".part")
                    shutil.copy2(f, part)
                    os.replace(part, t)
                    n += 1
                except OSError as exc:
                    say(f"[run_all] mirror: could not copy {fn}: {exc}")
    except Exception as exc:                                              # noqa: BLE001
        say(f"[run_all] mirror failed: {type(exc).__name__}: {exc}")
    return n


def restore_from_mirror(ctx: Ctx, drive: Optional[Path]) -> int:
    """On a fresh machine: bring back state, results, logs and the clean-stream progress zip from the Drive copy. Never overwrites a newer local file."""
    if drive is None or not drive.is_dir():
        return 0
    n = 0
    for dirpath, _dirs, filenames in os.walk(drive):
        for fn in filenames:
            f = Path(dirpath) / fn
            if fn.endswith(".part"):
                continue
            t = ctx.root / f.relative_to(drive)
            try:
                if t.exists() and t.stat().st_mtime >= f.stat().st_mtime:
                    continue
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, t)
                n += 1
            except OSError as exc:
                say(f"[run_all] restore: could not copy {fn}: {exc}")
    if n:
        say(f"[run_all] restored {n} file(s) from the Drive copy {drive}")
    return n


def make_zip(dest: Path, entries: Sequence[Tuple[Path, str]]) -> Optional[Path]:
    """Zip (path, name in zip) entries; missing files are skipped. Atomic."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path, arc in entries:
            p = Path(path)
            if p.is_file() and p.stat().st_size <= 400_000_000:
                zf.write(p, arc)
                n += 1
    if n == 0:
        tmp.unlink(missing_ok=True)
        return None
    os.replace(tmp, dest)
    return dest


def _tree(base: Path, arc_root: str, skip_suffix: Tuple[str, ...] = MIRROR_SKIP_SUFFIX) -> List[Tuple[Path, str]]:
    out: List[Tuple[Path, str]] = []
    if base.is_file():
        return [(base, arc_root)]
    for dirpath, _d, filenames in os.walk(base):
        for fn in sorted(filenames):
            f = Path(dirpath) / fn
            if f.suffix in skip_suffix:
                continue
            out.append((f, f"{arc_root}/{f.relative_to(base).as_posix()}"))
    return out


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- judging

def _status_of(path: Path) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    d = _read_json(path)
    return (d.get("status") if d else None), d


def _failure_note(code: int, why: str, tail: str) -> Tuple[str, bool]:
    """(plain reason, retry?) for a process that ended badly."""
    low = tail.lower()
    if why == "timeout":
        return "stopped by the run-all time limit for this step", True
    if why == "stall":
        return "stopped: no output for too long (probably hung)", True
    if any(t.lower() in low for t in NON_RETRY_TEXT):
        return "the GPU ran out of memory (not retried: it would happen again)", False
    last = [ln for ln in tail.strip().splitlines() if ln.strip()][-1:] or [""]
    return f"exit code {code}: {last[0][:300]}", True


def judge_result_file(path_fn: Callable[[Ctx], Path], *, ok_codes: Tuple[int, ...] = (0, 1), need_keys: Tuple[str, ...] = (), gap_keys: Tuple[str, ...] = ()) -> Callable[[Ctx, int, str], Verdict]:
    """Done when the result file says status ok (and has ``need_keys``). Exit code 1 is accepted because the credibility CLIs return 1 for any status other than ok, and the file is what decides."""
    def judge(ctx: Ctx, code: int, tail: str) -> Verdict:
        status, d = _status_of(path_fn(ctx))
        oom = any(t.lower() in tail.lower() for t in NON_RETRY_TEXT)
        if code not in ok_codes:
            note, retry = _failure_note(code, "exit", tail)
            return Verdict(FAILED, note, retry)
        if d is None:
            return Verdict(FAILED, "the GPU ran out of memory (not retried: it would happen again)" if oom else "the step ended but wrote no result file", not oom)
        if status != "ok":
            err = d.get("error") or (d.get("not_run") and json.dumps(d["not_run"])[:300]) or ""
            return Verdict(FAILED, f"the result file says status '{status}'" + (f": {err}" if err else ""), not (oom or "out of memory" in str(err).lower()))
        for k in need_keys:
            if not d.get(k):
                return Verdict(FAILED, f"the result file has no '{k}' part", True)
        gaps = [k for k in gap_keys if d.get("not_run", {}).get(k)] if isinstance(d.get("not_run"), dict) else []
        if gaps:
            return Verdict(DONE_GAPS, "finished, but NOT RUN inside it: " + "; ".join(f"{k}: {str(d['not_run'][k])[:200]}" for k in gaps))
        return Verdict(DONE)
    return judge


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- the steps

def _py(ctx: Ctx, module: str, *args: str) -> List[str]:
    return [ctx.python, "-m", module, *args]


def _res(ctx: Ctx, *parts: str) -> Path:
    return ctx.results.joinpath(*parts)


def _clean_data_ready(ctx: Ctx) -> Optional[str]:
    if (ctx.work_clean / "data" / "prep_manifest.json").is_file():
        return None
    return "the prepared HuffPost data of the clean-stream step is missing (that step did not get as far as preparing it)"


def _no_quick(ctx: Ctx) -> Optional[str]:
    return "rehearsal mode: this step has no small version (it is the long GPU run); skipped on purpose" if ctx.quick else None


def build_baselines_imdb(ctx: Ctx) -> List[str]:
    return _py(ctx, "infinitune.credibility.baselines", "--out", str(_res(ctx, "baselines")), "--ledger", str(ctx.root / "ledger" / "baselines_runs.jsonl"))


def build_baselines_full(ctx: Ctx) -> List[str]:
    return _py(ctx, "infinitune.credibility.baselines", "--out", str(_res(ctx, "baselines")), "--huffpost-data", str(ctx.work_clean / "data"), "--ledger", str(ctx.root / "ledger" / "baselines_runs.jsonl"))


def ensure_harness(ctx: Ctx, runner: Callable[..., Any] = subprocess.run) -> Optional[str]:
    """lm-eval-harness goes into its own virtual environment (with this environment's packages visible), so installing it can never change the pinned transformers/peft/torch."""
    venv = ctx.root / "harness_venv"
    py = venv / "bin" / "python"

    def importable() -> bool:
        try:
            return runner([str(py), "-c", "import lm_eval"], capture_output=True, text=True, timeout=300).returncode == 0
        except Exception:                                                  # noqa: BLE001
            return False
    if py.exists() and importable():
        return str(py)
    for attempt in range(1, 4):
        try:
            shutil.rmtree(venv, ignore_errors=True)
            r1 = runner([ctx.python, "-m", "venv", "--system-site-packages", str(venv)], capture_output=True, text=True, timeout=600)
            r2 = runner([str(py), "-m", "pip", "install", "-q", "lm_eval"], capture_output=True, text=True, timeout=1500) if r1.returncode == 0 else r1
            if r2.returncode == 0 and importable():
                return str(py)
            say(f"[run_all] lm_eval install attempt {attempt} failed: {(r2.stderr or r2.stdout or '')[-300:]}")
        except Exception as exc:                                           # noqa: BLE001
            say(f"[run_all] lm_eval install attempt {attempt} failed: {type(exc).__name__}: {exc}")
        time.sleep(min(60, 10 * attempt))
    return None


def build_gsm8k(ctx: Ctx) -> List[str]:
    hp = ctx.harness_python or ensure_harness(ctx)
    ctx.harness_python = hp
    cmd = _py(ctx, "infinitune.credibility.gsm8k_calibration", "--out", str(_res(ctx, "gsm8k_calibration")))
    cmd += ["--limit", "20"] if ctx.quick else []
    cmd += ["--harness-python", hp] if hp else ["--skip-harness"]          # no harness: the result says NOT RUN for the comparison, it never invents one
    return cmd


def build_e2e(ctx: Ctx) -> List[str]:
    return _py(ctx, "infinitune.credibility.e2e_repro", "--root", str(ctx.root / "e2e_root"), "--out", str(_res(ctx, "e2e_repro")), "--seeds", *[str(s) for s in ctx.e2e_seeds]) + (["--quick"] if ctx.quick else [])


def build_gate_curve(ctx: Ctx) -> List[str]:
    return _py(ctx, "infinitune.credibility.gate_curve", "--out", str(_res(ctx, "gate_curve")), "--datasets", "imdb", "yelp", "--budget-minutes", str(ctx.gate_curve_budget_min)) + (["--quick"] if ctx.quick else [])


def build_gate_stream(campaign: str) -> Callable[[Ctx], List[str]]:
    def build(ctx: Ctx) -> List[str]:
        return _py(ctx, "infinitune.credibility.run_all", "gate-stream", "--campaign", campaign, "--work", str(ctx.work_clean), "--saves", str(ctx.saves), "--repo", str(ctx.repo),
                   "--seeds", *[str(s) for s in ctx.clean_seeds], "--max-gpu-hours", str(ctx.clean_max_gpu_hours))
    return build


def judge_clean_stream(ctx: Ctx, code: int, tail: str) -> Verdict:
    if code == 6:
        return Verdict(BUDGET, "stopped by the pre-registered GPU-hours ceiling (the ceiling was not raised; budget_estimate.json has the numbers)", False)
    if code == 7:
        return Verdict(FAILED, "the preflight on the real model failed (see the log); not retried", False)
    if code == 3:
        return Verdict(FAILED, "stopped by the drift probe", False)
    status, d = _status_of(ctx.work_clean / "results" / "clean_stream_result.json")
    if code != 0:
        note, retry = _failure_note(code, "exit", tail)
        return Verdict(FAILED, note, retry)
    if status == "ok":
        return Verdict(DONE)
    return Verdict(FAILED, f"the analysis file says status '{status}' (seeds that did not finish: see the log)", True)


def judge_clean_kafka(ctx: Ctx, code: int, tail: str) -> Verdict:
    if code == 6:
        return Verdict(BUDGET, "stopped by the GPU-hours ceiling", False)
    if code == 7:
        return Verdict(FAILED, "the preflight on the real model failed; not retried", False)
    if code not in (0, 5):                                                   # 5 = the run finished but a delivery check failed: that is a finding, not a crash
        note, retry = _failure_note(code, "exit", tail)
        return Verdict(FAILED, note, retry)
    p = ctx.work_clean / "kafka" / f"seed_{ctx.clean_seeds[0]}" / "propagation" / "propagation_result.json"
    status, d = _status_of(p)
    if status == "ok":
        return Verdict(DONE, "the live run finished" + ("; one or more delivery checks FAILED (a finding: see LIVE_REPORT.md)" if code == 5 else ""))
    if d is not None:
        return Verdict(DONE_GAPS, f"the live run finished but the propagation analysis says '{status}' (not enough timed promotions?): {str((d.get('reason') or d.get('not_run') or ''))[:200]}")
    return Verdict(FAILED, "the live run ended but wrote no propagation result", True)


def collect_clean_stream(ctx: Ctx) -> None:
    w, out = ctx.work_clean, _res(ctx, "clean_stream")
    out.mkdir(parents=True, exist_ok=True)
    for src in list((w / "results").glob("*")) + [w / "prereg.json", w / "budget_estimate.json", w / "STOPPED_BUDGET.txt", w / "settings_notebook.json"]:
        if src.is_file():
            shutil.copy2(src, out / src.name)
    for meta in sorted((w / "runs").glob("seed_*/run_meta.json")):
        shutil.copy2(meta, out / f"{meta.parent.name}_run_meta.json")
    for lg in sorted(w.glob("gate-stream-clean*.log")):
        with contextlib.suppress(OSError):
            shutil.copy2(lg, out / lg.name)


def collect_clean_kafka(ctx: Ctx) -> None:
    run = ctx.work_clean / "kafka" / f"seed_{ctx.clean_seeds[0]}"
    out = _res(ctx, "propagation")
    out.mkdir(parents=True, exist_ok=True)
    for src in list((run / "propagation").glob("*")) + [run / "LIVE_REPORT.md", run / "live" / "verification.json", run / "run_meta.json"]:
        if src.is_file():
            shutil.copy2(src, out / (src.name if src.name != "run_meta.json" else "kafka_run_meta.json"))


def cleanup_orphan_broker(ctx: Ctx) -> None:
    """A killed attempt can leave its own Kafka broker running (it would hold the port). Only processes whose command line names THIS run's folder are stopped."""
    me, root = os.getpid(), str(ctx.root)
    for p in Path("/proc").glob("[0-9]*") if Path("/proc").is_dir() else []:
        with contextlib.suppress(OSError, ValueError):
            pid = int(p.name)
            if pid == me:
                continue
            cmdline = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
            if root in cmdline and ("kafka" in cmdline.lower()) and "run_all" not in cmdline:
                os.kill(pid, signal.SIGTERM)
                say(f"[run_all] stopped a leftover Kafka process of this run (pid {pid})")


def _hl_gsm8k(ctx: Ctx) -> str:
    d = _read_json(_res(ctx, "gsm8k_calibration", "gsm8k_calibration_result.json")) or {}
    c = d.get("comparison")
    return (f"project scorer {100 * c['project']:.1f}% vs {c['against']} {100 * c['reference']:.1f}%, gap {c['gap_points']:+.1f} points, rule (within 3): {'PASS' if c['passes'] else 'FAIL'}" if c
            else "no harness comparison (NOT RUN, see the report)")


def _hl_e2e(ctx: Ctx) -> str:
    d = _read_json(_res(ctx, "e2e_repro", "e2e_repro_result.json")) or {}
    return f"verdict: {d.get('verdict')}"


def _hl_gate_curve(ctx: Ctx) -> str:
    d = _read_json(_res(ctx, "gate_curve", "gate_curve_result.json")) or {}
    rules = d.get("rules") or {}
    return "rules: " + ", ".join(f"{k} {'met' if v.get('met') else 'NOT met'}" for k, v in rules.items()) if rules else "rules not judged (a dataset did not finish)"


def _hl_clean(ctx: Ctx) -> str:
    d = _read_json(ctx.work_clean / "results" / "clean_stream_result.json") or {}
    h = d.get("hypotheses") or {}
    return ("primary hypothesis K1 " + {True: "HOLDS", False: "DOES NOT HOLD", None: "not decided"}[h.get("primary_holds")] + "; K2 " + str((h.get("K2") or {}).get("holds")) + "; K3 " + str((h.get("K3") or {}).get("holds"))) if h else "see report.md"


def _hl_prop(ctx: Ctx) -> str:
    d = _read_json(_res(ctx, "propagation", "propagation_result.json")) or {}
    return f"{d.get('n_promotions')} promotions timed; pass rules: {'PASS' if d.get('passed') else 'FAIL'}" if d else "see the report"


def default_steps() -> List[Step]:
    return [
        Step("baselines_imdb", "TF-IDF baseline on IMDb (CPU)", 0.1, 0.5, 20, build_baselines_imdb,
             judge_result_file(lambda c: _res(c, "baselines", "baselines_result.json"), need_keys=("imdb",)), gpu=False, results_dir="baselines"),
        Step("gsm8k", "GSM8K scorer calibration against lm-eval-harness", 0.6, 2.0, 40, build_gsm8k,
             judge_result_file(lambda c: _res(c, "gsm8k_calibration", "gsm8k_calibration_result.json"), gap_keys=("lm_eval",)), headline=_hl_gsm8k, results_dir="gsm8k_calibration"),
        Step("clean_stream", "Clean HuffPost stream: continual vs frozen vs yearly (3 seeds)", 3.0, 6.0, 90, build_gate_stream("gate-stream-clean"), judge_clean_stream,
             precheck=_no_quick, collect=collect_clean_stream, headline=_hl_clean, results_dir="clean_stream", max_attempts=3),
        Step("clean_kafka", "Same stream through a real Kafka broker, 20+ promotions (propagation latency)", 1.0, 3.5, 60, build_gate_stream("gate-stream-clean-kafka"), judge_clean_kafka,
             needs=("clean_stream",), precheck=_no_quick, collect=collect_clean_kafka, prepare=cleanup_orphan_broker, headline=_hl_prop, results_dir="propagation"),
        Step("baselines_full", "TF-IDF baselines on IMDb and HuffPost (CPU)", 0.1, 0.5, 20, build_baselines_full,
             judge_result_file(lambda c: _res(c, "baselines", "baselines_result.json"), need_keys=("imdb", "huffpost")), gpu=False, precheck=lambda c: _no_quick(c) or _clean_data_ready(c), results_dir="baselines"),
        Step("e2e_repro", "Reproduce the LoRA paper's E2E result (BLEU 70.4)", 2.5, 6.0, 120, build_e2e,
             judge_result_file(lambda c: _res(c, "e2e_repro", "e2e_repro_result.json")), headline=_hl_e2e, results_dir="e2e_repro"),
        Step("gate_curve", "Gate operating curve on unseen rows, IMDb and Yelp", 2.0, 6.0, 120, build_gate_curve,
             judge_result_file(lambda c: _res(c, "gate_curve", "gate_curve_result.json")), headline=_hl_gate_curve, results_dir="gate_curve"),
    ]


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- preflight

def preflight(ctx: Ctx, *, runner: Callable[..., Any] = subprocess.run, net_check: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Cheap checks that turn later surprises into plain messages. Nothing here stops the run except 'no GPU' for the GPU steps."""
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str, blocking: bool = False) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail, "blocking": blocking})
    try:
        r = runner(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        gpu = r.returncode == 0 and bool((r.stdout or "").strip())
        add("gpu", gpu, (r.stdout or "").strip() or "nvidia-smi found no GPU")
    except Exception as exc:                                              # noqa: BLE001
        gpu = False
        add("gpu", False, f"nvidia-smi failed: {type(exc).__name__}")
    ctx.gpu = gpu
    ctx.root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(ctx.root).free / 2**30
    add("disk", free >= 20, f"{free:.0f} GB free (a full run needs about 20 GB incl. model downloads)")
    try:
        r = runner([ctx.python, "-c", "import infinitune, torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)"], capture_output=True, text=True, timeout=300, cwd=str(ctx.repo))
        add("packages", r.returncode == 0, (r.stdout or r.stderr or "").strip()[-200:])
    except Exception as exc:                                              # noqa: BLE001
        add("packages", False, f"{type(exc).__name__}: {exc}")

    def reach() -> bool:
        import urllib.request
        with urllib.request.urlopen("https://huggingface.co", timeout=15) as r:
            return r.status < 500
    try:
        ok = (net_check or reach)()
        add("huggingface", ok, "reachable" if ok else "not reachable (model and dataset downloads will fail and be retried)")
    except Exception as exc:                                              # noqa: BLE001
        add("huggingface", False, f"not reachable: {type(exc).__name__}")
    pf = {"checks": checks, "gpu": gpu, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    safely("write preflight.json", lambda: _atomic_write(ctx.root / "preflight.json", json.dumps(pf, indent=1)))
    for c in checks:
        say(f"[preflight] {'ok  ' if c['ok'] else 'WARN'} {c['check']}: {c['detail']}")
    return pf


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- summary

def write_summary(ctx: Ctx, steps: Sequence[Step], st: Dict[str, Any], *, interrupted: bool = False) -> Path:
    mark = {DONE: "DONE", DONE_GAPS: "DONE (a part NOT RUN)", FAILED: "FAILED", SKIPPED: "SKIPPED", BUDGET: "STOPPED AT THE GPU-HOURS CEILING", PENDING: "NOT STARTED", RUNNING: "INTERRUPTED"}
    L = ["# Credibility run-all summary", "", f"Updated {st.get('updated', '')}. Mode: {'REHEARSAL (small versions, numbers are not results)' if ctx.quick else 'full'}.", "",
         "This file only repeats what the result files say. It does not interpret them; the rules for every test were written before any run (docs/ImplementationPlan/07_Credibility_Tests.md, PREREG-clean-stream.md).", "",
         "| # | step | outcome | tries | time | what the result file says / why |", "|---|---|---|---|---|---|"]
    for i, s in enumerate(steps, 1):
        r = st["steps"].get(s.id, {})
        state = r.get("status", PENDING)
        head = ""
        if state in FINISHED_STATES and s.headline:
            head = safely(f"headline of {s.id}", lambda: s.headline(ctx), "see the report") or ""
        L.append(f"| {i} | {s.title} | {mark.get(state, state)} | {r.get('attempts', 0)} | {fmt_dur(r['wall_s']) if r.get('wall_s') else '-'} | {(head + ' ' if head else '') + (r.get('reason') or '')} |".replace("  ", " "))
    todo = [s for s in steps if st["steps"].get(s.id, {}).get("status") not in FINISHED_STATES]
    L += ["", "## What to do next", ""]
    if interrupted:
        L.append("- The run was stopped by hand. Run the notebook again to continue; finished steps are skipped.")
    if todo:
        for s in todo:
            r = st["steps"][s.id]
            L.append(f"- {s.title}: {mark.get(r.get('status', PENDING))}. {r.get('reason', '')} Logs: logs/{s.id}.log")
        L.append("- To try an unfinished step again, run the notebook again (finished steps are skipped).")
    else:
        L.append("- Every step finished. Send back the ALL results zip; the numbers then go into the docs as MEASURED, with every hypothesis that failed.")
    L += ["", "Reports per step are under results/<name>/report.md; the logs are under logs/."]
    p = ctx.root / "SUMMARY.md"
    _atomic_write(p, "\n".join(L) + "\n")
    return p


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- the main loop

def default_download(path: Path) -> None:
    from infinitune.streaming import colab_run as CR
    CR.default_download(path)


def ingest(ctx: Ctx) -> int:
    """Add the results to the ledger / STUDIES.md the same way the older notebook does. A failure is reported, never fatal."""
    cmd = _py(ctx, "infinitune.cli", "bench", "ingest", str(ctx.results), "--ledger-dir", str(ctx.root / "ledger"), "--results-md", str(ctx.root / "RESULTS.md"), "--label", ctx.label, "--tags", "run_all")
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ctx.repo), timeout=900)
    (ctx.logs / "ingest.log").parent.mkdir(parents=True, exist_ok=True)
    (ctx.logs / "ingest.log").write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
    if r.returncode != 0:
        say(f"[run_all] ingest exited {r.returncode} (see logs/ingest.log); the result files themselves are fine")
    return r.returncode


def step_zip(ctx: Ctx, step: Step, index: int) -> Optional[Path]:
    entries: List[Tuple[Path, str]] = []
    if step.results_dir:
        entries += _tree(_res(ctx, step.results_dir), f"results/{step.results_dir}")
    entries += [(ctx.logs / f"{step.id}.log", f"logs/{step.id}.log"), (ctx.state_path, "state.json"), (ctx.root / "SUMMARY.md", "SUMMARY.md"), (ctx.root / "preflight.json", "preflight.json")]
    return make_zip(ctx.zips / f"cred_{index:02d}_{step.id}.zip", entries)


def all_zip(ctx: Ctx) -> Optional[Path]:
    entries = _tree(ctx.results, "results") + _tree(ctx.logs, "logs") + [(ctx.state_path, "state.json"), (ctx.root / "SUMMARY.md", "SUMMARY.md"), (ctx.root / "preflight.json", "preflight.json"),
                                                                           (ctx.root / "RESULTS.md", "RESULTS.md"), (ctx.root / "STUDIES.md", "STUDIES.md")]
    return make_zip(ctx.zips / "infinitune_credibility_ALL_results.zip", entries)


def run(ctx: Ctx, steps: Optional[Sequence[Step]] = None, *, drive: Optional[Path] = None, download: Optional[Callable[[Path], None]] = default_download, only: Optional[Sequence[str]] = None,
        force: Sequence[str] = (), mirror_every_s: float = 300.0, sleep: Callable[[float], None] = time.sleep, do_preflight: bool = True, do_ingest: bool = True,
        runner: Callable[..., ProcResult] = run_process) -> Dict[str, Any]:
    """Run the steps in order. Returns the state dict. Never raises, except that KeyboardInterrupt is turned into a clean stop (state saved, summary written)."""
    steps = list(steps if steps is not None else default_steps())
    if only:
        unknown = [o for o in only if o not in {s.id for s in steps}]
        if unknown:
            say(f"[run_all] WARNING: unknown step name(s) {unknown} in ONLY are ignored; known names: {[s.id for s in steps]}")
        steps = [s for s in steps if s.id in set(only)]
    for d in (ctx.root, ctx.results, ctx.logs, ctx.zips, ctx.saves):
        d.mkdir(parents=True, exist_ok=True)
    safely("restore from Drive", lambda: restore_from_mirror(ctx, drive))
    st = load_state(ctx, steps)
    for f in force:
        if f in st["steps"] and st["steps"][f]["status"] in FINISHED_STATES + (FAILED, SKIPPED, BUDGET):
            st["steps"][f].update(status=PENDING, attempts=0, reason="forced to run again")
    pf = preflight(ctx) if do_preflight else {"gpu": bool(ctx.gpu)}
    ctx.gpu = bool(pf.get("gpu")) if ctx.gpu is None else ctx.gpu
    ctx.env = {**os.environ, **ctx.env, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    last_mirror = [now_s()]
    interrupted = False
    event(st, f"{len(steps)} steps in this run; estimated total {sum(s.est_hours for s in steps):.1f} h on a GPU (rehearsal mode skips the long steps). Finished steps are skipped; nothing here needs you.")
    save_state(ctx, st)

    def after_step(step: Step, index: int) -> None:
        if step.collect:
            safely(f"collect {step.id}", lambda: step.collect(ctx))
        if do_ingest:
            safely("ingest", lambda: ingest(ctx))
        safely("summary", lambda: write_summary(ctx, steps, st))
        n = safely("mirror to Drive", lambda: mirror(ctx.root, drive), 0)
        z = safely(f"zip {step.id}", lambda: step_zip(ctx, step, index))
        if z and download is not None:
            safely(f"download {z.name}", lambda: download(z))
        say(f"[run_all] saved after '{step.id}': results folder, {n} file(s) copied to Drive, zip {z.name if z else 'none'}")

    try:
        for i, step in enumerate(steps, 1):
            rec = st["steps"][step.id]
            if rec["status"] in FINISHED_STATES:
                event(st, f"step {i}/{len(steps)} {step.id}: already finished ({rec['status']}), skipped")
                continue
            skip = None
            if step.gpu and not ctx.gpu:
                skip = SKIP_REASON_NO_GPU
            elif any(st["steps"].get(n, {}).get("status") not in FINISHED_STATES for n in step.needs if n in st["steps"]):
                bad = [n for n in step.needs if st["steps"].get(n, {}).get("status") not in FINISHED_STATES and n in st["steps"]]
                skip = f"needs {', '.join(bad)}, which did not finish ({st['steps'][bad[0]].get('status')})"
            elif step.precheck:
                skip = safely(f"precheck {step.id}", lambda: step.precheck(ctx), None)
            if skip:
                rec.update(status=SKIPPED, reason=skip)
                event(st, f"step {i}/{len(steps)} {step.id}: SKIPPED: {skip}")
                save_state(ctx, st)
                after_step(step, i)
                continue
            event(st, f"step {i}/{len(steps)} {step.id}: {step.title} (estimate {step.est_hours:.1f} h)")
            t_step = now_s()
            verdict = Verdict(FAILED, "not run", False)
            for attempt in range(1, step.max_attempts + 1):
                rec.update(status=RUNNING, attempts=attempt, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), reason="")
                save_state(ctx, st)
                try:
                    if step.prepare:
                        safely(f"prepare {step.id}", lambda: step.prepare(ctx))
                    cmd = step.build(ctx)
                except Exception as exc:                                    # noqa: BLE001 - building the command failed; recorded, not fatal
                    verdict = Verdict(FAILED, f"could not start: {type(exc).__name__}: {exc}", False)
                    break

                def tick(elapsed: float, quiet: float, step=step, i=i) -> None:
                    if now_s() - tick.last_hb >= 300:
                        tick.last_hb = now_s()
                        say(f"\n[run_all] {time.strftime('%H:%M:%S')} step {i}/{len(steps)} {step.id} attempt {attempt}: running {fmt_dur(elapsed)}, last output {fmt_dur(quiet)} ago")
                    if now_s() - last_mirror[0] >= mirror_every_s:
                        last_mirror[0] = now_s()
                        mirror(ctx.root, drive)
                tick.last_hb = now_s()                                      # type: ignore[attr-defined]
                pr = runner(cmd, log_path=ctx.logs / f"{step.id}.log", timeout_s=step.timeout_h * 3600, stall_s=step.stall_min * 60, env=ctx.env, cwd=str(ctx.repo), on_tick=tick,
                            header=f"\n===== attempt {attempt} of {step.max_attempts} at {time.strftime('%Y-%m-%d %H:%M:%S')} UTC: {' '.join(cmd)} =====")
                if pr.why in ("timeout", "stall"):
                    note, retry = _failure_note(pr.code, pr.why, pr.tail)
                    verdict = Verdict(FAILED, note, retry)
                else:
                    try:
                        verdict = step.judge(ctx, pr.code, pr.tail)
                    except Exception as exc:                                # noqa: BLE001
                        verdict = Verdict(FAILED, f"could not read the result: {type(exc).__name__}: {exc}", True)
                event(st, f"step {step.id} attempt {attempt}: {verdict.state}{(' - ' + verdict.note) if verdict.note else ''} (exit {pr.code}, {fmt_dur(pr.seconds)})")
                if verdict.state != FAILED or not verdict.retry or attempt >= step.max_attempts:
                    break
                wait = min(600, 60 * attempt * attempt)
                event(st, f"step {step.id}: trying again in {fmt_dur(wait)} (the experiment resumes from what it saved)")
                rec.update(status=FAILED, reason=f"attempt {attempt}: {verdict.note}")
                save_state(ctx, st)
                sleep(wait)
            rec.update(status=verdict.state, reason=verdict.note, wall_s=round(now_s() - t_step, 1), finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            save_state(ctx, st)
            after_step(step, i)
    except KeyboardInterrupt:
        interrupted = True
        for s in steps:                                                       # whatever was running goes back to "pending" so the next run starts it again
            if st["steps"][s.id]["status"] == RUNNING:
                st["steps"][s.id].update(status=PENDING, reason="stopped by hand; will start again")
        event(st, "stopped by hand: saving everything before leaving")
    except Exception as exc:                                                  # noqa: BLE001 - a bug in this orchestrator must not lose the results already saved
        event(st, f"INTERNAL ERROR in the run-all loop ({type(exc).__name__}: {exc}); results saved so far are kept; run the notebook again to continue")
    finally:
        save_state(ctx, st)
        safely("final summary", lambda: write_summary(ctx, steps, st, interrupted=interrupted))
        safely("final mirror", lambda: mirror(ctx.root, drive))
        z = safely("final zip", lambda: all_zip(ctx))
        if z:
            say(f"[run_all] all results in one file: {z}")
            if download is not None:
                safely("download all-results zip", lambda: download(z))
        s = ctx.root / "SUMMARY.md"
        if s.is_file():
            say("\n" + "=" * 100 + "\n" + s.read_text(encoding="utf-8"))
    return st


# --------------------------------------------------------------------------------------------------------------------------------------------------------------- CLI: the gate-stream wrapper and a command-line run

def gate_stream_main(argv: Sequence[str]) -> int:
    """Runs one clean-stream campaign (the existing, tested campaign runner) as a child of this module, so it can be killed and retried like any other step."""
    ap = argparse.ArgumentParser(prog="run_all gate-stream")
    ap.add_argument("--campaign", required=True, choices=["gate-stream-clean", "gate-stream-clean-kafka"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--saves", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--max-gpu-hours", type=float, default=3.5)
    a = ap.parse_args(list(argv))

    def on_term(_sig, _frm):                                                  # lets run_with_autosave stop its own child and write a last progress zip
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)
    from infinitune.streaming import colab_campaign as CC
    saves = Path(a.saves)
    return CC.run_gate_stream([a.campaign], seeds=a.seeds, work=Path(a.work), saves=saves, results_dir=saves.parent / "gs_results", repo_dir=a.repo, save_every_min=10.0, download_every_min=10 ** 6,
                              search_zips=(str(saves), "/content"), download=None, approved_gpu_hours=a.max_gpu_hours,
                              extra_settings={"speed": "auto", "exploratory_arms": False, "max_gpu_hours": a.max_gpu_hours})


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "gate-stream":
        return gate_stream_main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", nargs="*", default=[])
    ap.add_argument("--drive")
    a = ap.parse_args(argv)
    ctx = Ctx(root=Path(a.root), repo=Path(a.repo).resolve(), quick=a.quick)
    st = run(ctx, drive=Path(a.drive) if a.drive else None, download=None, only=a.only, force=a.force)
    return 0 if all(r["status"] in FINISHED_STATES + (SKIPPED, BUDGET) for r in st["steps"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
