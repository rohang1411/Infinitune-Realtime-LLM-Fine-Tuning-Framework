"""The unattended run: small checks first, then every planned test in order, saving all the time, explaining every failure, never stopping the rest because one step failed.

``start(...)`` is what the notebook calls. Stopping the cell is a pause; calling ``start`` again (same machine, or another one with the newest progress zip in /content) continues.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Set

from infinitune.fsio import atomic_write_text, read_json
from infinitune.bench.guards import ACCEPT_ENV, MARK, SAMPLES, samples_code
from infinitune.runall import browser, diagnose as D, process as P, snapshot as Z, steps as S

STATE_VERSION = 1
PENDING, RUNNING, BLOCKED, WAITING = "pending", "running", "blocked", "waiting"
FINISHED = (S.DONE, S.GAPS, S.BUDGET)
WORDS = {S.DONE: "DONE", S.GAPS: "DONE, one part missing", S.BUDGET: "STOPPED at the GPU-hours ceiling", S.FAILED: "FAILED", S.ALARM: "STOPPED BY AN ALARM", PENDING: "not started", RUNNING: "interrupted", BLOCKED: "NOT RUN (its small check failed)",
         WAITING: "NOT RUN (needs an earlier step)"}
ALARM_LINE = re.compile(re.escape(MARK) + r" \[[^\]\n]+\][^\n]*")
BACKOFF_S = (60, 120, 300, 600, 1200)
MAX_ATTEMPTS = 12
DEFAULT_ROOT = Path("/content/infinitune_run")
DEFAULT_SAVES = Path("/content/infinitune_saves")
JUDGE_MODEL_CACHE = "models--microsoft--phi-4"          # about 30 GB, only one step needs it


class RunAllStop(RuntimeError):
    """The run must not go on, and Rohan has to do something first. The message says what."""


class _Pause(Exception):
    pass


def _utc(t: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(t))


def dur(s: float) -> str:
    m = int(max(0, s) // 60)
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


def gpu_name() -> Optional[str]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
        return (r.stdout.strip().splitlines() or [None])[0] if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_commit(repo: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


@contextlib.contextmanager
def _no_interrupts(say: Callable[[str], None]) -> Iterator[None]:
    """A second press of the stop button must not cut the final save."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old = signal.signal(signal.SIGINT, lambda *_: say("[run-all] still saving; a few more seconds, please don't stop it now"))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, old)


class RunAll:
    def __init__(self, ctx: S.Ctx, steps: Sequence[S.Step], *, saves: Path, search: Sequence[Path], drive: Optional[Path] = None, send: Optional[Callable[[Path], bool]] = browser.send,
                 save_every_s: float = 300.0, download_every_s: float = 600.0, session_h: Optional[float] = None, allow_gpu_change: bool = False, run_checks: bool = True, retry_partial: bool = False,
                 must_resume: bool = False, gpu: Callable[[], Optional[str]] = gpu_name, need_gpu: bool = True, commit: Optional[str] = None, env: Optional[Dict[str, str]] = None,
                 tick_s: float = 30.0, backoff_s: Sequence[float] = BACKOFF_S, hang_quiet_s: float = 1200.0, samples_read: str = "", stop_to_read: bool = True, accepted_alarms: Optional[Dict[str, str]] = None, say: Callable[[str], None] = lambda m: print(m, flush=True)) -> None:
        self.ctx, self.steps, self.saves, self.search, self.drive, self.send = ctx, list(steps), Path(saves), [Path(p) for p in search], drive, send
        self.save_every_s, self.download_every_s, self.allow_gpu_change, self.run_checks_first = save_every_s, download_every_s, allow_gpu_change, run_checks
        self.retry_partial, self.must_resume, self.gpu, self.need_gpu, self.env = retry_partial, must_resume, gpu, need_gpu, env
        self.commit = commit or git_commit(ctx.repo)
        self.tick_s, self.backoff_s, self.hang_quiet_s, self.say = tick_s, tuple(backoff_s), hang_quiet_s, say
        self.stop_to_read = stop_to_read
        self.samples_read, self.accepted = samples_read.strip().lower(), {str(k): str(v).strip() for k, v in (accepted_alarms or {}).items()}
        if any(not v for v in self.accepted.values()):
            raise RunAllStop("every entry of ACCEPTED_ALARMS needs the reason why that number can be trusted after all. Nothing was started.")
        if self.accepted:
            self.env = {**(env if env is not None else os.environ), ACCEPT_ENV: json.dumps(self.accepted)}
        self.t0 = time.time()
        self.deadline = self.t0 + session_h * 3600 if session_h else None
        self.st: Dict[str, Any] = {}
        self.last_save = self.last_offer = time.time()
        self.last_beat = time.time()
        self.confirmed: Optional[float] = None               # when a copy last left this machine (browser confirmed, or written to Drive)
        self.confirmed_mark = ""
        self.final_sent = False                              # the zip made after the last step is confirmed off this machine, not only an earlier one
        self.warned_no_copy = False
        self.now = ""                                         # what is running, for the heartbeat
        self.current: Optional[tuple] = None                  # (record, seconds of earlier attempts, start) of the step that is running

    # -------------------------------------------------------------------------------------------------------------------------------- state

    @property
    def finished(self) -> Set[str]:
        return {sid for sid, r in self.st["steps"].items() if r["status"] in FINISHED}

    def rec(self, sid: str) -> Dict[str, Any]:
        return self.st["steps"].setdefault(sid, {"status": PENDING, "wall_s": 0.0, "attempts": 0, "revision": next((s.revision for s in self.steps if s.id == sid), 1)})

    def write_state(self) -> None:
        self.st["updated"] = _utc()
        atomic_write_text(self.ctx.root / "state.json", json.dumps(self.st, indent=1))
        atomic_write_text(self.ctx.root / "SUMMARY.md", self.summary())

    def event(self, msg: str) -> None:
        self.st["events"] = (self.st.get("events") or [])[-400:] + [f"{_utc()} {msg}"]
        self.say(f"[run-all] {msg}")

    def load(self) -> None:
        root = self.ctx.root
        old = read_json(root / "state.json")
        if old is None and (root / "state.json").exists():
            raise RunAllStop(f"{root / 'state.json'} exists but cannot be read. Delete the folder {root} and run again: it then continues from the newest progress zip in {self.saves} or /content.")
        if old is None:
            man = Z.restore_newest([*self.search, self.saves, *([self.drive] if self.drive else [])], root, self.say)
            old = read_json(root / "state.json")
            if man is None and self.must_resume:
                raise RunAllStop("CONTINUE_OLD_RUN is True but no usable infinitune_progress_*.zip was found in /content. Drag the newest one from your Downloads folder into the Files panel "
                                 "on the left, wait until its upload ring is complete, and run again. Nothing was started.")
            if man is None:
                self.say("\n" + "=" * 90 + "\nSTARTING FRESH: no progress file was found. If you wanted to CONTINUE an earlier run, stop this cell now,\n"
                         "drag the newest infinitune_progress_*.zip into the Files panel on the left, and run again.\n" + "=" * 90 + "\n")
        else:
            self.say("[resume] continuing the run that is on this machine")
        if old and old.get("version") != STATE_VERSION:
            raise RunAllStop(f"the saved progress has format {old.get('version')}, this code reads {STATE_VERSION}. Use the notebook with USE_LATEST_CODE = False.")
        self.st = old or {"version": STATE_VERSION, "created": time.time(), "run_id": f"run{int(time.time() * 1000)}", "commit": self.commit, "gpu": None, "steps": {}, "events": []}
        for s in self.steps:
            r = self.rec(s.id)
            if r["status"] == RUNNING:
                r["reason"] = "it was running when the machine or the notebook stopped; it continues from its last save"
            if r["status"] in (RUNNING, S.FAILED, S.ALARM, BLOCKED, WAITING) or (self.retry_partial and r["status"] == S.GAPS):
                r["status"] = PENDING
                r["attempts"] = 0
        if self.st["commit"] != self.commit:
            self.event(f"the code changed from {self.st['commit'][:10]} to {self.commit[:10]}; steps that are finished keep the results of the older code")
            for i, r in self.st["steps"].items():
                if r["status"] == S.GAPS:                     # new code is what a missing part waits for; the parts that worked are read from disk
                    r.update(status=PENDING, attempts=0)
                    self.event(f"{i} finished with one part missing, so it runs again with the new code")
            self.st["commit"] = self.commit
        for s in self.steps:
            self._set_aside_if_invalid(s)
            self._recheck(s)
        for code, why in self.accepted.items():
            if (self.st.get("accepted_alarms") or {}).get(code) != why:
                self.st.setdefault("accepted_alarms", {})[code] = why
                self.event(f"the alarm '{code}' was accepted by hand. Reason given: {why}")

    def _recheck(self, s: S.Step) -> None:
        """A finished result of older code can hold a number that today's alarms would have stopped. It stays on disk, but it is marked and its headline is taken away. It does not block other steps."""
        r = self.st["steps"].get(s.id) or {}
        if r.get("status") not in FINISHED or r.get("not_valid"):
            return
        found = safely(lambda: s.recheck(self.ctx, self.ctx.base(s.id)), [])
        if found:
            r.update(not_valid=found, headline="NOT VALID, do not quote (see below)")
            self.event(f"{s.id} is finished, but its saved outputs set off {len(found)} alarm(s), so its result is marked NOT VALID. First: {found[0]}")

    def _set_aside_if_invalid(self, s: S.Step) -> None:
        """A result made by a version of the step that had a defect in the test itself is kept beside the new one, and the step runs again."""
        r = self.st["steps"].get(s.id)
        if r is None or int(r.get("revision") or 1) >= s.revision:
            return
        old = int(r.get("revision") or 1)
        base = self.ctx.base(s.id)
        if r.get("gpus") and base.is_dir():
            keep = base.with_name(f"{s.id}{Z.OLD_REVISION}{old}")
            shutil.rmtree(keep, ignore_errors=True)
            base.replace(keep)
            atomic_write_text(keep / "NOT_VALID.txt", f"Results of revision {old} of this step, kept for the record. Do not use them: {s.revision_why}.\n")
            self.event(f"{s.id} runs again: {s.revision_why}. The earlier result is kept in {keep.name}")
        self.st["steps"][s.id] = {"status": PENDING, "wall_s": 0.0, "attempts": 0, "revision": s.revision,
                                  "replaces": [*(r.get("replaces") or []), {k: r.get(k) for k in ("status", "headline", "finished", "wall_s")}] if r.get("gpus") else r.get("replaces") or []}

    # -------------------------------------------------------------------------------------------------------------------------------- saving

    def save(self, *, offer: bool = False, why: str = "") -> Optional[Path]:
        """State, summary and progress zip. ``offer`` also gets a copy off this machine. A problem here is reported and never stops the run."""
        try:
            self.write_state()
            self.last_save = time.time()
            z = Z.make(self.ctx.root, self.saves, self.finished, {"n_steps": len(self.steps), "commit": self.commit, "gpu": self.st.get("gpu"), "run_id": self.st["run_id"]})
        except Exception as exc:                              # noqa: BLE001
            self.say(f"[save] WARNING: could not write the progress file ({type(exc).__name__}: {exc}); the run goes on and tries again in a few minutes")
            return None
        mb = z.stat().st_size / 1e6
        if self.drive is not None:
            try:
                self.drive.mkdir(parents=True, exist_ok=True)
                part = self.drive / (z.name + ".part")
                shutil.copyfile(z, part)
                part.replace(self.drive / z.name)
                for o in sorted(self.drive.glob(Z.PREFIX + "*.zip"), key=lambda p: p.name)[:-2]:
                    o.unlink(missing_ok=True)
                self.confirmed = time.time()
            except Exception as exc:                          # noqa: BLE001
                self.say(f"[save] WARNING: could not copy to Drive ({type(exc).__name__}: {exc})")
        if offer and self.send is not None:
            mark = safely(lambda: Z.content_mark(self.ctx.root, self.finished), "")
            self.last_offer = time.time()
            if mark and mark == self.confirmed_mark and not why:
                return z                                      # nothing new since the last download
            if self.send(z):
                self.confirmed, self.confirmed_mark, self.warned_no_copy = time.time(), mark, False
                self.last_offer = time.time()
                self.say(f"[save] {_utc()} your browser has {z.name} ({mb:.0f} MB). Keep the newest two; older ones can be deleted.")
            elif not self.warned_no_copy:
                self.warned_no_copy = True
                self.say(f"[save] WARNING: the browser did not take {z.name} ({mb:.0f} MB). The run goes on and the file is kept in {self.saves}, but if this machine is lost now, "
                         "progress since your last download is lost. Keep this tab open and allow multiple downloads, or set SAVE_TO_DRIVE = True. It is tried again every few minutes.")
        return z

    def tick(self, elapsed: float = 0.0, quiet: float = 0.0) -> None:
        if self.deadline and time.time() > self.deadline:
            raise _Pause("the session time you set is used up")
        safely(lambda: self._tick(elapsed, quiet), None)      # looking after the run must never break the run

    def _tick(self, elapsed: float, quiet: float) -> None:
        now = time.time()
        if self.current:
            r, before, t = self.current
            r["wall_s"] = round(before + now - t, 1)
        if now - self.last_beat >= 300:
            self.last_beat = now
            copy = f"last copy off this machine {dur(now - self.confirmed)} ago" if self.confirmed else "NO copy off this machine yet"
            self.say(f"[run-all] {_utc()} {self.now}: running {dur(elapsed)}, last output {dur(quiet)} ago, {copy}")
        if now - self.last_save >= self.save_every_s:
            newest = max(self.saves.glob(Z.PREFIX + "*.zip"), key=lambda p: p.stat().st_mtime, default=None)
            mb = newest.stat().st_size / 1e6 if newest else 0
            self.save(offer=now - self.last_offer >= self.download_every_s * (1 if mb < 60 else 2 if mb < 200 else 3))

    def wait(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            time.sleep(max(0.0, min(1.0, end - time.time())))
            self.tick()

    # -------------------------------------------------------------------------------------------------------------------------------- one step

    def attempt(self, step: S.Step, check: bool) -> tuple:
        base = self.ctx.base(step.id, check)
        base.mkdir(parents=True, exist_ok=True)
        log = self.ctx.root / "logs" / f"{'check_' if check else ''}{step.id}.log"
        phases = step.phases(self.ctx, base, check)

        def alarm(*texts: str) -> Optional[S.Verdict]:
            hits = [m for t in texts for m in ALARM_LINE.findall(t or "")]
            return S.Verdict(S.ALARM, hits[0], False, True) if hits else None
        limit = time.time() + (5400 if check else step.timeout_h * 3600)
        r = P.ProcResult(0, "exit", "", 0.0)
        for i, ph in enumerate(phases):
            left = max(60.0, limit - time.time())
            r = P.run_process(ph.cmd, run_id=self.st["run_id"], log_path=log, timeout_s=min(left, (ph.timeout_h or 99) * 3600), stall_s=step.stall_min * 60, hang_quiet_s=self.hang_quiet_s, env=self.env,
                              cwd=str(self.ctx.repo), on_tick=self.tick, tick_s=self.tick_s, echo=lambda s: print(s, end="", flush=True))
            bad = r.why != "exit" or r.code != 0
            if bad and ph.optional:
                self.event(f"{step.id}: '{ph.name}' did not work ({D.diagnose(r.code, r.why, r.tail).text()[:300]}); going on without it")
                r = P.ProcResult(0, "exit", r.tail, r.seconds)
                continue
            if r.why != "exit" or (bad and i < len(phases) - 1):
                if alarm(r.tail):
                    return alarm(r.tail), None
                v = S.Verdict(S.FAILED)
                return v, D.diagnose(r.code, r.why, r.tail)
        try:
            v = step.judge(self.ctx, base, check, r.code)
        except Exception as exc:                              # noqa: BLE001
            v = S.Verdict(S.FAILED, f"its result could not be read: {type(exc).__name__}: {exc}")
        if v.state in (S.FAILED, S.GAPS) and alarm(v.note, r.tail if v.state == S.FAILED else ""):
            return alarm(v.note, r.tail), None
        if v.state in (S.DONE, S.BUDGET) or v.explained:
            return v, None
        return v, D.diagnose(r.code, r.why, r.tail, v.note)

    def drive_step(self, step: S.Step, check: bool) -> tuple:
        """Attempts until it is done, or until trying again is pointless. Returns (verdict, diagnosis or None)."""
        same: Dict[str, int] = {}
        seen = None if check else Z.progress_mark(self.ctx.root, step.id)
        for n in range(1, MAX_ATTEMPTS + 1):
            if check:
                shutil.rmtree(self.ctx.base(step.id, True), ignore_errors=True)
            else:
                self.rec(step.id)["attempts"] = n
            v, d = self.attempt(step, check)
            if self.need_gpu and step.gpu and v.state != S.DONE and self.gpu() is None:
                raise RunAllStop("the GPU disappeared from this machine. Everything is saved. " + D.RULES[0][3])
            if v.state in (S.DONE, S.BUDGET) or v.retry is False or d is None:
                return v, d
            if d.retry == D.STOP_RUN:
                raise RunAllStop(f"{d.what} Everything is saved. {d.do}")
            mark = None if check else Z.progress_mark(self.ctx.root, step.id)
            if mark != seen:                                  # it got further than last time, so the earlier failures do not count against it
                same.clear()
                seen = mark
            same[d.signature] = same.get(d.signature, 0) + 1
            allowed = {D.BACKOFF: len(self.backoff_s), D.ONCE: 1}.get(d.retry, 0)
            what = f"{'check of ' if check else ''}{step.id}"
            if same[d.signature] > allowed or n == MAX_ATTEMPTS:
                return v, d
            if d.cause == "disk_full":
                self.free_disk()
            pause = self.backoff_s[same[d.signature] - 1] if d.retry == D.BACKOFF else min(self.backoff_s[0], 30)
            self.event(f"{what}: {d.what} Trying again in {pause:.0f} s ({same[d.signature]} of {allowed}); it continues from its last save")
            self.wait(pause)
        return v, d

    def free_disk(self) -> None:
        """Only things this run downloaded or made itself and can get again."""
        shutil.rmtree(self.ctx.root / "checks", ignore_errors=True)
        subprocess.run([self.ctx.python, "-m", "pip", "cache", "purge"], capture_output=True)
        hf = (self.env or {}).get("HF_HOME")
        if hf and self.rec("alpaca_judge")["status"] in FINISHED:
            shutil.rmtree(Path(hf) / "hub" / JUDGE_MODEL_CACHE, ignore_errors=True)

    def _failed(self, r: Dict[str, Any], v: S.Verdict, d: Optional[D.Diagnosis]) -> None:
        r["reason"] = v.note or (d.evidence if d else "")
        if d:
            r.update(cause=d.cause, what=d.what, do=d.do.replace(D.NOTHING, "It was retried and still failed. Run all again later: only what is not finished runs."))

    # -------------------------------------------------------------------------------------------------------------------------------- alarms and reading

    def _stop_for_alarm(self, s: S.Step, v: S.Verdict, where: str) -> None:
        r = self.rec(s.id)
        r.update(status=S.ALARM, reason=v.note, do="Do not quote any number of this step. Send the newest progress zip back.")
        r.pop("headline", None)
        code = v.note.split("[", 1)[1].split("]", 1)[0]
        raise RunAllStop(f"an alarm went off in {where} of {s.id}: this measurement cannot be trusted.\n\n  {v.note}\n\nNothing after it was started, and no GPU time is being used for it now. Everything is saved. Send back the "
                         f"newest progress zip and disconnect the GPU. To run the other steps meanwhile, add \"{s.id}\" to SKIP. Only if you have read the outputs and know why the number is right: "
                         f"ACCEPTED_ALARMS = {{\"{code}\": \"your reason\"}}. The reason is then stored with the result.")

    def _keep_samples(self, s: S.Step) -> None:
        for f in sorted(self.ctx.base(s.id, True).rglob(SAMPLES)):
            out = self.ctx.root / "samples" / f"{s.id}__{f.parent.name}.md"
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, out)

    def read_first(self) -> None:
        """The long runs start only after a person has said that they read real outputs of the untuned models. The GSM8K mistake was visible in every saved output for three weeks; nobody looked."""
        ids = {s.id for s in self.steps if self.rec(s.id)["status"] == PENDING}
        texts = {f.name: f.read_text(encoding="utf-8") for f in sorted((self.ctx.root / "samples").glob("*.md")) if f.name.split("__")[0] in ids}
        seen = self.st.setdefault("samples_read", {})
        new = {n: t for n, t in texts.items() if seen.get(n) != samples_code([t])}
        if not new:
            return
        code = samples_code(list(new.values()))
        if self.samples_read == code:
            seen.update({n: samples_code([t]) for n, t in new.items()})
            self.event(f"the outputs of {', '.join(sorted(new))} were read (code {code}); the long runs start")
            return
        if not self.stop_to_read:
            self.st["samples_not_read"] = sorted(new)
            self.say("\n\n".join(new.values()))
            self.event(f"the stop for reading is switched off, so the long runs start without it. The outputs above ({', '.join(sorted(new))}) are kept in samples/ and have to be read before any number is quoted. Alarms still stop the run")
            return
        body = "\n\n".join(new.values()) + f"\n\n# If the scores above fit what you read\n\nPut this into the settings cell and press Run all:\n\n    SAMPLES_READ = \"{code}\"\n"
        atomic_write_text(self.ctx.root / "READ_ME_FIRST.md", body)
        self.say(body)
        raise RunAllStop(f"the small checks are over. Before the long runs, read the outputs printed above (also in {self.ctx.root / 'READ_ME_FIRST.md'} and in the progress zip); it takes a few minutes. "
                         f"If a score does not fit its text, don't go on and send the zip back. If they fit, set SAMPLES_READ = \"{code}\" and Run all. The checks are not repeated.")

    # -------------------------------------------------------------------------------------------------------------------------------- the two passes

    def checks(self) -> None:
        todo = []
        for s in self.steps:
            c = self.rec(s.id).get("check") or {}
            passed = c.get("status") == S.DONE and c.get("gpu") == self.st["gpu"] and (c.get("commit") == self.commit or not c.get("gap"))   # new code repeats only a check that had a problem
            if self.rec(s.id)["status"] == PENDING and s.check_min and not passed and (not self.rec(s.id).get("gpus") or c.get("commit") != self.commit):          # a step that has already run needs a rehearsal only when the code changed
                todo.append(s)
        if not todo:
            return
        self.say(f"\n{'=' * 90}\nPART 1 of 2: a small version of {len(todo)} steps, about {sum(s.check_min or 0 for s in todo):.0f} min, so a broken one is found now and not in ten hours.\n{'=' * 90}")
        lines = []
        for i, s in enumerate(todo, 1):
            self.now = f"check {i}/{len(todo)} {s.id}"
            self.say(f"\n----- {self.now}: {s.title}")
            t = time.time()
            v, d = self.drive_step(s, True)
            r = self.rec(s.id)
            ok = v.state == S.DONE
            r["check"] = {"status": v.state, "commit": self.commit, "gpu": self.st["gpu"], "note": v.note, "seconds": round(time.time() - t)}
            safely(lambda: self._keep_samples(s), None)
            if v.state == S.ALARM:
                self._stop_for_alarm(s, v, "the small check")
            if ok:
                r.pop("reason", None)
            elif v.state == S.GAPS:                           # part of it works: worth running, and the gap is known before spending
                r["check"]["status"] = S.DONE
                r["check"]["gap"] = v.note
            else:
                r["status"] = BLOCKED
                self._failed(r, v, d)
            mark = "ok  " if ok else "PART" if v.state == S.GAPS else "FAIL"
            lines.append(f"  {mark} {s.id:<14} {dur(time.time() - t):>7}  {'' if ok else (v.note or (d.text() if d else ''))[:220]}{'' if ok or not d else ' -> ' + str(r.get('do') or d.do)}")
            shutil.rmtree(self.ctx.base(s.id, True), ignore_errors=True)
            self.save(offer=i == len(todo), why="checks")
        bad = [x for x in lines if not x.startswith("  ok")]
        self.say(f"\n{'=' * 90}\nCHECK REPORT\n" + "\n".join(lines) + ("\n\nEvery small check passed. Keep the tab open so the progress files reach your computer." if not bad else
                 "\n\nThe steps marked FAIL are left out of this run; everything else goes on without you. Send the progress zip back to get them fixed: nothing that finishes is lost.") + f"\n{'=' * 90}")

    def main_pass(self) -> None:
        todo = [s for s in self.steps if self.rec(s.id)["status"] == PENDING]
        self.say(f"\n{'=' * 90}\nPART 2 of 2: {len(todo)} steps to run, about {sum(s.est_h for s in todo):.1f} GPU hours (an estimate, never measured end to end).\n{'=' * 90}")
        for s in self.steps:
            r, i = self.rec(s.id), self.steps.index(s) + 1
            if r["status"] in FINISHED:
                self.say(f"[run-all] step {i}/{len(self.steps)} {s.id}: already {WORDS[r['status']]}, skipped")
                continue
            if r["status"] == BLOCKED:
                continue
            why = s.needs(self.ctx)
            if why:
                r.update(status=WAITING, reason=why)
                self.event(f"step {i}/{len(self.steps)} {s.id}: not run, because {why}")
                continue
            if self.deadline and not s.resumable and self.deadline - time.time() < s.est_h * 3600 * 1.3:
                r.update(status=WAITING, reason="it cannot be paused, and not enough of the session time you set is left; it runs next time")
                self.event(f"step {i}/{len(self.steps)} {s.id}: {r['reason']}")
                continue
            self.now = f"step {i}/{len(self.steps)} {s.id}"
            self.event(f"{self.now} starts: {s.title} (about {s.est_h:.1f} h)" + ("" if s.resumable else ". PLEASE DON'T PAUSE THIS ONE: it is a live run and would start again from its beginning"))
            r.update(status=RUNNING, started=_utc())
            for k in ("reason", "cause", "what", "do"):
                r.pop(k, None)
            r["gpus"] = sorted({*(r.get("gpus") or []), str(self.st["gpu"])})
            self.write_state()
            self.current = (r, r.get("wall_s") or 0.0, time.time())
            try:
                v, d = self.drive_step(s, False)
            finally:
                r["wall_s"], self.current = round(self.current[1] + time.time() - self.current[2], 1), None
            r.update(status=v.state, finished=_utc())
            if v.state == S.ALARM:
                self._stop_for_alarm(s, v, "the run")
            if v.state != S.DONE or v.note:
                self._failed(r, v, d)
            if v.state in FINISHED:
                base = self.ctx.base(s.id)
                r["headline"] = safely(lambda: s.headline(self.ctx, base), "")
                r["warnings"] = safely(lambda: s.warnings(self.ctx, base), []) + ([f"it ran on more than one GPU type: {', '.join(r['gpus'])}"] if len(r["gpus"]) > 1 else [])
                self.show_reports(s)
                if s.id == "alpaca_judge" and (self.env or {}).get("HF_HOME"):
                    shutil.rmtree(Path(self.env["HF_HOME"]) / "hub" / JUDGE_MODEL_CACHE, ignore_errors=True)
            self.event(f"{self.now}: {WORDS[v.state]} after {dur(r['wall_s'])}. {r.get('headline') or ''} {r.get('reason') or ''}".rstrip())
            for w in r.get("warnings") or []:
                self.event(f"CHECK THIS in {s.id}: {w}")
            self.save(offer=True, why="step finished")

    def second_chance(self) -> None:
        """A download server that was down, a hang, a crash: hours later it may work, and nobody is there to press the button."""
        again = [s.id for s in self.steps if self.rec(s.id)["status"] in (S.FAILED, BLOCKED) and self.rec(s.id).get("cause") in D.SECOND_CHANCE]
        if not again:
            return
        self.event(f"everything else is over, so {', '.join(again)} gets one more chance (the cause may be gone by now)")
        for s in self.steps:
            if s.id in again or self.rec(s.id)["status"] == WAITING:
                self.rec(s.id)["status"] = PENDING
        if self.run_checks_first:
            self.checks()
        self.main_pass()

    def show_reports(self, s: S.Step) -> None:
        for pat in s.reports:
            for f in safely(lambda: sorted(self.ctx.root.joinpath("steps", s.id).glob(pat) if not pat.startswith("../") else self.ctx.root.joinpath("steps").glob(pat[3:])), []):
                self.say("\n" + "-" * 90 + "\n" + safely(lambda: f.read_text(encoding="utf-8")[:8000], "") + "\n" + "-" * 90)

    # -------------------------------------------------------------------------------------------------------------------------------- summary

    def summary(self) -> str:
        L = ["# Infinitune: all planned tests", "", f"Updated {_utc()}. GPU: {self.st.get('gpu')}. Code: {self.st['commit'][:10]}.", "",
             "This page repeats what the result files say. The rules of every test were written down before any run.", "", "| step | state | time | result file says |", "|---|---|---|---|"]
        problems = []
        for s in self.steps:
            r = self.rec(s.id)
            L.append(f"| {s.id}: {s.title} | {WORDS[r['status']]} | {dur(r['wall_s']) if r.get('wall_s') else '-'} | {r.get('headline') or ''} |")
            if r["status"] not in (S.DONE, PENDING, RUNNING):
                problems.append(f"- **{s.id}**: {WORDS[r['status']]}. {(r.get('what') + ' ') if r.get('what') else ''}{str(r.get('reason') or '')[:500]}{' What to do: ' + r['do'] if r.get('do') else ''}")
            problems += [f"- **{s.id}**, NOT VALID: {w}" for w in r.get("not_valid") or []]
            problems += [f"- **{s.id}**, check this: {w}" for w in r.get("warnings") or []]
            problems += [f"- **{s.id}**: an earlier result ({o.get('headline') or 'no headline'}) is not valid and is replaced by a new run, because {s.revision_why}" for o in r.get("replaces") or []]
            if r["status"] == S.DONE and r.get("reason"):
                problems.append(f"- **{s.id}**: {r['reason']}")
        if self.st.get("samples_not_read"):
            problems.append(f"- nobody read these outputs of the untuned models before the long runs, because the stop for reading was switched off: {', '.join(self.st['samples_not_read'])}. Read them in `samples/` before a number of these steps is quoted")
        problems += [f"- the alarm `{c}` was accepted by hand, because: {w}" for c, w in (self.st.get("accepted_alarms") or {}).items()]
        return "\n".join(L + (["", "## Needs a look", ""] + problems if problems else [])) + "\n"

    # -------------------------------------------------------------------------------------------------------------------------------- the whole run

    def machine_checks(self) -> None:
        name = self.gpu()
        if self.need_gpu and name is None:
            raise RunAllStop("no GPU. Runtime -> Change runtime type -> L4 GPU, then Run all again. Nothing was started.")
        old = self.st.get("gpu")
        open_steps = [s.id for s in self.steps if s.gpu and self.rec(s.id).get("gpus") and self.rec(s.id)["status"] not in FINISHED]
        if old and name != old and open_steps and not self.allow_gpu_change:
            raise RunAllStop(f"this machine has a {name}, but {', '.join(open_steps)} is half done on a {old}. Mixing the two would make its numbers hard to defend. "
                             f"Choose a {old} runtime and run again, or set ALLOW_GPU_CHANGE = True to go on anyway. Nothing was started and nothing is lost.")
        if old and name != old:
            self.event(f"the GPU changed from {old} to {name}")
        self.st["gpu"] = name
        free = shutil.disk_usage(self.ctx.root).free / 2 ** 30
        self.say(f"[run-all] GPU {name}; {free:.0f} GB of disk free; code {self.commit[:10]}")
        if free < 70 and any(self.rec(s.id)["status"] not in FINISHED and s.id in ("alpaca_judge", "loadtest") for s in self.steps):
            self.event(f"only {free:.0f} GB of disk is free; the judge model (about 30 GB) and vLLM (about 15 GB) may not fit. The other steps are not affected")

    def run(self) -> Dict[str, Any]:
        end = ""
        self.load()                                           # a RunAllStop from these lines goes straight to the reader: nothing has run yet, so there is nothing to save
        self.ctx.root.mkdir(parents=True, exist_ok=True)
        left = P.kill_marked(self.st["run_id"])
        if left:
            self.event(f"stopped {left} process(es) an earlier attempt had left behind")
        self.machine_checks()
        try:
            self.write_state()
            if self.run_checks_first:
                self.checks()
            self.read_first()
            self.main_pass()
            self.second_chance()
        except KeyboardInterrupt:
            end = "PAUSED. Press Run all to continue on this machine. On a new machine: put the newest infinitune_progress_*.zip into /content first."
        except _Pause as exc:
            end = f"PAUSED: {exc}. Run all continues it."
        except RunAllStop as exc:
            end = f"STOPPED: {exc}"
        except Exception as exc:                              # noqa: BLE001 - a bug here must not cost results
            traceback.print_exc()
            end = f"STOPPED by a bug in the run-all code ({type(exc).__name__}: {exc}). Results are saved. Run all continues; if it stops again, send the progress zip back."
        with _no_interrupts(self.say):
            P.kill_marked(self.st["run_id"])
            for s in self.steps:
                r = self.rec(s.id)
                if r["status"] == RUNNING:
                    r.update(status=PENDING, reason="paused; it continues from its last save" if s.resumable else "paused; this live run starts again from its beginning")
            if end:
                self.event(end)
            t_end = time.time()
            z = self.save(offer=True, why="end")
            self.final_sent = bool(self.confirmed and self.confirmed >= t_end)
            open_ = [s.id for s in self.steps if self.rec(s.id)["status"] not in FINISHED]
            self.say("\n" + "=" * 90 + "\n" + self.summary() + "=" * 90)
            if end:
                self.say(end)
            elif open_:
                self.say(f"The run is over, but {', '.join(open_)} did not finish; the list above says why. Send back the newest progress zip.")
            else:
                self.say("ALL TESTS FINISHED. Send back the newest progress zip.")
            if z:
                self.say(f"Newest progress file: {z}" + ("" if self.confirmed and time.time() - self.confirmed < 900 else
                         "\nIt has NOT been confirmed on your computer: before you disconnect, right-click it in the Files panel and choose Download."))
            if not end:
                self.say("While this machine is connected, the GPU costs compute units: Runtime -> Disconnect and delete runtime, once you have the file.")
        self.st["ended"] = end or "finished"
        return self.st


def safely(fn: Callable[[], Any], default: Any) -> Any:
    try:
        return fn()
    except Exception as exc:                                  # noqa: BLE001 - bookkeeping only
        print(f"[run-all] note: {type(exc).__name__}: {exc}", flush=True)
        return default


def start(repo: str, *, only: Optional[Sequence[str]] = None, skip: Sequence[str] = (), root: Path = DEFAULT_ROOT, saves: Path = DEFAULT_SAVES, search: Sequence[str] = ("/content",), drive: Optional[str] = None,
          env: Optional[Dict[str, str]] = None, disconnect_when_done: bool = False, e2e_seeds: Sequence[int] = (42,), **kw: Any) -> Dict[str, Any]:
    """Notebook entry point. Leaving steps out with ``only``/``skip`` hides them from this session; their progress is kept."""
    steps = S.all_steps()
    ids = [s.id for s in steps]
    wrong = [x for x in [*(only or []), *skip] if x not in ids]
    if wrong:
        raise RunAllStop(f"unknown step name(s) {wrong}. The names are: {', '.join(ids)}. Nothing was started.")
    steps = [s for s in steps if (not only or s.id in only) and s.id not in skip]
    ra = RunAll(S.Ctx(root=Path(root), repo=Path(repo), e2e_seeds=tuple(e2e_seeds)), steps, saves=saves, search=[Path(p) for p in search], drive=Path(drive) if drive else None, env=env, **kw)
    st = ra.run()
    over = st["ended"] == "finished" or st["ended"].startswith("STOPPED: an alarm")          # after an alarm nothing can go on without a person either, and an idle GPU costs the same as a busy one
    if not (disconnect_when_done and over):
        return st
    for _ in range(10):                                       # the browser may have missed the last file; the machine is given back only when it has it
        if ra.final_sent:
            break
        time.sleep(60)
        t = time.time()
        ra.save(offer=True, why="end")
        ra.final_sent = bool(ra.confirmed and ra.confirmed >= t)
    if ra.final_sent:
        ra.say("The browser has the final file, so the GPU is given back now.")
        from google.colab import runtime                      # type: ignore
        runtime.unassign()
    else:
        ra.say("The final file has NOT reached your computer, so this machine stays connected. Download the newest progress zip from the Files panel, then Runtime -> Disconnect and delete runtime.")
    return st
