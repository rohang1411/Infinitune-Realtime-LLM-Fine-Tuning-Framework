"""Run one step as its own process tree: log it, show it, notice when it hangs, and be able to stop every process it started."""
from __future__ import annotations

import contextlib
import os
import queue
import re
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

MARK = "INFINITUNE_RUN_ALL_ID"                 # in the environment of every process a step starts, so grandchildren in their own sessions (broker, servers) can be found too
_BAR = re.compile(r"\d+%\|")                   # tqdm


@dataclass
class ProcResult:
    code: int
    why: str                                   # exit | timeout | stall | hang
    tail: str
    seconds: float


def marked_pids(run_id: str) -> List[int]:
    want, out = f"{MARK}={run_id}".encode(), []
    for p in Path("/proc").glob("[0-9]*"):
        with contextlib.suppress(OSError):
            if int(p.name) != os.getpid() and want in (p / "environ").read_bytes().split(b"\0"):
                out.append(int(p.name))
    return out


def kill_marked(run_id: str, grace_s: float = 20.0) -> int:
    """Stop every process of this run (and only of this run). Returns how many there were."""
    pids = marked_pids(run_id)
    for pid in pids:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)
    end = time.time() + grace_s
    while marked_pids(run_id) and time.time() < end:
        time.sleep(0.2)
    for pid in marked_pids(run_id):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
    return len(pids)


def cpu_seconds(run_id: str) -> float:
    total = 0.0
    for pid in marked_pids(run_id):
        with contextlib.suppress(OSError, ValueError, IndexError):
            f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            total += (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
    return total


def gpu_util() -> Optional[float]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        return max(float(x) for x in r.stdout.split()) if r.returncode == 0 and r.stdout.split() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class HangWatch:
    """A step is hung when for ``quiet_s`` it printed nothing AND used neither the CPU nor the GPU. Quiet but busy (a long evaluation) is not a hang."""

    def __init__(self, run_id: str, quiet_s: float, util: Callable[[], Optional[float]] = gpu_util, cpu: Optional[Callable[[], float]] = None) -> None:
        self.quiet_s, self.util, self.cpu = quiet_s, util, cpu or (lambda: cpu_seconds(run_id))
        self.idle_since: Optional[float] = None
        self.last: Optional[tuple] = None

    def hung(self, now: float, since_output: float) -> bool:
        if since_output < min(120.0, self.quiet_s / 4):
            self.idle_since = self.last = None
            return False
        c = self.cpu()
        busy = True
        if self.last is not None and now > self.last[0]:
            busy = (c - self.last[1]) / (now - self.last[0]) > 0.05 or (self.util() or 0.0) >= 5.0
        self.last = (now, c)
        if busy:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
        return since_output >= self.quiet_s and self.idle_since is not None and now - self.idle_since >= self.quiet_s / 2


class Echo:
    """What the notebook shows. Everything goes to the log file; the page gets no more than it can hold over many hours (a progress bar at most every 20 s, a burst is cut)."""

    def __init__(self, out: Callable[[str], None], bar_every_s: float = 20.0, burst: int = 60, window_s: float = 10.0) -> None:
        self.out, self.bar_every_s, self.burst, self.window_s = out, bar_every_s, burst, window_s
        self.last_bar = 0.0
        self.times: "deque[float]" = deque()
        self.hidden = 0

    def __call__(self, line: str) -> None:
        now = time.time()
        if _BAR.search(line):
            if now - self.last_bar < self.bar_every_s:
                return
            self.last_bar = now
        while self.times and now - self.times[0] > self.window_s:
            self.times.popleft()
        if len(self.times) >= self.burst:
            self.hidden += 1
            return
        if self.hidden:
            self.out(f"[... {self.hidden} lines not shown here; they are in the log file]\n")
            self.hidden = 0
        self.times.append(now)
        self.out(line if line.endswith("\n") else line + "\n")


def run_process(cmd: Sequence[str], *, run_id: str, log_path: Path, timeout_s: float, stall_s: float, hang_quiet_s: float = 1200.0, env: Optional[Dict[str, str]] = None, cwd: Optional[str] = None,
                on_tick: Optional[Callable[[float, float], None]] = None, tick_s: float = 30.0, echo: Callable[[str], None] = lambda s: print(s, end="", flush=True), grace_s: float = 20.0,
                watch: Optional[HangWatch] = None) -> ProcResult:
    """``on_tick(elapsed, since_output)`` runs about every ``tick_s`` in THIS thread (Colab only lets the notebook's own thread talk to the browser). A KeyboardInterrupt stops the
    whole tree and is raised again."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    q: "queue.Queue[Optional[str]]" = queue.Queue()
    t0 = last_out = last_tick = time.time()
    tail: "deque[str]" = deque(maxlen=200)
    show = Echo(echo)
    watch = watch or HangWatch(run_id, hang_quiet_s)
    proc = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True, bufsize=1, errors="replace", cwd=cwd, start_new_session=True,
                            env={**(env or os.environ), MARK: run_id})

    def read() -> None:
        with contextlib.suppress(ValueError, OSError):
            for line in proc.stdout:                                  # type: ignore[union-attr]
                q.put(line)
        q.put(None)
    threading.Thread(target=read, daemon=True).start()
    why, ended = "exit", False
    try:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} UTC: {' '.join(map(str, cmd))} =====\n")
            fh.flush()
            while why == "exit":
                try:
                    line = q.get(timeout=min(1.0, tick_s))
                    if line is None:
                        ended = True
                        break
                    last_out = time.time()
                    tail.append(line)
                    fh.write(line)
                    fh.flush()
                    show(line)
                except queue.Empty:
                    if proc.poll() is not None and time.time() - last_out > 5:      # the step ended but a process it left behind still holds the pipe open
                        ended = True
                        break
                now = time.time()
                if now - last_tick >= tick_s:
                    spent = time.time()
                    if on_tick is not None:
                        on_tick(now - t0, now - last_out)
                    last_tick = time.time()
                    if last_tick - spent > tick_s:                    # a slow save is not the step's silence
                        last_out = max(last_out, last_tick - (now - last_out))
                    if watch.hung(last_tick, last_tick - last_out):
                        why = "hang"
                if why == "exit" and now - t0 > timeout_s:
                    why = "timeout"
                elif why == "exit" and time.time() - last_out > stall_s:
                    why = "stall"
            if why != "exit":
                msg = f"\n[run-all] stopping this step: {why} after {(time.time() - t0) / 60:.0f} min\n"
                fh.write(msg)
                echo(msg)
    finally:                                                          # normal end, limit reached or KeyboardInterrupt: nothing of this step stays behind
        if ended:                                                     # its output is closed: give it time to exit by itself, so its own exit code is the one we report
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=60)
        kill_marked(run_id, grace_s)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=30)
    return ProcResult(int(proc.returncode if proc.returncode is not None else -9), why, "".join(tail), time.time() - t0)
