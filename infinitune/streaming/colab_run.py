"""Never lose progress on a free Colab VM that has no Drive: copy what a resume needs into one zip at regular intervals, hand it to the browser for download,
and read such a zip back on a fresh VM. Also runs a long command (the experiment CLI) while doing so.

What a resume needs (and nothing else): the prepared data (deterministic, but small), the stage markers, the pre-registration, every run's gate logs and score files,
and the newest ``run_state.pt`` of each run. Model weights, Hugging Face caches and trainer output folders are not included.

Consistency: ``run_state.pt`` is written after the gate files of the check it belongs to. The zip therefore reads each ``run_state.pt`` FIRST, then the logs, so the logs
in a copy always reach at least as far as its state; the resume path drops the lines past the saved boundary (and a half-written last line).
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, List, Optional, Sequence, Tuple

LATEST = "progress_latest.zip"
EXCLUDED_DIRS = {"trainer_out", "broker", "__pycache__"}
TOP_FILES = ("prereg.json", "budget_estimate.json", "STOPPED_AFTER_PROBE.txt", "STOPPED_BUDGET.txt", "EXPERIMENT.txt")
TOP_DIRS = ("stages", "data", "preflight", "speed", "probe", "calibration", "runs", "kafka", "results")
MANIFEST = "PROGRESS_MANIFEST.json"


def _files(work: Path) -> List[Path]:
    out: List[Path] = []
    for name in TOP_FILES:
        if (work / name).is_file():
            out.append(work / name)
    for top in TOP_DIRS:
        base = work / top
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
            for fn in sorted(filenames):
                if fn.endswith((".tmp", ".part")) or (fn == "run_state.pt" and ".failed_" in Path(dirpath).as_posix()):
                    continue                    # scratch files, and the heavy state of an attempt that already failed (its logs are kept as evidence)
                out.append(Path(dirpath) / fn)
    # run_state first (see the module docstring), everything else after it
    return sorted(out, key=lambda p: (p.name != "run_state.pt", ))


def experiment_of(work: Path) -> str:
    """Which experiment a work folder belongs to: "v2" for the confirmation run, "clean" for the clean-stream test (marker file EXPERIMENT.txt), otherwise the first experiment, "v1"."""
    f = Path(work) / "EXPERIMENT.txt"
    if not f.is_file():
        return "v1"
    return f.read_text(encoding="utf-8").strip() or "v1"


def _run_progress(work: Path) -> Dict[str, Optional[int]]:
    prog: Dict[str, Optional[int]] = {}
    for gate in list(work.glob("calibration/gate")) + list(work.glob("runs/seed_*/gate")) + list(work.glob("kafka/seed_*/gate")):
        checks = gate / "checks.jsonl"
        last = None
        if checks.is_file():
            for ln in checks.read_text(encoding="utf-8", errors="replace").splitlines():
                with contextlib.suppress(ValueError):
                    last = json.loads(ln).get("step", last)
        prog[gate.parent.relative_to(work).as_posix()] = last
    return prog


def make_progress_zip(work: Path, dest_dir: Path, name: str = LATEST, *, results_only: bool = False) -> Tuple[Path, int, int]:
    """Write ``dest_dir/name`` atomically. Returns (path, bytes, number of files).
    ``results_only`` leaves out what is large and can be rebuilt or is not evidence (run_state.pt, the stream files, which are fixed by the hashed prep manifest): the file to send back."""
    work, dest_dir = Path(work), Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / name
    tmp = dest_dir / (name + ".part")
    files = _files(work)
    if results_only:
        files = [f for f in files if f.name != "run_state.pt" and "data/streams/" not in f.relative_to(work).as_posix() and "data/clean_streams/" not in f.relative_to(work).as_posix()]
    n = 0
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for f in files:
            try:
                zf.write(f, arcname=PurePosixPath(f.relative_to(work).as_posix()).as_posix())
                n += 1
            except FileNotFoundError:          # a scratch file that was replaced while we read; the real files are written atomically
                continue
        zf.writestr(MANIFEST, json.dumps({"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": n, "experiment": experiment_of(work), "run_progress_last_check_step": _run_progress(work),
                                          "note": "drop this zip into /content on a fresh VM and run the notebook again; it resumes from the saved boundary"}, indent=1))
    os.replace(tmp, final)
    return final, final.stat().st_size, n


def _safe_member(name: str) -> bool:
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and (name == MANIFEST or p.parts[0] in TOP_DIRS or name in TOP_FILES)


def newest_progress_zip(search: Sequence[Path], experiment: Optional[str] = None) -> Optional[Path]:
    """The newest progress zip in the folders given. With ``experiment`` ("v1" or "v2"), only zips of that experiment count: a zip of the first experiment must never be
    restored into the confirmation run's folder or the other way round (a zip without the field is a first-experiment zip)."""
    best: Optional[Tuple[str, Path]] = None
    for base in map(Path, search):
        if not base.is_dir():
            continue
        for z in base.glob("progress*.zip"):
            with contextlib.suppress(zipfile.BadZipFile, KeyError, ValueError, OSError):
                with zipfile.ZipFile(z) as zf:
                    man = json.loads(zf.read(MANIFEST))
                    created = man["created_utc"]
                if experiment is not None and man.get("experiment", "v1") != experiment:
                    continue
                if best is None or created > best[0]:
                    best = (created, z)
    return best[1] if best else None


def restore_progress_zip(zip_path: Path, work: Path, *, log: Callable[[str], None] = print) -> Dict[str, object]:
    """Unpack a progress zip into an empty work folder. Refuses to merge into a folder that already has progress (two partial states must never be mixed)."""
    work = Path(work)
    if (work / "stages").is_dir() and any((work / "stages").iterdir()):
        raise RuntimeError(f"{work} already holds progress; not restoring {zip_path} on top of it (delete the folder first if that is what you want)")
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"{zip_path} is damaged (first bad member: {bad}); use the previous download")
        names = zf.namelist()
        unsafe = [n for n in names if not _safe_member(n)]
        if unsafe:
            raise RuntimeError(f"{zip_path} contains unexpected paths and was not restored: {unsafe[:5]}")
        manifest = json.loads(zf.read(MANIFEST))
        work.mkdir(parents=True, exist_ok=True)
        for n in names:
            if n == MANIFEST:
                continue
            dst = work / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(n) as src, dst.open("wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
    log(f"[resume] restored {manifest['files']} files from {zip_path.name} (made {manifest['created_utc']}); last gate check per run: {manifest['run_progress_last_check_step']}")
    return manifest


def default_download(path: Path) -> None:
    """Colab: hand the file to the browser. Kaggle: copy to the notebook output. Elsewhere: nothing to do (the file stays where it is)."""
    if Path("/kaggle/working").is_dir():
        shutil.copy2(path, "/kaggle/working/")
        return
    try:
        from google.colab import files           # type: ignore
    except ImportError:
        return
    from infinitune.runall import browser
    if not browser.send(Path(path)):             # works while the cell is still running; files.download only starts once the cell has ended
        files.download(str(path))


def run_with_autosave(cmd: Sequence[str], work: Path, *, log_file: Path, save_dir: Path, save_every_s: float = 600.0, download_every_s: float = 600.0,
                      download: Optional[Callable[[Path], None]] = default_download, env: Optional[Dict[str, str]] = None, cwd: Optional[str] = None,
                      echo: Callable[[str], None] = lambda s: print(s, end="", flush=True)) -> int:
    """Run ``cmd``, show its output, and from THIS (main) thread write a progress zip every ``save_every_s`` and offer it for download every ``download_every_s``
    (Colab only lets the notebook's own thread start a browser download). At the end, and if the cell is interrupted, a last zip is written and offered."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    q: "queue.Queue[Optional[str]]" = queue.Queue()
    proc = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env, cwd=cwd, start_new_session=True)

    def reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            q.put(line)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    t_save = t_dl = time.time()
    stamped: List[Path] = []

    def save(offer: bool) -> None:
        nonlocal stamped
        try:
            z, size, n = make_progress_zip(work, save_dir)
            echo(f"\n[autosave] {time.strftime('%H:%M:%S')} progress saved: {z.name}, {size / 1e6:.0f} MB, {n} files\n")
            if offer and download is not None:
                stamp = save_dir / f"progress_{time.strftime('%Y%m%d_%H%M%S')}.zip"
                shutil.copy2(z, stamp)
                download(stamp)
                for old in stamped:
                    if old != stamp:
                        with contextlib.suppress(OSError):
                            old.unlink()
                stamped = [stamp]
                echo(f"[autosave] offered {stamp.name} for download (allow multiple downloads in the browser if it asks)\n")
        except Exception as exc:       # saving must never kill the run; the message is printed and the next interval tries again
            echo(f"\n[autosave] WARNING: could not save or offer progress: {type(exc).__name__}: {exc}\n")

    interrupted = False
    try:
        with log_file.open("a", encoding="utf-8") as fh:
            done = False
            while not done:
                try:
                    line = q.get(timeout=2.0)
                    if line is None:
                        done = True
                    else:
                        echo(line)
                        fh.write(line)
                        fh.flush()
                except queue.Empty:
                    pass
                now = time.time()
                if now - t_save >= save_every_s:
                    offer = now - t_dl >= download_every_s
                    save(offer)
                    t_save = time.time()
                    if offer:
                        t_dl = t_save
    except KeyboardInterrupt:
        interrupted = True
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        echo("\n[autosave] interrupted: saving progress before leaving\n")
    finally:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=30)
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        save(True)
    if interrupted:
        raise KeyboardInterrupt
    return int(proc.returncode if proc.returncode is not None else 1)
