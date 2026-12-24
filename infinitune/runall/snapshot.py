"""The progress zip: everything needed to continue on another machine, and at the same time the file to send back.

Layout of the run folder (always the same absolute path, because the gate registry stores absolute paths):
``state.json``, ``SUMMARY.md``, ``READ_ME_FIRST.md`` and ``samples/`` (real outputs a person reads before the long runs), ``logs/``, ``checks/`` (logs of the small checks only) and ``steps/<step id>/`` with whatever the experiment writes.

What is left out: anything that can be rebuilt or downloaded, checkpoints that a newer one replaces, and all model state of steps that are finished. A zip is written under another name
and renamed, so a file called ``infinitune_progress_*.zip`` is complete unless its download was cut; that is checked (CRC of every member) before anything is restored from it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

from infinitune.fsio import read_json

PREFIX, MANIFEST, KIND = "infinitune_progress_", "RUN_ALL_MANIFEST.json", "infinitune-run-all-progress"
SKIP_DIRS = {"__pycache__", "trainer_out", "broker", "raw", "wandb"}
SKIP_SUFFIX = (".tmp", ".part", ".db", ".db-wal", ".db-shm", ".db-journal", ".sqlite", ".sqlite3", ".lock")
WEIGHTS = (".safetensors", ".pt", ".pth", ".bin", ".gguf")
OLD_REVISION = ".rev"                           # steps/<id>.rev1: results of a step whose test had a defect, kept beside the new ones
LIVE_DB = "answers_cache"                       # lm-eval's answer cache: a SQLite file that is being written while we copy it
MAX_FILE = 600_000_000


class Damaged(RuntimeError):
    pass


def _db_copy(p: Path) -> bytes:
    """A consistent copy of a SQLite file another process is writing to (copying the bytes could give a file that cannot be opened)."""
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "copy.db"
        with contextlib.closing(sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=30)) as src, contextlib.closing(sqlite3.connect(out)) as dst:
            src.backup(dst)
        return out.read_bytes()


def _checkpoint_dirs(ck: Path) -> List[Path]:
    """Of a run's ``checkpoints`` folder only what continuing needs: ``final`` when training is over, otherwise the newest complete step."""
    if (ck / "final").is_dir():
        return [ck / "final"]
    steps = sorted((d for d in ck.glob("step_*") if (d / "trainer_state.pt").is_file()), key=lambda d: d.name)
    return steps[-1:]


def _gate_store_keep(store: Path) -> List[Path]:
    """A gate study keeps one model: the promoted first one. Its other runs are candidates whose scores are already in cycles.jsonl."""
    reg = store / "registry_v1.json"
    d = read_json(reg)
    keep = [reg] if d else []
    for v in ((d or {}).get("versions") or {}).values():
        p = Path(str((v or {}).get("adapter_path") or ""))
        if p.is_dir() and store in p.parents:
            keep.append(p)
    return keep


VANISHED = ".vanished"                            # stands for a checkpoint that was there and could not be listed
STREAM_USERS = {"clean_stream", "clean_kafka", "baselines"}     # the steps that read the prepared HuffPost streams; when all are finished the streams are left out


def _walk(base: Path, finished: bool, out: List[Path]) -> None:
    if base.is_file():
        out.append(base)
        return
    try:
        entries = sorted(base.iterdir(), key=lambda p: p.name)
    except OSError:
        return
    for p in entries:
        n = p.name
        if p.is_symlink():
            continue
        if p.is_dir():
            if n in SKIP_DIRS or n.endswith(".part") or n.startswith("damaged_"):
                continue
            if n == "checkpoints":
                got: List[Path] = []
                seen = False
                for attempt in range(0 if finished else 20):          # the trainer may replace the checkpoint while it is being listed: then list the one that replaced it
                    got = []
                    dirs = _checkpoint_dirs(p)
                    seen = seen or bool(dirs)
                    for d in dirs:
                        _walk(d, finished, got)
                    if got and all(d.is_dir() for d in dirs):
                        break
                    if not dirs and attempt >= 4:                     # nothing whole in five looks: there is none yet. One look is not enough, the old one can go before the new one is listed
                        break
                    time.sleep(0.01)
                if seen and not got:                                  # there was a checkpoint, and every look lost it to the next one: never leave it out in silence
                    got = [p / VANISHED]                              # does not exist, so make() writes the zip again
                out += got
            elif n == "gate_store":
                for store in ([] if finished else sorted(p.iterdir())):
                    for k in _gate_store_keep(store):
                        _walk(k, finished, out)
            elif finished and n == "gen_cache":
                continue
            else:
                _walk(p, finished, out)
        elif n.startswith(LIVE_DB) and n.endswith(".db"):
            if not finished:
                out.append(p)
        elif not n.endswith(SKIP_SUFFIX) and not (n.endswith(WEIGHTS) and (finished or ".failed_" in p.as_posix())):
            out.append(p)


def select(root: Path, finished: Collection[str]) -> List[Path]:
    """Files of the zip. ``run_state.pt`` comes first: it is written after the logs of the check it belongs to, so logs read later always reach at least as far."""
    root = Path(root)
    files: List[Path] = [p for p in (root / "state.json", root / "SUMMARY.md", root / "READ_ME_FIRST.md") if p.is_file()]
    for part in ("logs", "samples"):
        if (root / part).is_dir():
            _walk(root / part, False, files)
    if (root / "steps").is_dir():
        for d in sorted((root / "steps").iterdir()):
            _walk(d, d.name in finished or OLD_REVISION in d.name, files)
    ok = []
    for f in files:
        if "checkpoints" in f.parts and not f.exists():               # never dropped in silence: make() sees it missing and starts over with the newer checkpoint
            ok.append(f)
            continue
        with contextlib.suppress(OSError):
            if STREAM_USERS <= set(finished) and f.parent.name in ("streams", "clean_streams"):
                continue
            if f.stat().st_size <= MAX_FILE:
                ok.append(f)
            else:
                print(f"[save] left out of the progress zip because of its size: {f}", flush=True)
    return sorted(ok, key=lambda p: p.name != "run_state.pt")


def progress_mark(root: Path, step_id: str) -> str:
    """Changes whenever a step has saved something it can continue from. Used to tell 'fails at the same place again' from 'gets further each time'."""
    names = ("trainer_state.pt", "run_state.pt", "cycles.jsonl")
    h = hashlib.sha256()
    for f in sorted((Path(root) / "steps" / step_id).rglob("*")):
        if f.name in names or f.name.endswith("_cache.jsonl") or f.name == "gen_cache.jsonl" or f.parent.name in ("gen_cache", "parts", "stages") or f.name.endswith("_result.json"):
            with contextlib.suppress(OSError):
                st = f.stat()
                h.update(f"{f}|{st.st_size}|{st.st_mtime_ns if f.suffix == '.pt' else ''}".encode())
    return h.hexdigest()


def content_mark(root: Path, finished: Collection[str]) -> str:
    """Changes when a new download would hold something new (logs and the state file alone do not count)."""
    h = hashlib.sha256()
    for f in select(root, finished):
        if "steps" in f.relative_to(root).parts[:1] and f.suffix not in (".log",):
            with contextlib.suppress(OSError):
                h.update(f"{f}|{f.stat().st_size}|{f.stat().st_mtime_ns}".encode())
    return h.hexdigest()


def make(root: Path, dest_dir: Path, finished: Collection[str], info: Dict[str, Any], *, keep: int = 2) -> Path:
    """Write a new progress zip and delete all but the newest ``keep``. Files can change while they are read: a vanished checkpoint restarts the zip with the one that replaced it."""
    root, dest_dir = Path(root), Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    now = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime(now))
    final = dest_dir / f"{PREFIX}{stamp}_{len(set(finished))}of{info.get('n_steps', '?')}.zip"
    part = dest_dir / (final.name + ".part")
    for attempt in range(20):
        n, gone, whole = 0, None, {}
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
            for f in select(root, finished):
                arc = f.relative_to(root).as_posix()
                try:
                    if "/checkpoints/" in arc:                       # a checkpoint is only useful whole
                        zf.writestr(zipfile.ZipInfo(arc, time.gmtime()[:6]), f.read_bytes(), zipfile.ZIP_STORED)
                        whole.setdefault(f.parent, set()).add(f.name)
                    elif f.suffix == ".db":
                        with contextlib.suppress(sqlite3.Error):     # without it only the harness answers are asked again
                            zf.writestr(arc, _db_copy(f))
                            n += 1
                        continue
                    else:
                        zf.write(f, arc, zipfile.ZIP_STORED if f.suffix in WEIGHTS else None)
                    n += 1
                except FileNotFoundError:
                    if "/checkpoints/" in arc:
                        gone = arc
                        break
                except ValueError as exc:                             # a timestamp before 1980; the content is what counts
                    print(f"[save] {arc}: {exc}", flush=True)
                    zf.writestr(arc, f.read_bytes())
            for d, names in whole.items():                            # deleting takes a moment too: a half-listed folder must not pass as a checkpoint
                try:
                    now_there = {p.name for p in d.iterdir() if p.is_file() and not p.name.endswith(SKIP_SUFFIX)}
                except FileNotFoundError:
                    now_there = set()
                gone = gone or (None if now_there == names else str(d))
            if gone is None:
                zf.writestr(MANIFEST, json.dumps({"kind": KIND, "created": now, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), "root": str(root), "files": n,
                                                  "finished": sorted(finished), **info}, indent=1))
        if gone is None:
            os.replace(part, final)
            old = sorted(dest_dir.glob(PREFIX + "*.zip"), key=lambda p: p.stat().st_mtime)
            for z in [z for z in old if z != final][: max(0, len(old) - keep)]:
                z.unlink(missing_ok=True)
            return final
        time.sleep(0.05 * (attempt + 1))
    part.unlink(missing_ok=True)
    raise RuntimeError(f"checkpoints kept changing while the progress zip was written (last: {gone})")


def manifest_of(z: Path) -> Dict[str, Any]:
    try:
        with zipfile.ZipFile(z) as zf:
            man = json.loads(zf.read(MANIFEST))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise Damaged(f"{z.name} is not a complete progress file ({type(exc).__name__}); its download was probably cut") from None
    if man.get("kind") != KIND:
        raise Damaged(f"{z.name} is not a progress file of this notebook")
    return man


def candidates(search: Sequence[Path]) -> List[Path]:
    """Progress zips in the folders given, newest first. Browsers rename repeats to "name (1).zip"; the manifest's time decides, not the name. Damaged ones are reported and left out."""
    found: List[Tuple[float, Path]] = []
    for base in map(Path, search):
        for z in base.glob(PREFIX + "*.zip") if base.is_dir() else []:
            try:
                found.append((float(manifest_of(z)["created"]), z))
            except Damaged as exc:
                print(f"[resume] ignoring {exc}", flush=True)
    return [z for _, z in sorted(found, key=lambda t: t[0], reverse=True)]


def _safe(name: str) -> bool:
    p = PurePosixPath(name)
    return not p.is_absolute() and ".." not in p.parts and "\\" not in name and (p.parts[0] in ("steps", "logs") or name in (MANIFEST, "state.json", "SUMMARY.md"))


def restore(z: Path, root: Path) -> Dict[str, Any]:
    """Unpack into a run folder that holds no progress yet. Everything is checked and unpacked next to it first, so a bad zip or a kill leaves the folder as it was."""
    z, root = Path(z), Path(root)
    man = manifest_of(z)
    if (root / "state.json").exists():
        raise RuntimeError(f"{root} already holds progress")
    if man.get("root") != str(root):
        raise RuntimeError(f"{z.name} was made in {man.get('root')} and must be continued in the same folder, not in {root}")
    tmp = root.with_name(root.name + ".restoring")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        with zipfile.ZipFile(z) as zf:
            bad = [n for n in zf.namelist() if not _safe(n)]
            if bad:
                raise Damaged(f"{z.name} holds unexpected paths: {bad[:3]}")
            if len(zf.namelist()) != int(man["files"]) + 1:
                raise Damaged(f"{z.name} holds {len(zf.namelist()) - 1} files, its list says {man['files']}")
            zf.extractall(tmp)                                        # reads every member to its end, which checks its CRC
    except (zipfile.BadZipFile, EOFError, OSError) as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise Damaged(f"{z.name} is damaged ({exc})") from None
    except Damaged:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    (tmp / MANIFEST).unlink()
    if root.exists():                                                 # an empty skeleton without a state file
        shutil.rmtree(root)
    os.replace(tmp, root)
    return man


def restore_newest(search: Sequence[Path], root: Path, say: Callable[[str], None] = print) -> Optional[Dict[str, Any]]:
    """The newest zip that can really be read; a damaged one is reported and the one before it is used."""
    for z in candidates(search):
        try:
            man = restore(z, root)
            say(f"[resume] continuing from {z.name} (saved {man['created_utc']}, {len(man['finished'])} of {man.get('n_steps')} steps finished)")
            return {**man, "zip": str(z)}
        except Damaged as exc:
            say(f"[resume] {exc}; trying the one before it")
    return None
