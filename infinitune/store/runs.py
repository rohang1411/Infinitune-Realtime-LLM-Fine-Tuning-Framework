"""Run store (WP-1.8): SQLite index plus plain run directories. No server, nothing to install.

    runs/<run_id>/config.resolved.yaml  config.diff.yaml  manifest.json  events.jsonl  metrics.jsonl
                  evals/<eval_id>/{summary.json,predictions.jsonl}  checkpoints/  logs/  summary.json

The directory is the source of truth; the SQLite file is an index that ``reindex()`` can rebuild from it.
State survives a process restart: ``recover()`` marks runs that were mid-flight as ``stopped`` (resumable when a
checkpoint exists) instead of leaving them ``running`` forever.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from infinitune.provenance import Provenance, git_sha, hardware_summary, stable_hash, write_summary
from infinitune.store.events import EventBus, EventLog, scrub
from infinitune.store.state import RESUMABLE, TERMINAL, RunStateError, check_transition

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(
  run_id TEXT PRIMARY KEY, name TEXT, state TEXT NOT NULL, created REAL, updated REAL,
  config_hash TEXT, path TEXT, heartbeat REAL, error TEXT, tags TEXT);
CREATE INDEX IF NOT EXISTS runs_state ON runs(state);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""
STORE_VERSION = "1"
_SAFE = re.compile(r"[^a-z0-9]+")


class RunNotFound(KeyError):
    pass


def _slug(name: str) -> str:
    return _SAFE.sub("-", name.lower()).strip("-")[:32] or "run"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


class RunStore:
    def __init__(self, root: os.PathLike):
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.root / "index.sqlite"), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._db.execute("INSERT OR IGNORE INTO meta VALUES('store_version', ?)", (STORE_VERSION,))
        self.bus = EventBus()
        self._logs: Dict[str, EventLog] = {}

    # ------------------------------------------------------------------ helpers

    def path(self, run_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}", run_id) or ".." in run_id:
            raise RunNotFound(run_id)
        return self.runs_dir / run_id

    def log(self, run_id: str) -> EventLog:
        with self._lock:
            if run_id not in self._logs:
                self._logs[run_id] = EventLog(self.path(run_id) / "events.jsonl")
            return self._logs[run_id]

    def _row(self, run_id: str) -> sqlite3.Row:
        row = self._db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFound(run_id)
        return row

    def emit(self, run_id: str, kind: str, data: Optional[Dict[str, Any]] = None, **meta: Any) -> Dict[str, Any]:
        ev = self.log(run_id).append(kind, data, run_id=run_id, **meta)
        self.bus.publish(run_id, ev)
        return ev

    # ------------------------------------------------------------------ lifecycle

    def create_run(self, config: Dict[str, Any], *, name: Optional[str] = None, config_diff: Optional[Dict[str, Any]] = None,
                   dataset_sha: Optional[str] = None, tags: Optional[List[str]] = None, doctor: Optional[Dict[str, Any]] = None,
                   lock_hash: Optional[str] = None) -> str:
        name = name or config.get("project", {}).get("name") or "run"
        with self._lock:
            run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(name)}-{secrets.token_hex(2)}"
            d = self.path(run_id)
            (d / "checkpoints").mkdir(parents=True)
            (d / "evals").mkdir()
            (d / "logs").mkdir()
            safe = scrub(config)
            _atomic_write(d / "config.resolved.yaml", yaml.safe_dump(safe, sort_keys=False, allow_unicode=True))
            if config_diff is not None:
                _atomic_write(d / "config.diff.yaml", yaml.safe_dump(scrub(config_diff), sort_keys=False, allow_unicode=True))
            prov = Provenance.capture(run_id=run_id, config_hash=stable_hash(config), dataset_sha=dataset_sha,
                                      model_revision=(config.get("model") or {}).get("revision"), seed=(config.get("splits") or {}).get("seed"))
            manifest = {"run_id": run_id, "created": time.time(), "provenance": prov.to_dict(), "lock_hash": lock_hash,
                        "doctor": scrub(doctor) if doctor else None, "store_version": STORE_VERSION, "git_sha": git_sha()}
            _atomic_write(d / "manifest.json", json.dumps(manifest, indent=2, default=str))
            now = time.time()
            self._db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)",
                             (run_id, name, "created", now, now, stable_hash(config), str(d), now, None, json.dumps(tags or [])))
        self.emit(run_id, "state", {"from": None, "to": "created"})
        return run_id

    def get(self, run_id: str) -> Dict[str, Any]:
        r = dict(self._row(run_id))
        r["tags"] = json.loads(r.get("tags") or "[]")
        return r

    def list_runs(self, state: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM runs", []
        if state:
            q += " WHERE state=?"; args.append(state)
        q += " ORDER BY created DESC LIMIT ?"; args.append(int(limit))
        return [dict(r) for r in self._db.execute(q, args).fetchall()]

    def has_checkpoint(self, run_id: str) -> bool:
        ck = self.path(run_id) / "checkpoints"
        return ck.is_dir() and any(ck.iterdir())

    def transition(self, run_id: str, new: str, reason: str = "", **data: Any) -> None:
        with self._lock:
            row = self._row(run_id)
            old = row["state"]
            check_transition(old, new)
            if old in RESUMABLE and new == "queued" and old != "paused" and not self.has_checkpoint(run_id):
                # restarting from scratch is a new run, not a resume: keep the history honest
                raise RunStateError(f"cannot resume {run_id}: no checkpoint exists; start a new run")
            self._db.execute("UPDATE runs SET state=?, updated=?, error=? WHERE run_id=?",
                             (new, time.time(), reason if new == "failed" else None, run_id))
        self.emit(run_id, "state", {"from": old, "to": new, "reason": reason, **data})

    def heartbeat(self, run_id: str) -> None:
        self._db.execute("UPDATE runs SET heartbeat=? WHERE run_id=?", (time.time(), run_id))

    def stop_requested(self, run_id: str) -> bool:
        return (self.path(run_id) / "STOP").exists()

    def request_stop(self, run_id: str) -> None:
        (self.path(run_id) / "STOP").write_text("stop", encoding="utf-8")
        self.emit(run_id, "stop_requested")

    def recover(self, stale_after: float = 120.0) -> List[str]:
        """After a restart: runs that claim to be active but stopped heart-beating become ``stopped`` (resumable)."""
        moved = []
        active = ("validating", "fit_check", "probing", "queued", "running", "finishing")
        now = time.time()
        for r in self._db.execute(f"SELECT run_id,state,heartbeat FROM runs WHERE state IN ({','.join('?' * len(active))})", active).fetchall():
            if now - (r["heartbeat"] or 0) > stale_after:
                self._db.execute("UPDATE runs SET state='stopped', updated=? WHERE run_id=?", (now, r["run_id"]))
                self.emit(r["run_id"], "state", {"from": r["state"], "to": "stopped", "reason": "process restarted; heartbeat stale"})
                moved.append(r["run_id"])
        return moved

    def reindex(self) -> int:
        """Rebuild the index from run directories (the directories are the source of truth)."""
        n = 0
        for d in sorted(self.runs_dir.iterdir()):
            if not (d / "manifest.json").is_file():
                continue
            rid = d.name
            if self._db.execute("SELECT 1 FROM runs WHERE run_id=?", (rid,)).fetchone():
                continue
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            evs = EventLog(d / "events.jsonl").read(kind="state")
            state = evs[-1]["data"]["to"] if evs else "created"
            created = man.get("created", time.time())
            self._db.execute("INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?)",
                             (rid, rid, state, created, created, (man.get("provenance") or {}).get("config_hash"), str(d), 0.0, None, "[]"))
            n += 1
        return n

    # ------------------------------------------------------------------ metrics and summaries

    def log_metrics(self, run_id: str, step: int, metrics: Dict[str, Any]) -> None:
        line = json.dumps({"ts": time.time(), "step": step, **metrics}, default=str) + "\n"
        with self._lock, (self.path(run_id) / "metrics.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)
        self.bus.publish(run_id, {"id": 0, "kind": "metrics", "data": {"step": step, **metrics}, "run_id": run_id})

    def read_metrics(self, run_id: str, last: Optional[int] = None) -> List[Dict[str, Any]]:
        p = self.path(run_id) / "metrics.jsonl"
        if not p.is_file():
            return []
        rows = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows[-last:] if last else rows

    def write_run_summary(self, run_id: str, summary: Dict[str, Any]) -> Path:
        return write_summary(self.path(run_id) / "summary.json", scrub(summary))

    def close(self) -> None:
        self._db.close()
