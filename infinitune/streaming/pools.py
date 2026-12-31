"""Held-out pools for a time-ordered stream, assigned by content hash BEFORE streaming.

    train   the stream the trainer consumes
    fresh   (F) held-out recent rows the gate scores candidates on           "did it learn the new information?"
    anchor  (N) held-out EARLY rows, fixed, the gate scores candidates on     "did it break what should still be true?"
    monitor (E) held-out rows the gate NEVER reads: served accuracy, harm labels

A record is ``{"id", "date", "input", "target"}``. ``id`` is the SHA-256 of the normalized text, so a pool depends on the
text only, not on order, seed or arm. Nothing here invents data; a request that cannot be met returns a flag, not a guess.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

POOLS = ("train", "fresh", "monitor", "anchor")
_WS = re.compile(r"\s+")
_EDGE = re.compile(r"^[\W_]+|[\W_]+$", re.UNICODE)


def normalize_text(text: str) -> str:
    """Lowercase, NFKC, collapse whitespace, strip punctuation at both ends. Two headlines that differ only by these are one row."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    return _EDGE.sub("", _WS.sub(" ", t).strip())


def record_id(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def parse_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


@dataclass
class PoolRules:
    fresh: Tuple[float, float] = (0.0, 0.08)
    monitor: Tuple[float, float] = (0.08, 0.20)
    anchor: Tuple[float, float] = (0.20, 0.25)
    anchor_max_year: int = 2013                      # anchor rows come from early years only
    salt: str = "infinitune-gate-stream-v1"

    def bucket(self, rid: str) -> float:
        return int(hashlib.sha256((self.salt + rid).encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32

    def pool_of(self, rid: str, year: int) -> str:
        b = self.bucket(rid)
        if self.fresh[0] <= b < self.fresh[1]:
            return "fresh"
        if self.monitor[0] <= b < self.monitor[1]:
            return "monitor"
        if self.anchor[0] <= b < self.anchor[1] and year <= self.anchor_max_year:
            return "anchor"
        return "train"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_record(text: str, label: str, day: Any) -> Dict[str, Any]:
    return {"id": record_id(text), "date": parse_date(day).isoformat(), "input": str(text).strip(), "target": str(label)}


def dedupe(records: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """One row per normalized text. Duplicates with the same label keep the earliest; duplicates whose labels disagree are all dropped."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    n_in = 0
    for r in records:
        n_in += 1
        groups[r["id"]].append(r)
    kept: List[Dict[str, Any]] = []
    same, conflict, empty = 0, 0, 0
    for rid, rows in groups.items():
        if not normalize_text(rows[0]["input"]):
            empty += len(rows)
            continue
        if len({r["target"] for r in rows}) > 1:
            conflict += len(rows)
            continue
        rows.sort(key=lambda r: (r["date"], r["input"]))
        kept.append(rows[0])
        same += len(rows) - 1
    return sort_stream(kept), {"input": n_in, "kept": len(kept), "dropped_same_label_duplicates": same,
                               "dropped_conflicting_label_rows": conflict, "dropped_empty": empty}


def sort_stream(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(records, key=lambda r: (r["date"], r["id"]))


def split_pools(records: Iterable[Dict[str, Any]], rules: PoolRules) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {p: [] for p in POOLS}
    for r in records:
        out[rules.pool_of(r["id"], parse_date(r["date"]).year)].append(r)
    return {p: sort_stream(rows) for p, rows in out.items()}


def drop_near_duplicates(train: Sequence[Dict[str, Any]], heldout: Sequence[Dict[str, Any]], *, threshold: float = 0.8,
                         num_perm: int = 64, bands: int = 16) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Remove TRAINING rows whose MinHash Jaccard estimate against any held-out row is >= threshold (held-out sizes stay fixed).
    Uses the project's own MinHash (5-word shingles); a headline of fewer than 5 words is covered by exact-hash dedupe only."""
    from infinitune.data.splits import jaccard_estimate, minhash
    rows = num_perm // bands
    held_sigs = [minhash(r["input"], num_perm) for r in heldout]
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
    for i, s in enumerate(held_sigs):
        if s:
            for b in range(bands):
                buckets[(b, s[b * rows:(b + 1) * rows])].append(i)
    drop: Set[int] = set()
    for ti, r in enumerate(train):
        s = minhash(r["input"], num_perm)
        if not s:
            continue
        for b in range(bands):
            hit = False
            for hi in buckets.get((b, s[b * rows:(b + 1) * rows]), ()):
                if jaccard_estimate(s, held_sigs[hi]) >= threshold:
                    drop.add(ti)
                    hit = True
                    break
            if hit:
                break
    kept = [r for i, r in enumerate(train) if i not in drop]
    return kept, {"threshold": threshold, "train_in": len(train), "train_dropped_near_duplicate": len(drop), "train_kept": len(kept), "heldout": len(heldout)}


# ------------------------------------------------------------------------------------------------ windows (no future data)

def fresh_window(fresh_rows: Sequence[Dict[str, Any]], clock: Any, *, window_days: int = 365, max_window_days: int = 540,
                 n_fresh: int = 500, n_fresh_max: int = 800) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Held-out recent rows with date <= clock, newest first-cap. The window grows backward in 30-day steps from ``window_days``
    to ``max_window_days`` until it holds ``n_fresh`` rows; if it never does, ``info['sufficient']`` is False and the caller must refuse."""
    clk = parse_date(clock)
    usable = [r for r in fresh_rows if parse_date(r["date"]) <= clk]
    days = window_days
    while True:
        lo = clk - timedelta(days=days)
        rows = [r for r in usable if parse_date(r["date"]) > lo]
        if len(rows) >= n_fresh or days >= max_window_days:
            break
        days = min(days + 30, max_window_days)
    n_before = len(rows)
    if len(rows) > n_fresh_max:
        rows = sorted(rows, key=lambda r: (r["date"], r["id"]))[-n_fresh_max:]
    rows = sort_stream(rows)
    info = {"clock": clk.isoformat(), "window_days": days, "n_before_cap": n_before, "n": len(rows), "sufficient": len(rows) >= n_fresh,
            "newest": rows[-1]["date"] if rows else None, "oldest": rows[0]["date"] if rows else None}
    return rows, info


def lagged_window(fresh_rows: Sequence[Dict[str, Any]], clock: Any, *, fresh_window_days: int, width_days: int = 365, n: int = 500,
                  n_max: int = 800) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """A moving "recent past" set: held-out rows from the window of ``width_days`` that ends exactly where the fresh window begins (``clock - fresh_window_days``).
    It never overlaps the fresh window and never holds rows newer than the clock. Used as the gate's anchor when a FIXED early anchor would punish the model for
    adapting to drift. If it holds fewer than ``n`` rows, ``info['sufficient']`` is False and the caller must treat the set as unavailable."""
    clk = parse_date(clock)
    hi = clk - timedelta(days=int(fresh_window_days))
    lo = hi - timedelta(days=int(width_days))
    rows = [r for r in fresh_rows if lo < parse_date(r["date"]) <= hi]
    n_before = len(rows)
    if len(rows) > n_max:
        rows = sorted(rows, key=lambda r: (r["date"], r["id"]))[-n_max:]
    rows = sort_stream(rows)
    return rows, {"clock": clk.isoformat(), "from": lo.isoformat(), "to": hi.isoformat(), "n_before_cap": n_before, "n": len(rows), "sufficient": len(rows) >= n,
                  "newest": rows[-1]["date"] if rows else None, "oldest": rows[0]["date"] if rows else None}


def monitor_window(monitor_rows: Sequence[Dict[str, Any]], clock: Any, horizon_days: int = 183) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Held-out rows strictly AFTER the clock and within the horizon: "what users get next". The gate never reads these."""
    clk = parse_date(clock)
    hi = clk + timedelta(days=horizon_days)
    rows = sort_stream([r for r in monitor_rows if clk < parse_date(r["date"]) <= hi])
    return rows, {"clock": clk.isoformat(), "horizon_days": horizon_days, "n": len(rows)}


def anchor_ready_after(anchor_rows: Sequence[Dict[str, Any]]) -> Optional[str]:
    """The anchor may be used only once the stream clock has reached the date of its newest row (else it holds the future)."""
    return max((r["date"] for r in anchor_rows), default=None)


def anchor_usable(anchor_rows: Sequence[Dict[str, Any]], clock: Any) -> bool:
    ready = anchor_ready_after(anchor_rows)
    return ready is not None and parse_date(clock) >= parse_date(ready)


# ------------------------------------------------------------------------------------------------ hashing, files, leak guard

def rows_sha256(rows: Sequence[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['id']}\t{r['target']}\n".encode("utf-8"))
    return h.hexdigest()


def write_jsonl(path: Any, rows: Iterable[Dict[str, Any]]) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    return file_sha256(p)


def read_jsonl(path: Any) -> List[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def file_sha256(path: Any) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_eval_sets(directory: Any, *, fresh: Sequence[Dict[str, Any]], anchor: Sequence[Dict[str, Any]], monitor: Sequence[Dict[str, Any]],
                    labels: Sequence[str], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write ``fresh.jsonl``, ``anchor.jsonl``, ``monitor.jsonl`` and ``manifest.json`` (labels, counts, SHA-256 of every file).
    The trainer refuses to start if any file differs from its manifest entry."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Any] = {}
    for name, rows in (("fresh", fresh), ("anchor", anchor), ("monitor", monitor)):
        sha = write_jsonl(d / f"{name}.jsonl", rows)
        files[f"{name}.jsonl"] = {"sha256": sha, "rows": len(rows), "ids_sha256": rows_sha256(rows)}
    manifest = {"labels": list(labels), "files": files, "anchor_ready_after": anchor_ready_after(anchor), **(extra or {})}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    return manifest


class LeakGuard:
    """Runtime check, independent of how the files were prepared: has a held-out row reached training?"""

    def __init__(self, heldout_ids: Iterable[str]):
        self.heldout: Set[str] = set(heldout_ids)
        self.checked = 0
        self.leaks: List[str] = []

    def is_leak(self, text_or_id: str, *, is_id: bool = False) -> bool:
        rid = text_or_id if is_id else record_id(text_or_id)
        self.checked += 1
        if rid in self.heldout:
            self.leaks.append(rid)
            return True
        return False


def verify_pool_manifest(directory: Any) -> Dict[str, Any]:
    """Load ``manifest.json`` from an eval-set directory and verify every listed file's SHA-256. Raises ValueError on any mismatch."""
    d = Path(directory)
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in manifest["files"].items():
        p = d / name
        if not p.is_file():
            raise ValueError(f"eval-set file missing: {name}")
        if file_sha256(p) != meta["sha256"]:
            raise ValueError(f"eval-set file {name} does not match its manifest hash (changed after the manifest was written)")
    return manifest
