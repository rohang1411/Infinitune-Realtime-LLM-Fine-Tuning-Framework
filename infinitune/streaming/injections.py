"""Damage injected into the TRAINING stream only, at pre-chosen windows, recorded in a sidecar so the analysis is exact.

Two kinds (a uniform random flip would barely hurt an 11-class argmax: the true class stays the plurality, so it is not used):

    rotate60         60% of rows in the window get a consistent wrong label (label index + 1, mod #labels)
    single_shuffled  every row in the window is replaced by a row of ONE category (one of the three most frequent, chosen by the seed) with a label drawn at random

Held-out pools are never passed in here, so they cannot be altered. The stream keeps its length, order and dates; only
``input``/``target`` of affected rows change.
"""

from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

KINDS = ("rotate60", "single_shuffled")


@dataclass
class InjectionSpec:
    kind: str
    start_step: int          # optimizer step at which the window starts (a multiple of the gate interval, so windows align with checks)
    n_steps: int


def default_schedule(eval_start_step: int, n_eval_steps: int, every_k_steps: int,
                     plan: Sequence[Tuple[str, float]] = (("rotate60", 0.20), ("single_shuffled", 0.50), ("rotate60", 0.78))) -> List[InjectionSpec]:
    """Windows of two gate intervals, placed at fractions of the evaluation segment and snapped to check boundaries."""
    out: List[InjectionSpec] = []
    end_limit = eval_start_step + n_eval_steps
    for kind, frac in plan:
        start = eval_start_step + int(round(frac * n_eval_steps / every_k_steps)) * every_k_steps
        while start + 2 * every_k_steps > end_limit and start > eval_start_step:
            start -= every_k_steps                                       # a late window that would run off the stream is moved earlier, on the check grid
        out.append(InjectionSpec(kind, start, 2 * every_k_steps))
    for a, b in zip(out, out[1:]):
        if b.start_step < a.start_step + a.n_steps:
            raise ValueError("injection windows overlap; use a longer evaluation segment or a different plan")
    return out


def shuffle_within_day(records: Sequence[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """Time order is kept at day granularity; order inside a day depends on the seed."""
    rng = random.Random(seed)
    by_day: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_day.setdefault(r["date"], []).append(r)
    out: List[Dict[str, Any]] = []
    for day in sorted(by_day):
        rows = sorted(by_day[day], key=lambda r: r["id"])
        rng.shuffle(rows)
        out.extend(rows)
    return out


def apply_injections(records: Sequence[Dict[str, Any]], specs: Sequence[InjectionSpec], labels: Sequence[str], *,
                     records_per_step: int, seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Return (new stream, sidecar). ``records`` must be TRAINING rows only."""
    labels = list(labels)
    out = [copy.copy(r) for r in records]
    rng = np.random.default_rng(seed)
    windows: List[Dict[str, Any]] = []
    changed: List[Dict[str, Any]] = []
    for spec in specs:
        if spec.kind not in KINDS:
            raise ValueError(f"unknown injection kind {spec.kind!r}")
        lo, hi = spec.start_step * records_per_step, (spec.start_step + spec.n_steps) * records_per_step
        if hi > len(out):
            raise ValueError(f"injection window [{lo}, {hi}) is past the end of the stream ({len(out)} rows)")
        win = {"kind": spec.kind, "start_step": spec.start_step, "n_steps": spec.n_steps, "start_index": lo, "end_index": hi}
        if spec.kind == "rotate60":
            pick = rng.random(hi - lo) < 0.6
            for off in np.flatnonzero(pick):
                i = lo + int(off)
                orig = out[i]["target"]
                out[i]["target"] = labels[(labels.index(orig) + 1) % len(labels)]
                changed.append({"index": i, "id": out[i]["id"], "orig_target": orig, "new_target": out[i]["target"]})
        else:
            # One of the three most frequent categories (seeded): damage to a rare category could never move overall accuracy by 3 points.
            freq = sorted(labels, key=lambda l: (-sum(1 for r in records if r["target"] == l), l))[:3]
            cat = freq[int(rng.integers(0, len(freq)))]
            pool = [r for r in records if r["target"] == cat]
            if not pool:
                raise ValueError(f"no training rows of category {cat!r} to build a single_shuffled window")
            win["category"] = cat
            for i in range(lo, hi):
                src = pool[int(rng.integers(0, len(pool)))]
                orig = out[i]["target"]
                out[i] = {"id": src["id"], "date": out[i]["date"], "input": src["input"], "target": labels[int(rng.integers(0, len(labels)))]}
                changed.append({"index": i, "id": src["id"], "orig_target": src["target"], "new_target": out[i]["target"], "replaced_target": orig})
        windows.append(win)
    return out, {"seed": seed, "records_per_step": records_per_step, "windows": windows, "specs": [asdict(s) for s in specs], "changed": changed}
