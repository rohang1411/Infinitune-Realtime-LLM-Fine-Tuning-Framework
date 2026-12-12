"""Drift probe: does this data drift enough, for this model, for a gate to matter? (~15 minutes on a T4.)

P1 trains on 2012 only and scores every year's held-out monitor rows. P2 trains on an equal number of 2016 rows and scores 2017.
Stop rule (declared before running): continue to the main experiment only if
    acc(P1, 2012) - acc(P1, 2017) >= 3.0 points   (the model degrades as the data moves away from what it learned)  AND
    acc(P2, 2017) - acc(P1, 2017) >= 1.0 point    (fresh data helps, so adapting is worth something).
Otherwise the numbers are reported and the experiment stops: a gate has nothing to protect where there is no drift.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from infinitune.streaming import pools as P

DROP_POINTS, GAIN_POINTS = 3.0, 1.0


class CaptureProducer:
    """Stands in for LoRAProducer: keeps the last adapter the trainer would have pushed (the final one, when no gate is configured)."""

    def __init__(self) -> None:
        self.run_id = "probe"
        self.last: Optional[Dict[str, Any]] = None
        self.done = False

    def send_weights(self, adapter_weights, step_id=None, run_id=None, seq=None, gate=None):
        self.last = {k: v.detach().cpu().clone() for k, v in adapter_weights.items()}

    def send_done_signal(self):
        self.done = True


def label_tv_distance(year_counts: Dict[str, Dict[str, int]], ref_year: str, year: str) -> float:
    labels = list(year_counts)
    a = np.array([year_counts[l].get(ref_year, 0) for l in labels], dtype=float)
    b = np.array([year_counts[l].get(year, 0) for l in labels], dtype=float)
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


def vocab_novelty(ref_texts: List[str], texts: List[str]) -> float:
    """Share of word tokens in ``texts`` that never occur in ``ref_texts`` (lowercased, whitespace split)."""
    vocab = {w for t in ref_texts for w in t.lower().split()}
    toks = [w for t in texts for w in t.lower().split()]
    return float(sum(1 for w in toks if w not in vocab) / max(len(toks), 1))


def decide(acc: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    drop = 100 * (acc["P1"]["2012"] - acc["P1"]["2017"])
    gain = 100 * (acc["P2"]["2017"] - acc["P1"]["2017"])
    ok = drop >= DROP_POINTS and gain >= GAIN_POINTS
    return {"drop_points_2012_to_2017": drop, "gain_points_from_recent_data": gain, "criterion": f"drop >= {DROP_POINTS} and gain >= {GAIN_POINTS}", "continue": bool(ok),
            "decision": "CONTINUE: the data drifts enough for the model to degrade and for fresh data to help." if ok else
            "STOP: the numbers do not show enough drift for this model; report them to the requester before spending more compute."}


def run_probe(prep_dir: Any, out_dir: Any, settings, *, train_fn, eval_fn, seed: int = 42, per_year_eval: int = 600, log=print) -> Dict[str, Any]:
    """``train_fn(rows, tag) -> adapter state`` and ``eval_fn(state, rows) -> accuracy`` are injected (real ones in experiment.py, tiny ones in tests)."""
    prep, out = Path(prep_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((prep / "prep_manifest.json").read_text(encoding="utf-8"))
    train = P.read_jsonl(prep / "streams" / "train_clean.jsonl")
    mon = P.read_jsonl(prep / "eval_sets" / "monitor.jsonl")
    by_year = lambda rows, y: [r for r in rows if r["date"].startswith(str(y))]
    rng = random.Random(seed)
    n = min(len(by_year(train, 2012)), settings.probe_max_rows)
    p1_rows = sorted(rng.sample(by_year(train, 2012), n), key=lambda r: (r["date"], r["id"]))
    r2016 = by_year(train, 2016)
    if len(r2016) < n:
        raise ValueError(f"only {len(r2016)} training rows from 2016 for a probe of {n}")
    p2_rows = sorted(rng.sample(r2016, n), key=lambda r: (r["date"], r["id"]))
    eval_rows = {}
    for y in range(2012, 2018):
        rows = sorted(by_year(mon, y), key=lambda r: r["id"])
        rng.shuffle(rows)
        eval_rows[str(y)] = rows[:per_year_eval]
    t0 = time.time()
    s1 = train_fn(p1_rows, "p1_2012")
    acc: Dict[str, Dict[str, float]] = {"P1": {y: eval_fn(s1, rows) for y, rows in eval_rows.items()}}
    log(f"[probe] P1 (trained on {n} rows of 2012) accuracy by year: { {y: round(a, 3) for y, a in acc['P1'].items()} }")
    s2 = train_fn(p2_rows, "p2_2016")
    acc["P2"] = {y: eval_fn(s2, rows) for y, rows in eval_rows.items() if y in ("2016", "2017")}
    log(f"[probe] P2 (trained on {n} rows of 2016) accuracy: { {y: round(a, 3) for y, a in acc['P2'].items()} }")
    yc = man["year_counts"]
    tv = {y: label_tv_distance(yc, "2012", y) for y in (str(v) for v in range(2012, 2018))}
    nov = {y: vocab_novelty([r["input"] for r in p1_rows], [r["input"] for r in eval_rows[y]]) for y in eval_rows}
    res = {"kind": "gate_stream_drift_probe_v1", "train_rows_per_probe": n, "eval_rows_per_year": {y: len(r) for y, r in eval_rows.items()}, "accuracy": acc,
           "label_tv_distance_from_2012": tv, "vocab_novelty_vs_2012_training_rows": nov, "wall_s": time.time() - t0, "seed": seed, **decide(acc)}
    (out / "probe_summary.json").write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# Drift probe", "", f"Trained on {n} rows per probe (P1: 2012, P2: 2016), scored on up to {per_year_eval} held-out rows per year.", "",
             "| year | P1 accuracy % | P2 accuracy % | label TV distance from 2012 | new-word share vs 2012 training |", "|---|---|---|---|---|"]
    for y in sorted(eval_rows):
        lines.append(f"| {y} | {100 * acc['P1'][y]:.1f} | {('%.1f' % (100 * acc['P2'][y])) if y in acc['P2'] else ''} | {tv[y]:.3f} | {100 * nov[y]:.1f}% |")
    lines += ["", f"Drop 2012 to 2017 (P1): {res['drop_points_2012_to_2017']:.1f} points. Gain from recent data (P2 minus P1 on 2017): {res['gain_points_from_recent_data']:.1f} points.",
              f"Rule: {res['criterion']}. **{res['decision']}**"]
    (out / "PROBE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return res
