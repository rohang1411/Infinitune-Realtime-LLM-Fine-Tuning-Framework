"""Test 1: continual learning on a CLEAN stream (no injected damage): frozen vs yearly update vs continual vs gated.

The streams are the HuffPost headlines in date order (2012-2017, strong drift). Every arm decides on the SAME candidates of one training run per seed, so the
comparison is paired: the same adapters, different rules for which one the server serves. Arms: A_no_gate (continual), D_fresh_only and C_two_set (gated),
S_frozen (one update at the start of 2014, never again), Y_yearly (one update per stream year). Pre-registration: docs/ImplementationPlan/PREREG-clean-stream.md.

Hypotheses (decided before any run; margins in points of served accuracy on the monitor set, mean over the 2014-2017 checks, per seed):
    K1 (primary)    A beats S by >= 10 points in EVERY seed, and the 95% interval of each seed's difference excludes 0.
    K2 (secondary)  D is within 2 points of A (|D - A| <= 2) in every seed.
    K3 (secondary)  A beats Y by >= 2 points in at least 2 of 3 seeds (the value of updating continually rather than once a year).
The gated arm C against A is reported, not tested (the first experiment already measured it).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from infinitune.credibility import common as K
from infinitune.streaming import analysis as A

KIND = "clean_stream"
FILENAME = "clean_stream_result.json"
ARMS = ("A_no_gate", "C_two_set", "D_fresh_only", "S_frozen", "Y_yearly")
K1_POINTS, K2_POINTS, K3_POINTS = 0.10, 0.02, 0.02
PAIRS = (("A_no_gate", "S_frozen"), ("A_no_gate", "Y_yearly"), ("D_fresh_only", "A_no_gate"), ("C_two_set", "A_no_gate"), ("Y_yearly", "S_frozen"))
EMPTY_SIDECAR = {"windows": [], "changed": []}


def by_year(series: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    acc: Dict[str, List[float]] = {}
    for p in series:
        acc.setdefault(str(p["clock"])[:4], []).append(p["acc"])
    return {y: float(np.mean(v)) for y, v in sorted(acc.items())}


def evaluate_hypotheses(per_seed: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """``per_seed[seed]['diffs']['A_no_gate-S_frozen']`` is a paired_diff dict. Pure function of the numbers, so a test can break each condition."""
    seeds = sorted(per_seed)

    def d(seed: int, a: str, b: str) -> Dict[str, Any]:
        return per_seed[seed]["diffs"][f"{a}-{b}"]
    if not seeds:
        return {"K1": {"holds": None, "why": "no seed finished"}, "K2": {"holds": None}, "K3": {"holds": None}, "primary_holds": None}
    k1 = [{"seed": s, "diff": d(s, "A_no_gate", "S_frozen")["mean_diff"], "lo": d(s, "A_no_gate", "S_frozen")["lo"]} for s in seeds]
    k1_ok = all(r["diff"] is not None and r["diff"] >= K1_POINTS and r["lo"] is not None and r["lo"] > 0 for r in k1)
    k2 = [{"seed": s, "diff": d(s, "D_fresh_only", "A_no_gate")["mean_diff"]} for s in seeds]
    k2_ok = all(r["diff"] is not None and abs(r["diff"]) <= K2_POINTS for r in k2)
    k3 = [{"seed": s, "diff": d(s, "A_no_gate", "Y_yearly")["mean_diff"]} for s in seeds]
    need = 2 if len(seeds) >= 3 else len(seeds)
    k3_n = sum(1 for r in k3 if r["diff"] is not None and r["diff"] >= K3_POINTS)
    return {"K1": {"holds": k1_ok, "rule": f"A - S >= {K1_POINTS * 100:.0f} points with a 95% interval above 0, in every seed", "per_seed": k1},
            "K2": {"holds": k2_ok, "rule": f"|D - A| <= {K2_POINTS * 100:.0f} points in every seed", "per_seed": k2},
            "K3": {"holds": k3_n >= need, "rule": f"A - Y >= {K3_POINTS * 100:.0f} points in at least {need} of {len(seeds)} seeds", "seeds_meeting": k3_n, "per_seed": k3},
            "primary_holds": k1_ok}


def analyze(runs: Dict[int, Path], prereg: Dict[str, Any], *, n_labels: int, every_k: int, rps: int, draws: int = 2000) -> Dict[str, Any]:
    per_seed: Dict[int, Dict[str, Any]] = {}
    excluded: Dict[int, str] = {}
    for seed, d in sorted(runs.items()):
        gr = A.load_run(d)
        why = A.check_provenance(gr, prereg)
        if why:
            excluded[seed] = why
            continue
        arms = {a: A.arm_metrics(gr, a, EMPTY_SIDECAR, prereg["R"], every_k, rps, n_labels) for a in ARMS if any(x.get("policy") == a for x in gr.decisions)}
        missing = [a for a in ARMS if a not in arms]
        if missing:
            excluded[seed] = f"arms missing from the gate log: {missing}"
            continue
        diffs = {f"{a}-{b}": A.paired_diff(gr, a, b, draws=draws, seed=seed) for a, b in PAIRS}
        per_seed[seed] = {"arms": {a: {k: v for k, v in m.items() if k != "series"} | {"by_year": by_year(m["series"])} for a, m in arms.items()}, "diffs": diffs,
                          "series": {a: [{"step": p["step"], "clock": p["clock"], "acc": p["acc"]} for p in m["series"]] for a, m in arms.items()}}
    return {"included_seeds": sorted(per_seed), "excluded_seeds": excluded, "per_seed": per_seed, "hypotheses": evaluate_hypotheses(per_seed),
            "complete": sorted(per_seed) == sorted(prereg["seeds"])}


def summary_rows(res: Dict[str, Any]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for arm in ARMS:
        accs = [res["per_seed"][s]["arms"][arm]["mean_served_acc"] for s in res["included_seeds"]]
        proms = [res["per_seed"][s]["arms"][arm]["promotions"] for s in res["included_seeds"]]
        if not accs:
            continue
        rows.append([arm, " / ".join(f"{100 * a:.1f}" for a in accs), f"{100 * float(np.mean(accs)):.1f}", " / ".join(str(p) for p in proms)])
    return rows


def render_report(res: Dict[str, Any], prereg: Dict[str, Any]) -> str:
    L = ["# Clean-stream continual learning (HuffPost 2012-2017, no injected damage)", "",
         f"Pre-registration `{prereg['sha256'][:16]}`; seeds {prereg['seeds']}; included {res['included_seeds']}"
         + ("" if res["complete"] else f" (**INCOMPLETE**: excluded {res['excluded_seeds']})") + ". One training run per seed; every arm decides on the same candidate adapters.", ""]
    h = res["hypotheses"]
    if h["primary_holds"] is None:
        return "\n".join(L + ["NOT RUN: no seed finished, so there is nothing to report."])
    L += ["## Hypotheses (decided in advance)", ""]
    for k in ("K1", "K2", "K3"):
        L.append(f"- **{k}** {'HOLDS' if h[k]['holds'] else 'DOES NOT HOLD'}: {h[k]['rule']}. Per seed: " + ", ".join(f"{r['seed']}: {100 * r['diff']:+.1f}" for r in h[k]["per_seed"]) + " points")
    L += ["", "## Served accuracy, mean over the 2014-2017 checks (monitor set; % ; seeds in order)", "",
          K.md_table(["arm", "per seed", "mean", "promotions per seed"], summary_rows(res)), "", "## Paired differences per seed (points, 95% interval over test rows only)", ""]
    rows = []
    for pair, _ in [(f"{a}-{b}", None) for a, b in PAIRS]:
        rows.append([pair] + [f"{100 * res['per_seed'][s]['diffs'][pair]['mean_diff']:+.1f} [{100 * res['per_seed'][s]['diffs'][pair]['lo']:+.1f}, {100 * res['per_seed'][s]['diffs'][pair]['hi']:+.1f}]" for s in res["included_seeds"]])
    L += [K.md_table(["pair (first minus second)"] + [f"seed {s}" for s in res["included_seeds"]], rows), "",
          "## Served accuracy by year (mean over seeds, %)", ""]
    years = sorted({y for s in res["included_seeds"] for a in ARMS for y in res["per_seed"][s]["arms"][a]["by_year"]})
    yr = []
    for a in ARMS:
        yr.append([a] + [f"{100 * float(np.mean([res['per_seed'][s]['arms'][a]['by_year'][y] for s in res['included_seeds'] if y in res['per_seed'][s]['arms'][a]['by_year']])):.1f}" for y in years])
    L += [K.md_table(["arm"] + years, yr), "",
          "## How to read this", "",
          "- S_frozen is the continual run's adapter at the start of 2014, held for four years; Y_yearly is a scheduled push of the continually trained adapter, **not** a from-scratch yearly retrain "
          "(that would need a separate training run per year and is not part of this test).",
          "- The intervals cover test-sample noise only; training variance is the seed-to-seed spread shown in the per-seed columns. Three seeds is a small number: say so.",
          "- C_two_set is shown against A_no_gate without a hypothesis: the first experiment already measured that the two-set gate refuses most good updates under strong drift."]
    return "\n".join(L)


def analyze_work(work: Path, s: Any, log=print) -> Dict[str, Any]:
    """Read a finished clean-stream work folder, write results/clean_stream_result.json and report.md."""
    from infinitune.streaming import experiment as E
    t0 = time.time()
    pre = A.load_prereg(work / "prereg.json")
    man = E._prep(work)
    runs = {}
    for seed in s.seeds:
        d = work / "runs" / f"seed_{seed}"
        if (d / "run_meta.json").is_file() and json.loads((d / "run_meta.json").read_text()).get("status") == "done":
            runs[seed] = d
    out = work / "results"
    res = K.new_result(KIND, "clean_stream_huffpost", config={"seeds": list(s.seeds), "arms": list(ARMS), "prereg_sha256": pre["sha256"], "schedule": pre.get("schedule")}, seed=None)
    ana = analyze(runs, pre, n_labels=len(man["labels"]), every_k=s.every_k_steps, rps=s.records_per_step)
    res.update(ana)
    res["summary_table"] = {"columns": ["arm", "per seed", "mean", "promotions per seed"], "rows": summary_rows(ana)}
    status = K.STATUS_OK if ana["complete"] else K.STATUS_ERROR if not ana["included_seeds"] else "partial"
    K.write_result(out, FILENAME, res, render_report(ana, pre), status=status, t0=t0)
    log(render_report(ana, pre))
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Analyse a finished clean-stream work folder")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args(argv)
    from infinitune.streaming import experiment as E
    s = E.Settings(design="clean")
    if a.seeds:
        s.seeds = tuple(a.seeds)
    else:
        s.seeds = tuple(json.loads((Path(a.workdir) / "prereg.json").read_text())["seeds"])
    analyze_work(Path(a.workdir), s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
