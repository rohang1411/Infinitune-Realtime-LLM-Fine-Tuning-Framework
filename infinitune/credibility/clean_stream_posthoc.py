"""Post-hoc checks on a finished clean-stream run (test 1): how much of the lead over the frozen model is real.

Nothing here is pre-registered. It was written after the first result was seen, changes no rule and no verdict, and only reads the files the run saved. It answers three questions
a reviewer would ask about "continual updating beat a frozen model":

1. **Are the intervals honest?** The registered interval resamples rows inside each check. Consecutive checks score overlapping 182-day windows, so one headline is counted several times and
   the interval is too narrow. Here whole headlines are resampled, so all copies of a headline are drawn together.
2. **Is it only the topic mix?** The share of each category moves a lot between 2014 and 2017. Here every category weighs the same.
3. **What did it forget?** The served model's accuracy on 2012-2013 headlines over time.

Run it on a work folder or on the progress zip of the run-all notebook::

    python -m infinitune.credibility.clean_stream_posthoc PROGRESS.zip --out clean_stream_posthoc_result.json
"""
from __future__ import annotations

import argparse
import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from infinitune.streaming import analysis as A

KIND = "clean_stream_posthoc"
PAIRS: Tuple[Tuple[str, str], ...] = (("A_no_gate", "S_frozen"), ("A_no_gate", "Y_yearly"), ("D_fresh_only", "A_no_gate"))
ANCHOR_ARMS = ("A_no_gate", "S_frozen")
_WORK_IN_ZIP = "steps/clean_stream/work/"


def _category_by_id(work: Path) -> Dict[str, str]:
    lines = (work / "data" / "eval_sets" / "monitor.jsonl").read_text(encoding="utf-8").splitlines()
    return {str(r["id"]): str(r["target"]) for r in (json.loads(ln) for ln in lines if ln.strip())}


def _check_rows(run: A.GateRun, arm_a: str, arm_b: str, min_monitor: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per evaluation check: (row ids, correct by the version arm A served, correct by the version arm B served), the same rows for both."""
    ra = {d["step"]: d for d in run.decisions if d.get("policy") == arm_a}
    rb = {d["step"]: d for d in run.decisions if d.get("policy") == arm_b}
    out = []
    for c in A._eval_checks(run):
        da, db = ra.get(c["step"]), rb.get(c["step"])
        if not da or not db or not da.get("served_monitor") or da["served_monitor"]["n"] < min_monitor:
            continue
        z = run.scores(c["step"])
        a = z[f"{da['served_after']}|monitor|pred"] == z[f"{da['served_after']}|monitor|true"]
        b = z[f"{db['served_after']}|monitor|pred"] == z[f"{db['served_after']}|monitor|true"]
        out.append((z["ids|monitor"].astype(str), a.astype(float), b.astype(float)))
    return out


def resample_headlines(checks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], *, draws: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """95% intervals from resampling whole headlines, so that a headline scored by several checks is drawn (or not) in all of them at once.
    Given for the registered statistic (mean over checks of the difference inside each check) and for the mean over all scored rows."""
    unique, inverse = np.unique(np.concatenate([c[0] for c in checks]), return_inverse=True)
    rng = np.random.default_rng(seed)
    weight = rng.multinomial(unique.size, np.full(unique.size, 1.0 / unique.size), size=draws).astype(float)     # draws x headlines
    ends = np.cumsum([c[0].size for c in checks])
    per_check = np.zeros(draws)
    pooled_sum, pooled_n = np.zeros(draws), np.zeros(draws)
    for (_, a, b), idx in zip(checks, np.split(inverse, ends[:-1])):
        w = weight[:, idx]
        total, n = w @ (a - b), w.sum(axis=1)
        per_check += total / np.maximum(n, 1.0)
        pooled_sum += total
        pooled_n += n
    per_check /= len(checks)
    pooled = pooled_sum / np.maximum(pooled_n, 1.0)

    def interval(point: float, sample: np.ndarray) -> Dict[str, float]:
        lo, hi = np.percentile(sample, [2.5, 97.5])
        return {"mean_diff": float(point), "lo": float(lo), "hi": float(hi)}

    diff = np.concatenate([a - b for _, a, b in checks])
    return {"mean_over_checks": interval(np.mean([(a - b).mean() for _, a, b in checks]), per_check), "all_rows": interval(diff.mean(), pooled),
            "headlines": int(unique.size), "scored_rows": int(diff.size)}


def categories_equal(checks: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], category: Dict[str, str]) -> Dict[str, Any]:
    """The same difference with every category weighing the same, two ways: inside each check and then averaged over checks, and over all scored rows together."""
    per_check: List[float] = []
    pooled: Dict[str, List[float]] = {}
    for ids, a, b in checks:
        cats = np.array([category[i] for i in ids])
        by_cat = []
        for c in np.unique(cats):
            m = cats == c
            by_cat.append(float((a[m] - b[m]).mean()))
            pooled.setdefault(str(c), []).extend((a[m] - b[m]).tolist())
        per_check.append(float(np.mean(by_cat)))
    return {"mean_over_checks": float(np.mean(per_check)), "all_rows_pooled": float(np.mean([np.mean(v) for v in pooled.values()])), "categories": len(pooled)}


def anchor_series(run: A.GateRun, arm: str, min_monitor: int) -> List[Dict[str, Any]]:
    """Accuracy on the 2012-2013 anchor rows of the version the arm served at each evaluation check."""
    decisions = {d["step"]: d for d in run.decisions if d.get("policy") == arm}
    out = []
    for c in A._eval_checks(run):
        d = decisions.get(c["step"])
        if not d or not d.get("served_monitor") or d["served_monitor"]["n"] < min_monitor:
            continue
        z = run.scores(c["step"])
        key = f"{d['served_after']}|anchor|pred"
        if key in z.files:
            out.append({"step": c["step"], "clock": c["clock"], "acc": float((z[key] == z[f"{d['served_after']}|anchor|true"]).mean()), "n": int(z[key].size)})
    return out


def analyze(work: Path, *, draws: int = 2000, min_monitor: int = 100) -> Dict[str, Any]:
    work = Path(work)
    prereg = A.load_prereg(work / "prereg.json")
    category = _category_by_id(work)
    per_seed: Dict[str, Any] = {}
    excluded: Dict[str, str] = {}
    for seed in prereg["seeds"]:
        d = work / "runs" / f"seed_{seed}"
        if not (d / "run_meta.json").is_file():
            excluded[str(seed)] = "no run folder"
            continue
        run = A.load_run(d)
        why = A.check_provenance(run, prereg)
        if why:
            excluded[str(seed)] = why
            continue
        pairs: Dict[str, Any] = {}
        for a, b in PAIRS:
            checks = _check_rows(run, a, b, min_monitor)
            pairs[f"{a}-{b}"] = {"checks": len(checks), "as_registered": float(np.mean([(x - y).mean() for _, x, y in checks])),
                                 "headlines_resampled": resample_headlines(checks, draws=draws, seed=seed), "categories_equal": categories_equal(checks, category)}
        per_seed[str(seed)] = {"pairs": pairs, "anchor": {arm: anchor_series(run, arm, min_monitor) for arm in ANCHOR_ARMS}}
    return {"kind": KIND, "status": "ok" if per_seed else "not_run", "post_hoc": True, "quick": False,
            "note": "Written after the result was seen. No rule or verdict of the pre-registered test is changed by these numbers.",
            "prereg_sha256": prereg["sha256"], "draws": draws, "per_seed": per_seed, "excluded_seeds": excluded}


def analyze_path(path: Path, **kw: Any) -> Dict[str, Any]:
    """``path`` is a clean-stream work folder, or a run-all progress zip that holds one."""
    path = Path(path)
    if path.is_dir():
        return analyze(path, **kw)
    with zipfile.ZipFile(path) as z, tempfile.TemporaryDirectory() as tmp:
        names = [n for n in z.namelist() if n.startswith(_WORK_IN_ZIP) and not n.endswith("/")]
        if not names:
            raise FileNotFoundError(f"{path.name} holds no {_WORK_IN_ZIP} folder")
        root = Path(tmp).resolve()
        for n in names:
            target = (root / n[len(_WORK_IN_ZIP):]).resolve()
            if root not in target.parents:
                raise ValueError(f"{path.name}: unsafe member name {n!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(n))
        return analyze(root, **kw)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path, help="clean-stream work folder or run-all progress zip")
    ap.add_argument("--out", type=Path, help="write the result JSON here")
    ap.add_argument("--draws", type=int, default=2000)
    args = ap.parse_args(argv)
    res = analyze_path(args.path, draws=args.draws)
    text = json.dumps(res, indent=1, sort_keys=True)
    if args.out:
        args.out.write_bytes((text + "\n").encode("utf-8"))
    for seed, s in res["per_seed"].items():
        p = s["pairs"]["A_no_gate-S_frozen"]
        once, rows, eq = p["headlines_resampled"]["mean_over_checks"], p["headlines_resampled"]["all_rows"], p["categories_equal"]
        a = s["anchor"]["A_no_gate"]
        print(f"seed {seed}: continual minus frozen {100 * p['as_registered']:+.1f} as registered, headlines resampled [{100 * once['lo']:+.1f}, {100 * once['hi']:+.1f}]; "
              f"over all rows {100 * rows['mean_diff']:+.1f} [{100 * rows['lo']:+.1f}, {100 * rows['hi']:+.1f}]; categories equal {100 * eq['mean_over_checks']:+.1f} (over checks), "
              f"{100 * eq['all_rows_pooled']:+.1f} (pooled)" + (f"; 2012-2013 accuracy {100 * a[0]['acc']:.1f} -> {100 * a[-1]['acc']:.1f}" if a else ""))
    for seed, why in res["excluded_seeds"].items():
        print(f"seed {seed} excluded: {why}")
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
