"""Test 4: the promotion gate's operating curve, on rows that never chose anything, on two datasets.

The first gate studies (reports/STUDIES.md) used coarse damage (0, 10, 25, 50 percent of labels flipped, or 15 steps), 3 to 5 cycles per level, and the same 500 test reviews to pick the margin
and to confirm it. They show the gate refuses heavy damage. They do not show where the decision flips, which is the number a reviewer asks for.

Design, fixed here before any run:
  * margin 0.03, alpha 0.05, paired bootstrap, 2,000 trusted rows drawn with a NEW evaluation seed with every review that was ever in an earlier trusted set removed (IMDb), and Yelp polarity (never used);
  * damage: 0, 2, 5, 10, 15, 25 and 40 percent of training labels flipped; 10 cycles per level, each on its own disjoint chunk of training rows within a level; new training seed 7;
  * measured per level: promote rate with a Wilson interval, mean accuracy change against the incumbent, and the interpolated damage at which the promote rate crosses 50%.

Changed on 2026-12-24, before the study had produced any result: 2,000 trusted rows instead of 1,000. In the earlier gate studies an undamaged update scored 0.9 points lower than the first model on average
(standard deviation 1.0 between updates). With 1,000 rows a gate with margin 0.03 then refuses such an update often enough that R1 would fail by chance in about one of five studies; with 2,000 rows it almost never does.
The margin, the damage levels, the number of cycles and the rules are unchanged. Also added: the study stops if the first model is not clearly a working sentiment model.

What the result will not show: every cycle of a dataset is compared with the same first model on the same trusted rows, so the cycles are not independent and the Wilson intervals are too narrow.

Pass rules (declared now; each is reported as met or not, never adjusted afterwards):
  R1 the clean promote rate is at least 0.80 on both datasets;
  R2 no cycle with 25% or 40% flipped labels is promoted, on both datasets;
  R3 the curve is close to monotone: the promote rate never rises by more than 0.20 from one damage level to the next;
  R4 the 50% crossing exists and lies between 2% and 25% flipped labels.

About 70 cycles of about 70 s each per dataset on a T4 (about 80 minutes each); nothing here is run by importing this module.

    python -m infinitune.credibility.gate_curve --out reports/credibility/gate_curve --datasets imdb yelp
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from infinitune.bench import gate_cycles as G
from infinitune.bench.guards import STATUS_ALARM, MeasurementStop
from infinitune.credibility.common import fmt, md_table, new_result, write_result

KIND = "gate_curve"
FILENAME = "gate_curve_result.json"
MARGIN = 0.03
SEED = 7
EVAL_SEED = 2026
N_EVAL = 2000                           # 1,000 until 2026-12-24; raised before any result existed, see the docstring
MIN_FIRST_SCORE = 0.75                  # the first model of earlier studies scored 0.88 and 0.87 on IMDb
REPS = 10
CURVE_LEVELS = (G.Level("clean", "clean"), G.Level("flip2", "flip", 0.02), G.Level("flip5", "flip", 0.05), G.Level("flip10", "flip", 0.10), G.Level("flip15", "flip", 0.15),
                G.Level("flip25", "flip", 0.25), G.Level("flip40", "flip", 0.40))
DATASET_PRESETS = {"imdb": "imdb-distilgpt2", "yelp": "yelp-distilgpt2"}
RULES = {"R1": "clean promote rate >= 0.80", "R2": "no cycle at 25% or 40% flipped labels is promoted", "R3": "the promote rate never rises by more than 0.20 between neighbouring levels",
         "R4": "the interpolated 50% crossing exists and lies between 2% and 25% flipped labels"}


def _x(level_id: str) -> float:
    return 0.0 if level_id == "clean" else float(level_id.replace("flip", "")) / 100.0


def curve_rows(summary: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = [{"level": s["level"], "flipped": _x(s["level"]), "cycles": s["cycles"], "promoted": s["promoted"], "promote_rate": s["promote_rate"], "ci95": s["promote_rate_ci95"],
            "mean_delta": s["mean_delta"], "min_delta": s["min_delta"], "max_delta": s["max_delta"], "failed_cycles": s["failed_cycles"]} for s in summary]
    return sorted(out, key=lambda r: r["flipped"])


def crossing_50(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    """Smallest flipped fraction at which the promote rate falls through 0.5, by linear interpolation between neighbouring levels; None if it never does."""
    pts = [(r["flipped"], r["promote_rate"]) for r in rows if r["promote_rate"] is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= 0.5 > y1:
            return x0 + (y0 - 0.5) / (y0 - y1) * (x1 - x0)
    return None


def max_rise(rows: Sequence[Dict[str, Any]]) -> float:
    ys = [r["promote_rate"] for r in rows if r["promote_rate"] is not None]
    return max([0.0] + [b - a for a, b in zip(ys, ys[1:])])


def evaluate_rules(by_dataset: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for rid, text in RULES.items():
        per = {}
        for ds, rows in by_dataset.items():
            by = {r["level"]: r for r in rows}
            if rid == "R1":
                v = by.get("clean", {}).get("promote_rate")
                per[ds] = {"met": v is not None and v >= 0.80, "value": v}
            elif rid == "R2":
                ks = {lv: by.get(lv, {}).get("promoted") for lv in ("flip25", "flip40")}
                per[ds] = {"met": all(k == 0 for k in ks.values()) and all(by.get(lv, {}).get("cycles") for lv in ks), "value": ks}
            elif rid == "R3":
                v = max_rise(rows)
                per[ds] = {"met": v <= 0.20, "value": v}
            else:
                v = crossing_50(rows)
                per[ds] = {"met": v is not None and 0.02 <= v <= 0.25, "value": v}
        out[rid] = {"rule": text, "per_dataset": per, "met": all(p["met"] for p in per.values()) if per else False}
    return out


def previous_trusted_rows(loaders: Optional[Dict[str, Callable]] = None) -> List[Dict[str, Any]]:
    """The 500 IMDb reviews that picked and confirmed margin 0.03 in the first gate studies (same selection code, seed 42)."""
    from infinitune.bench import tasks as T
    p = replace(G.get_preset(G.PRESET), eval_rows=G.N_EVAL, train_rows=8)
    return T.load_task(p, T.SEED, loaders)[1]


def render(res: Dict[str, Any]) -> str:
    cfg = res["config"]
    L = [f"# Gate operating curve ({res['status']})", "",
         f"DistilGPT-2 + LoRA, margin {cfg['margin']}, alpha 0.05, {cfg['reps']} cycles per level, {cfg['n_eval']} trusted rows drawn with evaluation seed {cfg['eval_seed']} (every review of the earlier trusted set removed for IMDb), training seed {cfg['seed']}.", ""]
    for ds, rows in (res.get("curves") or {}).items():
        L += [f"## {ds}", "", md_table(["labels flipped", "cycles", "promoted", "promote rate [95% CI]", "mean change vs incumbent (min..max)"],
                                        [[f"{100 * r['flipped']:.0f}%", r["cycles"], r["promoted"], f"{fmt(r['promote_rate'], 2)} [{fmt(r['ci95'][0], 2)}, {fmt(r['ci95'][1], 2)}]" if r["ci95"] else "-",
                                          f"{fmt(r['mean_delta'], 3)} ({fmt(r['min_delta'], 3)}..{fmt(r['max_delta'], 3)})"] for r in rows]), "",
              f"50% crossing (interpolated): {('%.1f%% flipped' % (100 * res['crossings'][ds])) if res['crossings'].get(ds) is not None else 'none'}.", ""]
    if res.get("rules"):
        L += ["## Pass rules (declared before the run)", "", md_table(["rule", "text", "met"], [[k, v["rule"], "yes" if v["met"] else "NO"] for k, v in res["rules"].items()]), ""]
        for k, v in res["rules"].items():
            L.append(f"- {k}: " + "; ".join(f"{ds}: {'met' if p['met'] else 'NOT met'} ({p['value']})" for ds, p in v["per_dataset"].items()))
        L.append("")
    if res.get("curves"):
        L += ["Every cycle of a dataset is compared with the same first model on the same trusted rows, so the cycles are not independent and the intervals above are narrower than the truth.", ""]
    if res.get("error"):
        L += [f"STOPPED: {res['error']}", ""]
    if res.get("not_run"):
        L += ["## Not run", ""] + [f"- {k}: {v}" for k, v in res["not_run"].items()] + [""]
    return "\n".join(L)


def _one_dataset(res: Dict[str, Any], ds: str, t0: float, *, runner, reps: int, steps: int, n_eval: int, device, precision, budget_minutes, loaders, tokenizer, model, quick=False) -> None:
    preset = DATASET_PRESETS[ds]
    left = None if budget_minutes is None else max(0.0, budget_minutes - (time.time() - t0) / 60)
    if left is not None and left <= 0:
        res["not_run"][ds] = "the time budget was used up before this dataset started"
        return
    excl = previous_trusted_rows(loaders) if ds == "imdb" else None
    r = runner(Path(res["_out_dir"]) / "cycles", device=device, precision=precision, seed=SEED, reps=reps, levels=CURVE_LEVELS, steps=steps, n_eval=n_eval, margin=MARGIN, quick=False,
               budget_minutes=left, loaders=loaders, tokenizer=tokenizer, model=model, name=f"curve_{ds}", preset_id=preset, eval_seed=EVAL_SEED, exclude_eval_rows=excl,
               max_pool_rows=24000 if ds == "imdb" else 110000, min_first_score=None if quick else MIN_FIRST_SCORE)
    res["runs"][ds] = {"status": r["status"], "file": f"cycles/bench/curve_{ds}/gate_result.json", "pool_reused": (r.get("config") or {}).get("pool_reused"),
                       "eval_rows_removed_as_seen_before": (r.get("config") or {}).get("eval_rows_removed_as_seen_before"), "v1_promoted": (r.get("v1") or {}).get("promoted")}
    if r.get("summary"):
        res["curves"][ds] = curve_rows(r["summary"])
        res["crossings"][ds] = crossing_50(res["curves"][ds])
    else:
        res["not_run"][ds] = f"the gate run produced no cycles: {r.get('reason')}"


def run(out_dir: Path, *, datasets: Sequence[str] = ("imdb", "yelp"), reps: int = REPS, steps: int = G.CYCLE_STEPS, n_eval: int = N_EVAL, device: Optional[str] = None,
        precision: Optional[str] = None, budget_minutes: Optional[float] = None, quick: bool = False, loaders: Optional[Dict[str, Callable]] = None,
        runner: Callable[..., Dict[str, Any]] = G.run_gate_cycles, tokenizer=None, model=None) -> Dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    if quick:
        reps, steps, n_eval = 1, min(steps, 12), 40
    cfg = {"datasets": list(datasets), "margin": MARGIN, "seed": SEED, "eval_seed": EVAL_SEED, "n_eval": n_eval, "reps": reps, "steps_per_cycle": steps, "levels": [vars(lv) for lv in CURVE_LEVELS],
           "rules": RULES, "quick": quick, "budget_minutes": budget_minutes}
    res = new_result(KIND, "gate_curve", config=cfg, seed=SEED, device=device)
    res.update({"curves": {}, "crossings": {}, "runs": {}, "not_run": {}, "_out_dir": str(out_dir)})
    try:
        for ds in datasets:
            try:
                _one_dataset(res, ds, t0, runner=runner, reps=reps, steps=steps, n_eval=n_eval, device=device, precision=precision, budget_minutes=budget_minutes, loaders=loaders,
                             tokenizer=tokenizer, model=model, quick=quick)
            except MeasurementStop:
                raise
            except Exception as exc:                                 # noqa: BLE001 - one dataset failing must not stop the next one; the reason is recorded, never a number
                res["not_run"][ds] = f"{type(exc).__name__}: {exc}"
                res["runs"][ds] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        complete = bool(res["curves"]) and not res["not_run"] and all(v["status"] == "ok" for v in res["runs"].values())
        res["rules"] = evaluate_rules(res["curves"]) if complete else {}
        if not complete and res["curves"]:
            res["not_run"].setdefault("rules", "the rules are judged only when every dataset finished every cycle")
        rows = []
        for ds, cv in res["curves"].items():
            rows += [[f"{ds} {100 * r['flipped']:.0f}% flipped", r["cycles"], r["promoted"], fmt(r["promote_rate"], 2)] for r in cv]
        res["summary_table"] = {"columns": ["dataset and damage", "cycles", "promoted", "promote rate"], "rows": rows}
        status = "ok" if complete else ("incomplete" if res["curves"] else "not_run")
    except MeasurementStop as exc:                                   # the other dataset is not started either
        res["error"], status = str(exc), STATUS_ALARM
    except Exception as exc:                                         # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"
        status = "error"
    res.pop("_out_dir", None)
    write_result(out_dir, FILENAME, res, render(res), status=status, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["imdb", "yelp"], choices=sorted(DATASET_PRESETS))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--device")
    ap.add_argument("--precision")
    ap.add_argument("--budget-minutes", type=float)
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 cycle per level, 12 steps, 40 rows (not a result)")
    a = ap.parse_args(argv)
    res = run(Path(a.out), datasets=a.datasets, reps=a.reps, device=a.device, precision=a.precision, budget_minutes=a.budget_minutes, quick=a.quick)
    print(render(res))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
