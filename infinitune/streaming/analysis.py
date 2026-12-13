"""Analysis of the gate-in-the-stream experiment. Pure functions over the files a run leaves behind; nothing here trains or scores.

Honesty rules enforced in code (each has a test):
    * a result is computed only from runs whose pre-registration hash matches the frozen one;
    * every run states its transport (``in_process`` or ``kafka``); the tables carry it;
    * a run with a gate ``error`` decision, or missing provenance, produces NO metric (it is listed as excluded, with the reason);
    * margins come from the single calibration rule below, applied identically to every arm.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from infinitune.eval.gate import SetScores, TwoSetGateConfig, evaluate_two_set_gate

ARMS = ("A_no_gate", "B_anchor_only", "C_two_set", "D_fresh_only", "F_two_set_lagged", "G_two_set_wide_anchor")
GRID = (0.01, 0.02, 0.03, 0.04, 0.05)
HARM, IMPROVE, RECALL_TARGET = -0.03, 0.01, 0.70
EVAL_START = "2014-01-01"
TRANSPORTS = ("in_process", "kafka")
REQUIRED_META = ("seed", "transport", "prereg_sha256", "config", "data_fingerprint", "environment", "git_commit", "train_wall_s")


class AnalysisError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ small statistics
def wilson(k: int, n: int, z: float = 1.959964) -> Dict[str, Any]:
    if n <= 0:
        return {"k": k, "n": n, "rate": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "rate": p, "lo": max(0.0, c - h), "hi": min(1.0, c + h)}


def macro_f1(pred: np.ndarray, true: np.ndarray, n_labels: int) -> float:
    f1s = []
    for c in range(n_labels):
        tp = int(((pred == c) & (true == c)).sum())
        fp = int(((pred == c) & (true != c)).sum())
        fn = int(((pred != c) & (true == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ------------------------------------------------------------------------------------------------ run loading
@dataclass
class GateRun:
    dir: Path
    checks: List[Dict[str, Any]]
    decisions: List[Dict[str, Any]]
    meta: Dict[str, Any]

    @property
    def consumed(self) -> Dict[str, int]:
        return {c["version"]: int(c["records_consumed"]) for c in self.checks}

    def scores(self, step: int):
        return np.load(self.dir / "scores" / f"check_{step:07d}.npz", allow_pickle=False)


def load_run(run_dir: Any, *, gate_subdir: str = "gate") -> GateRun:
    d = Path(run_dir)
    g = d / gate_subdir
    meta = json.loads((d / "run_meta.json").read_text(encoding="utf-8")) if (d / "run_meta.json").is_file() else {}
    run = GateRun(g, _jsonl(g / "checks.jsonl"), _jsonl(g / "gate_decisions.jsonl"), meta)
    return run


def prereg_sha(prereg: Dict[str, Any]) -> str:
    body = {k: v for k, v in prereg.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def freeze_prereg(path: Any, body: Dict[str, Any]) -> Dict[str, Any]:
    """Write the frozen pre-registration (margins, R, seeds, thresholds, hash of the static document) and its own hash."""
    out = dict(body)
    out["sha256"] = prereg_sha(out)
    Path(path).write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    return out


def load_prereg(path: Any) -> Dict[str, Any]:
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    if p.get("sha256") != prereg_sha(p):
        raise AnalysisError(f"{path}: the pre-registration was edited after it was frozen (hash mismatch)")
    return p


def check_provenance(run: GateRun, prereg: Dict[str, Any]) -> Optional[str]:
    """None if the run may be analysed, otherwise the reason it is excluded."""
    missing = [k for k in REQUIRED_META if k not in run.meta]
    if missing:
        return f"missing provenance: {missing}"
    if run.meta["transport"] not in TRANSPORTS:
        return f"transport must be one of {TRANSPORTS}, got {run.meta['transport']!r}"
    if run.meta["prereg_sha256"] != prereg["sha256"]:
        raise AnalysisError(f"run seed {run.meta['seed']} was made under pre-registration {run.meta['prereg_sha256'][:12]}, not the frozen {prereg['sha256'][:12]}")
    errs = [d for d in run.decisions if d.get("status") == "error"]
    if errs:
        return f"{len(errs)} gate error decision(s), first at step {errs[0]['step']}: {errs[0].get('reasons') or errs[0].get('reason_codes')}"
    if not run.checks:
        return "no checks were recorded"
    return None


# ------------------------------------------------------------------------------------------------ margin calibration (one rule, every arm)
def _pairs(run: GateRun, lags: int = 3, min_monitor: int = 100):
    """(step, lag, correct arrays per set, delta_E) for every candidate and each of its last ``lags`` predecessors, from the record-only run."""
    out = []
    for d in run.decisions:
        if d.get("policy") != "record_only":
            continue
        step, cand = d["step"], d["version"]
        z = run.scores(step)
        refs = list(d.get("refs") or [])
        for j, ref in enumerate(reversed(refs[-lags:]), 1):             # refs are oldest..newest; lag 1 = the most recent predecessor
            sets = {}
            for name in ("fresh", "anchor", "monitor"):
                kc, kr = f"{cand}|{name}|pred", f"{ref}|{name}|pred"
                if kc in z.files and kr in z.files:
                    true = z[f"{cand}|{name}|true"]
                    sets[name] = ((z[kc] == true).astype(float), (z[kr] == z[f"{ref}|{name}|true"]).astype(float))
            if "monitor" not in sets or sets["monitor"][0].size < min_monitor:
                continue
            delta_e = float(sets["monitor"][0].mean() - sets["monitor"][1].mean())
            fresh_ok = bool(d.get("info", {}).get("fresh_window", {}).get("sufficient")) and "fresh" in sets
            out.append({"step": step, "lag": j, "sets": sets, "delta_E": delta_e, "fresh_ok": fresh_ok, "anchor_ok": "anchor" in sets})
    return out


def _promote(pair, arm: str, m_f: float, m_a: float, *, alpha: float, draws: int, multiplicity: str, min_n: int, seed: int) -> bool:
    cfg = TwoSetGateConfig(m_f=m_f, m_a=m_a, alpha=alpha, min_n_fresh=min_n, min_n_anchor=min_n, draws=draws, seed=seed, multiplicity=multiplicity,
                           use_fresh=arm == "C_two_set", use_anchor=True)
    f = a = None
    if cfg.use_fresh:
        c, i = pair["sets"]["fresh"]
        f = SetScores("fresh", list(c), list(i), "same", "same")
    c, i = pair["sets"]["anchor"]
    a = SetScores("anchor", list(c), list(i), "same", "same")
    return evaluate_two_set_gate(f, a, cfg).promote


def calibrate_margins(run: GateRun, *, grid: Sequence[float] = GRID, lags: int = 3, alpha: float = 0.05, draws: int = 1000, multiplicity: str = "holm",
                      min_n: int = 500, seed: int = 0) -> Dict[str, Any]:
    """The pre-declared rule: the SMALLEST margin such that (i) no pair with delta_E <= -0.03 is promoted and (ii) at least 70% of pairs with
    delta_E >= +0.01 are promoted. B has one margin; C has (m_f, m_a) on the grid, ranked by m_f + m_a then m_f. If (ii) cannot be met the arm gets
    the smallest margin that satisfies (i) (or the smallest grid value if even that fails) and the shortfall is reported, not tuned away."""
    pairs = _pairs(run, lags)
    res: Dict[str, Any] = {"n_pairs_total": len(pairs), "rule": {"harm": HARM, "improve": IMPROVE, "recall_target": RECALL_TARGET, "grid": list(grid), "lags": lags,
                                                                  "alpha": alpha, "multiplicity": multiplicity, "draws": draws},
                           "caveat": "A small sample (about 8 candidates x 3 lags) chose these margins; they are pre-declared, not optimised on the evaluation segment."}

    def evaluate(arm: str, combos: Sequence[Tuple[float, float]], usable) -> Dict[str, Any]:
        rows = [p for p in pairs if usable(p)]
        harmful = [p for p in rows if p["delta_E"] <= HARM]
        improving = [p for p in rows if p["delta_E"] >= IMPROVE]
        table = []
        for m_f, m_a in combos:
            fp = sum(_promote(p, arm, m_f, m_a, alpha=alpha, draws=draws, multiplicity=multiplicity, min_n=min_n, seed=seed) for p in harmful)
            tp = sum(_promote(p, arm, m_f, m_a, alpha=alpha, draws=draws, multiplicity=multiplicity, min_n=min_n, seed=seed) for p in improving)
            recall = tp / len(improving) if improving else None
            table.append({"m_f": m_f, "m_a": m_a, "harmful_promoted": fp, "improving_promoted": tp, "recall": recall})
        ok_i = [t for t in table if t["harmful_promoted"] == 0]
        ok_both = [t for t in ok_i if t["recall"] is not None and t["recall"] >= RECALL_TARGET]
        key = lambda t: (t["m_f"] + t["m_a"], t["m_f"])
        if ok_both:
            pick, status = min(ok_both, key=key), "both_conditions_met"
        elif ok_i:
            pick, status = min(ok_i, key=key), "shortfall_on_recall" if improving else "no_improving_pairs"
        else:
            pick, status = min(table, key=key), "harmful_pair_promoted_at_every_margin"
        return {"n_pairs": len(rows), "n_harmful": len(harmful), "n_improving": len(improving), "table": table, "chosen": {"m_f": pick["m_f"], "m_a": pick["m_a"]}, "status": status}

    res["B_anchor_only"] = evaluate("B_anchor_only", [(m, m) for m in grid], lambda p: p["anchor_ok"])
    res["C_two_set"] = evaluate("C_two_set", [(f, a) for f in grid for a in grid], lambda p: p["anchor_ok"] and p["fresh_ok"])
    res["D_fresh_only"] = None
    return res


def injection_damage_check(run: GateRun, sidecar: Dict[str, Any], every_k: int, rps: int) -> Dict[str, Any]:
    """Gate-independent proof the injections hurt: per window, the worst candidate-vs-predecessor delta_E on the monitor set (must reach <= -3 points)."""
    cons = run.consumed
    by_step = {c["step"]: c for c in run.checks}
    pairs = [p for p in _pairs(run, lags=1) if p["lag"] == 1]
    out = []
    for w in sidecar["windows"]:
        lo, hi = w["start_index"], w["end_index"] + 2 * every_k * rps
        cand = [p["delta_E"] for p in pairs if lo < int(by_step[p["step"]]["records_consumed"]) <= hi]
        out.append({"kind": w["kind"], "start_step": w["start_step"], "worst_delta_E": min(cand) if cand else None, "n_candidates": len(cand),
                    "reaches_minus_3_points": bool(cand) and min(cand) <= HARM})
    return {"windows": out, "all_reach": all(o["reaches_minus_3_points"] for o in out)}


def recovery_checks(run: GateRun, sidecar: Dict[str, Any], rps: int, every_k: int, tol: float = 0.01) -> int:
    """R: the number of checks after an injection ends until candidates' monitor accuracy is back within ``tol`` of its pre-window level (max over windows, at least 1)."""
    acc = []
    for d in run.decisions:
        if d.get("policy") == "record_only" and d.get("candidate", {}).get("monitor"):
            acc.append((int(next(c for c in run.checks if c["step"] == d["step"])["records_consumed"]), d["candidate"]["monitor"]["accuracy"]))
    acc.sort()
    worst = 1
    for w in sidecar["windows"]:
        before = [a for r, a in acc if r <= w["start_index"]][-2:]
        if not before:
            continue
        pre = float(np.mean(before))
        after = [(r, a) for r, a in acc if r > w["end_index"]]
        for k, (_, a) in enumerate(after, 1):
            if a >= pre - tol:
                worst = max(worst, k)
                break
        else:
            worst = max(worst, len(after) + 1)
    return worst


# ------------------------------------------------------------------------------------------------ main-run metrics
def _eval_checks(run: GateRun, min_monitor: int = 100) -> List[Dict[str, Any]]:
    out = []
    for c in run.checks:
        if c["clock"] and c["clock"] >= EVAL_START and not c.get("error"):
            out.append(c)
    return out


def tainted_windows(sidecar: Dict[str, Any], R: int, every_k: int, rps: int) -> List[Tuple[int, int]]:
    return [(w["start_index"], w["end_index"] + R * every_k * rps) for w in sidecar["windows"]]


def _in_spans(records: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(lo < records <= hi for lo, hi in spans)


def arm_metrics(run: GateRun, arm: str, sidecar: Dict[str, Any], R: int, every_k: int, rps: int, n_labels: int, min_monitor: int = 100) -> Dict[str, Any]:
    spans = tainted_windows(sidecar, R, every_k, rps)
    cons = run.consumed
    rows = {d["step"]: d for d in run.decisions if d.get("policy") == arm}
    checks = _eval_checks(run)
    series: List[Dict[str, Any]] = []
    for c in checks:
        d = rows.get(c["step"])
        if d is None or not d.get("served_monitor") or d["served_monitor"]["n"] < min_monitor:
            continue
        z = run.scores(c["step"])
        v = d["served_after"]
        pred, true = z[f"{v}|monitor|pred"], z[f"{v}|monitor|true"]
        anch = d.get("incumbent", {}).get("anchor") if not d["promoted"] else d.get("candidate", {}).get("anchor")
        series.append({"step": c["step"], "records": int(c["records_consumed"]), "clock": c["clock"], "served": v, "acc": float((pred == true).mean()), "n": int(pred.size),
                       "macro_f1": macro_f1(pred, true, n_labels), "anchor_acc": anch["accuracy"] if anch else None,
                       "tainted_span": _in_spans(int(c["records_consumed"]), spans), "served_tainted": _in_spans(cons.get(v, 0), spans) and cons.get(v, 0) > 0,
                       "steps_since_promotion": d.get("steps_since_promotion")})
    dec = [rows[c["step"]] for c in checks if c["step"] in rows]
    harmful = improving = fp = fr = n_neutral = 0
    reasons: Dict[str, int] = {}
    for d in dec:
        for code in d.get("reason_codes") or []:
            reasons[code] = reasons.get(code, 0) + 1
        cm, im = d.get("candidate", {}).get("monitor"), d.get("incumbent", {}).get("monitor")
        if not cm or not im or cm["n"] < min_monitor:
            continue
        delta = cm["accuracy"] - im["accuracy"]
        if delta <= HARM:
            harmful += 1
            fp += int(d["promoted"])
        elif delta >= IMPROVE:
            improving += 1
            fr += int(not d["promoted"])
        else:
            n_neutral += 1
    acc = np.array([s["acc"] for s in series])
    tainted = np.array([s["tainted_span"] for s in series], dtype=bool)
    wall = sum(c["wall_s"] for c in run.checks)
    return {
        "arm": arm, "n_checks": len(series), "mean_served_acc": float(acc.mean()) if acc.size else None,
        "mean_served_acc_in_tainted_spans": float(acc[tainted].mean()) if tainted.any() else None,
        "mean_served_acc_outside_tainted_spans": float(acc[~tainted].mean()) if (~tainted).any() else None,
        "mean_served_macro_f1": float(np.mean([s["macro_f1"] for s in series])) if series else None,
        "mean_anchor_acc": float(np.mean([s["anchor_acc"] for s in series if s["anchor_acc"] is not None])) if any(s["anchor_acc"] is not None for s in series) else None,
        "final_acc": series[-1]["acc"] if series else None, "final_macro_f1": series[-1]["macro_f1"] if series else None,
        "promotions": sum(int(d["promoted"]) for d in dec), "refusals": sum(int(not d["promoted"]) for d in dec), "reason_codes": reasons,
        "false_promotions": wilson(fp, harmful), "false_refusals": wilson(fr, improving), "neutral_candidates": n_neutral,
        "damage_exposure_checks": sum(1 for s in series if s["served_tainted"]), "tainted_span_checks": int(tainted.sum()),
        "steps_since_promotion_mean": float(np.mean([s["steps_since_promotion"] for s in series if s["steps_since_promotion"] is not None])) if series else None,
        "steps_since_promotion_max": max((s["steps_since_promotion"] for s in series if s["steps_since_promotion"] is not None), default=None),
        "time_to_recover_steps": _time_to_recover(series, sidecar, every_k, rps),
        "gate_wall_s_total": wall, "gate_share_of_run": wall / (wall + float(run.meta["train_wall_s"])) if run.meta.get("train_wall_s") is not None else None,
        "series": series,
    }


def _time_to_recover(series: List[Dict[str, Any]], sidecar: Dict[str, Any], every_k: int, rps: int, tol: float = 0.01) -> List[Dict[str, Any]]:
    out = []
    for w in sidecar["windows"]:
        pre = [s["acc"] for s in series if s["records"] <= w["start_index"]][-1:]
        end_step = w["start_step"] + w["n_steps"]
        rec = None
        if pre:
            for s in series:
                if s["records"] > w["end_index"] and s["acc"] >= pre[0] - tol:
                    rec = s["step"] - end_step
                    break
        out.append({"kind": w["kind"], "pre_acc": pre[0] if pre else None, "steps_to_recover": rec, "recovered": rec is not None})
    return out


def paired_diff(run: GateRun, arm_a: str, arm_b: str, *, draws: int = 2000, seed: int = 0, min_monitor: int = 100) -> Dict[str, Any]:
    """Mean over evaluation checks of (accuracy of arm_a's served version - arm_b's) on the SAME monitor rows, with a row-level paired bootstrap
    (rows resampled within each check). Covers test-sample noise only; training variance is the seeds."""
    ra = {d["step"]: d for d in run.decisions if d.get("policy") == arm_a}
    rb = {d["step"]: d for d in run.decisions if d.get("policy") == arm_b}
    per_check = []
    for c in _eval_checks(run):
        da, db = ra.get(c["step"]), rb.get(c["step"])
        if not da or not db or not da.get("served_monitor") or da["served_monitor"]["n"] < min_monitor:
            continue
        z = run.scores(c["step"])
        a = (z[f"{da['served_after']}|monitor|pred"] == z[f"{da['served_after']}|monitor|true"]).astype(float)
        b = (z[f"{db['served_after']}|monitor|pred"] == z[f"{db['served_after']}|monitor|true"]).astype(float)
        per_check.append(a - b)
    if not per_check:
        return {"n_checks": 0, "mean_diff": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    means = np.zeros(draws)
    for diff in per_check:
        idx = rng.integers(0, diff.size, size=(draws, diff.size))
        means += diff[idx].mean(axis=1)
    means /= len(per_check)
    pt = float(np.mean([d.mean() for d in per_check]))
    return {"n_checks": len(per_check), "mean_diff": pt, "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5))}


def evaluate_hypotheses(per_seed: Dict[int, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """H1-H3 exactly as pre-registered. ``per_seed[seed][arm]`` is the output of ``arm_metrics``."""
    seeds = sorted(per_seed)
    out: Dict[str, Any] = {}

    def g(s, arm, k):
        return per_seed[s][arm][k]

    h1 = []
    for s in seeds:
        a, c = g(s, "A_no_gate", "mean_served_acc_in_tainted_spans"), g(s, "C_two_set", "mean_served_acc_in_tainted_spans")
        h1.append({"seed": s, "A_exposure_checks": g(s, "A_no_gate", "damage_exposure_checks"), "A_in_spans": a, "C_in_spans": c,
                   "gap_points": None if a is None or c is None else 100 * (c - a)})
    out["H1"] = {"holds": all(x["A_exposure_checks"] > 0 and x["gap_points"] is not None and x["gap_points"] >= 3.0 for x in h1), "per_seed": h1,
                 "criterion": "A's damage exposure > 0 and C's mean served accuracy during tainted spans beats A's by >= 3 points, in every seed"}
    h2 = []
    for s in seeds:
        b, c = per_seed[s]["B_anchor_only"], per_seed[s]["C_two_set"]
        h2.append({"seed": s, "B_false_refusals": b["false_refusals"]["k"], "C_false_refusals": c["false_refusals"]["k"],
                   "C_minus_B_points": 100 * (c["mean_served_acc"] - b["mean_served_acc"])})
    out["H2"] = {"holds": sum(x["B_false_refusals"] for x in h2) > sum(x["C_false_refusals"] for x in h2) and sum(x["C_minus_B_points"] >= 1.0 for x in h2) >= max(2, math.ceil(2 * len(h2) / 3)),
                 "per_seed": h2, "criterion": "B refuses more improving candidates than C (summed over seeds) AND C beats B by >= 1 point in at least 2 of 3 seeds"}
    h3 = []
    for s in seeds:
        b, c, a = per_seed[s]["B_anchor_only"], per_seed[s]["C_two_set"], per_seed[s]["A_no_gate"]
        h3.append({"seed": s, "C_false_promotions": c["false_promotions"]["k"], "B_false_promotions": b["false_promotions"]["k"],
                   "C_minus_A_outside_points": None if c["mean_served_acc_outside_tainted_spans"] is None else 100 * (c["mean_served_acc_outside_tainted_spans"] - a["mean_served_acc_outside_tainted_spans"])})
    out["H3"] = {"holds": sum(x["C_false_promotions"] for x in h3) <= sum(x["B_false_promotions"] for x in h3) and all(x["C_minus_A_outside_points"] is not None and x["C_minus_A_outside_points"] >= -1.0 for x in h3),
                 "per_seed": h3, "criterion": "C's false promotions <= B's (summed) AND C trails A by no more than 1 point outside tainted spans, in every seed"}
    return out


def evaluate_hypotheses_v2(per_seed: Dict[int, Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """H4-H6 of the second pre-registration (docs/ImplementationPlan/PREREG-gate-stream-v2.md), exactly as written there. F = two-set gate whose anchor is the moving
    recent-past window; C = the first experiment's two-set gate with the fixed 2012-2013 anchor; A = no gate. G is reported, not tested."""
    seeds = sorted(per_seed)
    out: Dict[str, Any] = {}
    h4 = [{"seed": s, "F_false_promotions": per_seed[s]["F_two_set_lagged"]["false_promotions"]["k"], "F_harmful_candidates": per_seed[s]["F_two_set_lagged"]["false_promotions"]["n"],
           "F_damage_exposure_checks": per_seed[s]["F_two_set_lagged"]["damage_exposure_checks"], "A_damage_exposure_checks": per_seed[s]["A_no_gate"]["damage_exposure_checks"]} for s in seeds]
    out["H4"] = {"holds": sum(x["F_false_promotions"] for x in h4) <= 1 and all(x["F_damage_exposure_checks"] <= 2 for x in h4) and all(x["A_damage_exposure_checks"] > 0 for x in h4),
                 "per_seed": h4, "criterion": "F promotes at most 1 harmful candidate summed over seeds AND the version F serves has trained on damaged rows in at most 2 checks per seed (A's exposure > 0 in every seed)"}
    h5 = []
    for s in seeds:
        f, c = per_seed[s]["F_two_set_lagged"]["false_refusals"], per_seed[s]["C_two_set"]["false_refusals"]
        h5.append({"seed": s, "F_false_refusals": f["k"], "C_false_refusals": c["k"], "n_improving": f["n"], "F_rate": f["rate"], "C_rate": c["rate"]})
    out["H5"] = {"holds": all(x["F_rate"] is not None and x["F_rate"] <= 0.5 for x in h5) and sum(x["F_false_refusals"] for x in h5) < sum(x["C_false_refusals"] for x in h5),
                 "per_seed": h5, "criterion": "F refuses at most half of the improving candidates in every seed AND fewer than C in total"}
    h6 = []
    for s in seeds:
        a, c, f = per_seed[s]["A_no_gate"], per_seed[s]["C_two_set"], per_seed[s]["F_two_set_lagged"]
        h6.append({"seed": s, "F_minus_C_points": 100 * (f["mean_served_acc"] - c["mean_served_acc"]),
                   "F_minus_A_outside_points": None if f["mean_served_acc_outside_tainted_spans"] is None or a["mean_served_acc_outside_tainted_spans"] is None
                   else 100 * (f["mean_served_acc_outside_tainted_spans"] - a["mean_served_acc_outside_tainted_spans"])})
    out["H6"] = {"holds": sum(x["F_minus_C_points"] >= 2.0 for x in h6) >= max(2, math.ceil(2 * len(h6) / 3))
                 and all(x["F_minus_A_outside_points"] is not None and x["F_minus_A_outside_points"] >= -2.0 for x in h6),
                 "per_seed": h6, "criterion": "F's mean served accuracy beats C's by >= 2 points in at least 2 of 3 seeds AND F trails A by no more than 2 points outside the damaged spans in every seed"}
    return out


def analyze(run_dirs: Dict[int, Any], prereg: Dict[str, Any], sidecars: Dict[int, Dict[str, Any]], *, n_labels: int, every_k: int, rps: int) -> Dict[str, Any]:
    """Compute everything for the seeds whose runs are admissible; list the others with the reason."""
    included: Dict[int, Dict[str, Dict[str, Any]]] = {}
    excluded: Dict[int, str] = {}
    paired: Dict[int, Dict[str, Any]] = {}
    transports = set()
    for seed, d in sorted(run_dirs.items()):
        run = load_run(d)
        why = check_provenance(run, prereg)
        if why:
            excluded[seed] = why
            continue
        transports.add(run.meta["transport"])
        arms = [a for a in ARMS if any(x.get("policy") == a for x in run.decisions)]
        included[seed] = {a: arm_metrics(run, a, sidecars[seed], prereg["R"], every_k, rps, n_labels) for a in arms}
        paired[seed] = {f"{a}-{b}": paired_diff(run, a, b) for a, b in (("C_two_set", "A_no_gate"), ("C_two_set", "B_anchor_only"), ("B_anchor_only", "A_no_gate"),
                                                                          ("F_two_set_lagged", "C_two_set"), ("F_two_set_lagged", "A_no_gate"), ("G_two_set_wide_anchor", "C_two_set")) if a in arms and b in arms}
    res: Dict[str, Any] = {"prereg_sha256": prereg["sha256"], "transport": sorted(transports), "included_seeds": sorted(included), "excluded_seeds": excluded,
                           "per_seed": included, "paired_diffs": paired}
    needed, needed_v2 = {"A_no_gate", "B_anchor_only", "C_two_set"}, {"A_no_gate", "C_two_set", "F_two_set_lagged"}
    if included and all(needed_v2 <= set(v) for v in included.values()):
        res["hypotheses"] = evaluate_hypotheses_v2(included)
    else:
        res["hypotheses"] = evaluate_hypotheses(included) if included and all(needed <= set(v) for v in included.values()) else None
    return res


# ------------------------------------------------------------------------------------------------ rendering
def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def render_table(res: Dict[str, Any]) -> str:
    lines = [f"Transport: {', '.join(res['transport']) or 'none'} | pre-registration {res['prereg_sha256'][:12]} | seeds included {res['included_seeds']}"
             + (f" | EXCLUDED {res['excluded_seeds']}" if res["excluded_seeds"] else ""), "",
             "| seed | arm | served acc % | in tainted spans % | outside % | anchor acc % | promoted/refused | false promotions | false refusals | damage exposure (checks) | max staleness (steps) | gate share % |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed in res["included_seeds"]:
        for arm, m in res["per_seed"][seed].items():
            fp, fr = m["false_promotions"], m["false_refusals"]
            lines.append(f"| {seed} | {arm} | {_pct(m['mean_served_acc'])} | {_pct(m['mean_served_acc_in_tainted_spans'])} | {_pct(m['mean_served_acc_outside_tainted_spans'])} | "
                         f"{_pct(m['mean_anchor_acc'])} | {m['promotions']}/{m['refusals']} | {fp['k']}/{fp['n']} | {fr['k']}/{fr['n']} | {m['damage_exposure_checks']}/{m['tainted_span_checks']} | "
                         f"{m['steps_since_promotion_max']} | {_pct(m['gate_share_of_run'])} |")
    if res.get("hypotheses"):
        lines += ["", "| hypothesis | result | criterion |", "|---|---|---|"]
        for k, v in res["hypotheses"].items():
            lines.append(f"| {k} | {'HOLDS' if v['holds'] else 'DOES NOT HOLD'} | {v['criterion']} |")
    return "\n".join(lines)


def plot_served(res: Dict[str, Any], path: Any, sidecars: Dict[int, Dict[str, Any]]) -> Optional[str]:
    """Served accuracy over time per arm, one panel per seed, injection windows shaded. Returns the path, or None if matplotlib is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    seeds = res["included_seeds"]
    if not seeds:
        return None
    fig, axes = plt.subplots(len(seeds), 1, figsize=(10, 3.2 * len(seeds)), squeeze=False, sharey=True)
    colors = {"A_no_gate": "#c0392b", "B_anchor_only": "#2980b9", "C_two_set": "#27ae60", "D_fresh_only": "#8e44ad", "F_two_set_lagged": "#e67e22", "G_two_set_wide_anchor": "#7f8c8d"}
    for ax, seed in zip(axes[:, 0], seeds):
        for arm, m in res["per_seed"][seed].items():
            xs = [s["step"] for s in m["series"]]
            ax.step(xs, [100 * s["acc"] for s in m["series"]], where="post", label=arm, color=colors.get(arm), lw=1.6)
        for w in sidecars[seed]["windows"]:
            ax.axvspan(w["start_step"], w["start_step"] + w["n_steps"], color="#999", alpha=0.25)
        ax.set_title(f"seed {seed} ({', '.join(res['transport'])})", fontsize=10)
        ax.set_ylabel("served accuracy on the next 183 days (%)")
    axes[-1, 0].set_xlabel("optimizer step (grey = damage injected into the training stream)")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def pair_sensitivity(run: GateRun, prereg: Dict[str, Any], grid: Sequence[float] = GRID, min_monitor: int = 100) -> Dict[str, Any]:
    """Secondary analysis from saved per-example scores. For every (candidate, incumbent) pair some arm actually decided, re-decide it with B's rule at each
    margin, and with C's rule under Holm and under no correction (margins as pre-registered). Reports promotions among harmful / improving pairs.
    This is pair-level sensitivity, NOT a counterfactual path (a different margin would have had different incumbents)."""
    seen, pairs = set(), []
    for d in run.decisions:
        if d.get("policy") not in ARMS or d.get("status") == "error":
            continue
        key = (d["step"], d["version"], d["live_before"])
        if key in seen or d["live_before"] == d["version"]:
            continue
        seen.add(key)
        z = run.scores(d["step"])
        sets = {}
        for name in ("fresh", "anchor", "monitor"):
            kc, ki = f"{d['version']}|{name}|pred", f"{d['live_before']}|{name}|pred"
            if kc in z.files and ki in z.files:
                sets[name] = ((z[kc] == z[f"{d['version']}|{name}|true"]).astype(float), (z[ki] == z[f"{d['live_before']}|{name}|true"]).astype(float))
        if "monitor" not in sets or sets["monitor"][0].size < min_monitor or "anchor" not in sets:
            continue
        info = d.get("info", {}).get("fresh_window", {})
        pairs.append({"sets": sets, "delta_E": float(sets["monitor"][0].mean() - sets["monitor"][1].mean()), "fresh_ok": bool(info.get("sufficient")) and "fresh" in sets, "anchor_ok": True})
    harmful = [p for p in pairs if p["delta_E"] <= HARM]
    improving = [p for p in pairs if p["delta_E"] >= IMPROVE]
    kw = dict(alpha=prereg["alpha"], draws=min(prereg["draws"], 1000), min_n=prereg["n_fresh"], seed=0)
    out: Dict[str, Any] = {"n_pairs": len(pairs), "n_harmful": len(harmful), "n_improving": len(improving), "B_anchor_only_by_margin": {}, "C_two_set": {}}
    for m in grid:
        out["B_anchor_only_by_margin"][str(m)] = {"harmful_promoted": sum(_promote(p, "B_anchor_only", m, m, multiplicity="holm", **kw) for p in harmful),
                                                   "improving_promoted": sum(_promote(p, "B_anchor_only", m, m, multiplicity="holm", **kw) for p in improving)}
    cm = prereg["margins"]["C_two_set"]
    usable_h, usable_i = [p for p in harmful if p["fresh_ok"]], [p for p in improving if p["fresh_ok"]]
    out["C_two_set_by_anchor_margin"] = {str(m): {"m_f": cm["m_f"], "n_harmful": len(usable_h), "n_improving": len(usable_i),
                                                 "harmful_promoted": sum(_promote(p, "C_two_set", cm["m_f"], m, multiplicity="holm", **kw) for p in usable_h),
                                                 "improving_promoted": sum(_promote(p, "C_two_set", cm["m_f"], m, multiplicity="holm", **kw) for p in usable_i)} for m in (*grid, 0.08, 0.10)}
    for mult in ("holm", "none"):
        out["C_two_set"][mult] = {"margins": {"m_f": cm["m_f"], "m_a": cm["m_a"]}, "n_harmful": len(usable_h), "n_improving": len(usable_i),
                                  "harmful_promoted": sum(_promote(p, "C_two_set", cm["m_f"], cm["m_a"], multiplicity=mult, **kw) for p in usable_h),
                                  "improving_promoted": sum(_promote(p, "C_two_set", cm["m_f"], cm["m_a"], multiplicity=mult, **kw) for p in usable_i)}
    return out


def render_margin_sweep(sens: Dict[Any, Dict[str, Any]]) -> str:
    """Readable table of ``pair_sensitivity``: for each seed and margin, how many harmful and how many improving (candidate, incumbent) pairs the rule would have promoted.
    Pair-level only: a different margin would have had different incumbents, so this is NOT what a run with that margin would have served."""
    L = ["# Margin sweep (pair level, from saved scores; no new training)", "",
         "Each row re-decides the same (candidate, incumbent) pairs the arms actually met, with a different margin. **This is not a counterfactual run**: with another margin the incumbent "
         "would have been different from some check on. A run with that margin needs new training (or the exploratory shadow arms of the Kafka run).", ""]
    for seed, r in sorted(sens.items(), key=lambda kv: str(kv[0])):
        L += [f"## seed {seed}: {r['n_pairs']} pairs, {r['n_harmful']} harmful (monitor change <= {100 * HARM:.0f} points), {r['n_improving']} improving (>= +{100 * IMPROVE:.0f} point)", "",
              "| margin | anchor-only (B): harmful promoted | anchor-only (B): improving promoted | two-set (C, fresh margin as registered): harmful promoted | two-set (C): improving promoted |", "|---|---|---|---|---|"]
        b, c = r.get("B_anchor_only_by_margin", {}), r.get("C_two_set_by_anchor_margin", {})
        for m in sorted(set(b) | set(c), key=float):
            bb, cc = b.get(m), c.get(m)
            L.append(f"| {m} | " + (f"{bb['harmful_promoted']}/{r['n_harmful']} | {bb['improving_promoted']}/{r['n_improving']}" if bb else "- | -") + " | "
                     + (f"{cc['harmful_promoted']}/{cc['n_harmful']} | {cc['improving_promoted']}/{cc['n_improving']}" if cc else "- | -") + " |")
        L.append("")
    return "\n".join(L)
