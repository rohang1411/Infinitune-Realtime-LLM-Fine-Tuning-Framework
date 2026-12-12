"""Synthetic gate-run directories in exactly the format GateController writes (for analysis tests)."""

import json
from pathlib import Path

import numpy as np

N_LAB = 4


def correctness_chain(deltas, n=600, base_correct=300):
    """Correctness vectors for successive versions; version i differs from i-1 by |deltas[i-1]| flipped rows (+ = wrong->right, - = right->wrong)."""
    cur = np.zeros(n, dtype=bool)
    cur[:base_correct] = True
    out = [cur.copy()]
    for d in deltas:
        if d > 0:
            idx = np.flatnonzero(~cur)[:d]
            cur[idx] = True
        elif d < 0:
            idx = np.flatnonzero(cur)[::-1][:-d]
            cur[idx] = False
        out.append(cur.copy())
    return out


def to_pred(correct, true):
    return np.where(correct, true, (true + 1) % N_LAB).astype(np.int16)


def write_run(root: Path, *, checks, npz, decisions, meta=None):
    g = root / "gate"
    (g / "scores").mkdir(parents=True, exist_ok=True)
    (g / "checks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in checks))
    (g / "gate_decisions.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions))
    for step, arrays in npz.items():
        np.savez_compressed(g / "scores" / f"check_{step:07d}.npz", **arrays)
    if meta is not None:
        (root / "run_meta.json").write_text(json.dumps(meta))
    return root


def summary(correct):
    return {"n": int(correct.size), "accuracy": float(correct.mean()), "macro_f1": float(correct.mean()), "set_sha": "s"}


def record_only_run(root: Path, version_correct, *, sets=("fresh", "anchor", "monitor"), clock="2013-06-30", k=100, rps=16, sufficient=True, lags=3):
    """version_correct: list of dict set->bool array per version (index = check number 1..). Writes a record-only run."""
    rng = np.random.default_rng(0)
    n = len(next(iter(version_correct[0].values())))
    true = {s: rng.integers(0, N_LAB, n).astype(np.int16) for s in sets}
    checks, decisions, npz = [], [], {}
    for i, vc in enumerate(version_correct, 1):
        step, v = i * k, f"step_{i * k}"
        refs = [f"step_{j * k}" for j in range(max(1, i - lags), i)]
        arrays = {}
        for j in list(range(max(1, i - lags), i)) + [i]:
            for s in sets:
                arrays[f"step_{j * k}|{s}|pred"] = to_pred(version_correct[j - 1][s], true[s])
                arrays[f"step_{j * k}|{s}|true"] = true[s]
        npz[step] = arrays
        checks.append({"step": step, "version": v, "clock": clock, "records_consumed": step * rps, "wall_s": 1.0, "error": None})
        decisions.append({"step": step, "version": v, "policy": "record_only", "refs": refs,
                          "info": {"fresh_window": {"sufficient": sufficient}}, "candidate": {s: summary(vc[s]) for s in sets}})
    return write_run(root, checks=checks, npz=npz, decisions=decisions)


def main_run(root: Path, qualities, *, seed=1, k=100, rps=16, arms=("A_no_gate", "B_anchor_only", "C_two_set"), promote=None, meta=None, n=600, clock0="2014-02-01"):
    """qualities[i] = accuracy of the candidate at check i+1 on the monitor and anchor sets. ``promote(arm, i, q_cand, q_inc)`` decides; default: A all, B/C unless q drops > 0.03."""
    promote = promote or (lambda arm, i, qc, qi: True if arm == "A_no_gate" else qc >= qi - 0.03)
    rng = np.random.default_rng(seed)
    true = rng.integers(0, N_LAB, n).astype(np.int16)

    def corr(q):
        c = np.zeros(n, dtype=bool)
        c[:int(round(q * n))] = True
        return c

    live = {a: ("step_0", 0.5) for a in arms}
    last_prom = {a: 0 for a in arms}
    checks, decisions, npz = [], [], {}
    for i, q in enumerate(qualities, 1):
        step, v = i * k, f"step_{i * k}"
        arrays, qs = {}, {v: q}
        for a in arms:
            qs[live[a][0]] = live[a][1]
        for ver, qq in qs.items():
            arrays[f"{ver}|monitor|pred"] = to_pred(corr(qq), true)
            arrays[f"{ver}|monitor|true"] = true
        npz[step] = arrays
        checks.append({"step": step, "version": v, "clock": clock0, "records_consumed": step * rps, "wall_s": 2.0, "error": None})
        for a in arms:
            before, q_inc = live[a]
            prom = bool(promote(a, i, q, q_inc))
            if prom:
                live[a] = (v, q)
                last_prom[a] = step
            served, q_served = live[a]
            decisions.append({"step": step, "version": v, "policy": a, "live_before": before, "promoted": prom, "served_after": served,
                              "steps_since_promotion": step - last_prom[a], "status": "promoted" if prom else "refused",
                              "reason_codes": ["ok"] if prom else ["anchor_inferior"],
                              "candidate": {"monitor": summary(corr(q)), "anchor": summary(corr(q))}, "incumbent": {"monitor": summary(corr(q_inc)), "anchor": summary(corr(q_inc))},
                              "served_monitor": summary(corr(q_served))})
    meta = {"seed": seed, "transport": "in_process", "prereg_sha256": "p" * 64, "config": {}, "data_fingerprint": "d", "environment": {}, "git_commit": "c", "train_wall_s": 100.0, **(meta or {})}
    return write_run(root, checks=checks, npz=npz, decisions=decisions, meta=meta)
