"""Exploratory, pair level, from saved scores only (no new training): re-decide the (candidate, incumbent) pairs the arms met in one run with the two-set rule
at several anchor margins, once with the fixed 2012-2013 anchor and once with the moving recent-past ("lagged") set. NOT a counterfactual path: with another margin
the incumbents would have been different. Usage: python scripts/gate_stream_lagged_margin_sweep.py <run folder, e.g. .../confirm_v2/runs/seed_45> [min_step]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from infinitune.eval.gate import SetScores, TwoSetGateConfig, evaluate_two_set_gate

HARM, IMPROVE = -0.03, 0.01
MARGINS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.08)


def pairs(gate_dir: Path, min_step: int):
    dec = [json.loads(ln) for ln in (gate_dir / "gate_decisions.jsonl").read_text().splitlines() if ln.strip()]
    seen, out = set(), []
    for d in dec:
        if d.get("status") == "error" or d["live_before"] == d["version"] or d["step"] < min_step:
            continue
        key = (d["step"], d["version"], d["live_before"])
        if key in seen:
            continue
        seen.add(key)
        z = np.load(gate_dir / "scores" / f"check_{d['step']:07d}.npz")
        s = {}
        for n in ("fresh", "lagged", "monitor", "anchor"):
            kc, ki = f"{d['version']}|{n}|pred", f"{d['live_before']}|{n}|pred"
            if kc in z.files and ki in z.files:
                s[n] = ((z[kc] == z[f"{d['version']}|{n}|true"]).astype(float), (z[ki] == z[f"{d['live_before']}|{n}|true"]).astype(float))
        if "monitor" in s and s["monitor"][0].size >= 100 and "lagged" in s and "fresh" in s:
            out.append({"step": d["step"], "sets": s, "delta_monitor": float(s["monitor"][0].mean() - s["monitor"][1].mean())})
    return out


def promote(p, m_f: float, m_a: float, second: str) -> bool:
    cfg = TwoSetGateConfig(m_f=m_f, m_a=m_a, alpha=0.05, min_n_fresh=500, min_n_anchor=500, draws=1000, seed=0, multiplicity="holm", use_fresh=True, use_anchor=True)
    f = SetScores("fresh", list(p["sets"]["fresh"][0]), list(p["sets"]["fresh"][1]), "s", "s")
    a = SetScores("anchor", list(p["sets"][second][0]), list(p["sets"][second][1]), "s", "s")
    return evaluate_two_set_gate(f, a, cfg).promote


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    gate = Path(argv[0]) / "gate"
    ps = pairs(gate, int(argv[1]) if len(argv) > 1 else 800)
    harmful = [p for p in ps if p["delta_monitor"] <= HARM]
    improving = [p for p in ps if p["delta_monitor"] >= IMPROVE]
    print(f"# Moving-anchor margin sweep (exploratory, pair level): {len(ps)} pairs, {len(harmful)} harmful (monitor change <= -3 points), {len(improving)} improving (>= +1 point)\n")
    print("Fresh margin 0.01 as registered; only the second set and its margin change. Holm over the two checks, alpha 0.05. Not a counterfactual path.\n")
    print("| second-set margin | moving set: harmful promoted | moving set: improving promoted | fixed 2012-13 anchor: harmful promoted | fixed anchor: improving promoted |\n|---|---|---|---|---|")
    for m in MARGINS:
        r = {s: (sum(promote(p, 0.01, m, s) for p in harmful), sum(promote(p, 0.01, m, s) for p in improving)) for s in ("lagged", "anchor")}
        print(f"| {m} | {r['lagged'][0]}/{len(harmful)} | {r['lagged'][1]}/{len(improving)} | {r['anchor'][0]}/{len(harmful)} | {r['anchor'][1]}/{len(improving)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
