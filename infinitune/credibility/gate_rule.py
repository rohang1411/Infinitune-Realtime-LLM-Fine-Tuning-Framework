"""Re-judge RECORDED candidates under the two burdens of proof a promotion gate can have (a POST HOC re-analysis: no new training, rules compared after the data were seen).

    python -m infinitune.credibility.gate_rule --recorded R --cycles GATE_RESULT.json [...] --out OUT

* ``prove_ok`` (the default rule): promote only when the candidate is proven not worse by more than the margin.
* ``refuse_worse``: promote unless the candidate is proven worse by more than the margin.

Two sources. (1) The clean-stream run: every pair (the model 100 steps earlier, the newer model) on the recorded fresh and anchor scores; the truth is the change on the
monitor rows, which the gate never reads. Nothing was damaged there, so this measures how often each rule holds back an update that would have helped.
(2) Gate trials with deliberately damaged training labels: the truth is the damage level. This measures how often each rule lets damage through.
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
from infinitune.eval.gate import SetScores, TwoSetGateConfig, evaluate_two_set_gate
from infinitune.streaming import analysis as A

KIND, FILENAME = "gate_rule", "gate_rule_result.json"
MARGINS = (0.0, 0.01, 0.03)
RULES = ("prove_ok", "refuse_worse")
IMPROVE, HARM = 0.01, -0.03          # change of monitor accuracy that counts as a real gain, or real harm (as in the streaming analysis)


def decide(sets: Dict[str, Any], rule: str, margin: float, *, draws: int, seed: int) -> bool:
    cfg = TwoSetGateConfig(m_f=margin, m_a=margin, min_n_fresh=1, min_n_anchor=1, draws=draws, seed=seed, refuse_only_if_worse=rule == "refuse_worse",
                           use_fresh="fresh" in sets, use_anchor="anchor" in sets)
    score = {name: SetScores(name, list(c), list(i), name, name) for name, (c, i) in sets.items()}
    return evaluate_two_set_gate(score.get("fresh"), score.get("anchor"), cfg).promote


def stream_pairs(recorded: Path, seeds: Sequence[int]) -> List[Dict[str, Any]]:
    out = []
    for s in seeds:
        run = A.load_run(recorded / "runs" / f"seed_{s}")
        for c in run.checks:
            step = c["step"]
            z = run.scores(step)
            new, old = f"step_{step}", f"step_{step - 100}"
            sets = {}
            for name in ("fresh", "anchor", "monitor"):
                if f"{new}|{name}|pred" in z.files and f"{old}|{name}|pred" in z.files:
                    true = z[f"{new}|{name}|true"]
                    sets[name] = ((z[f"{new}|{name}|pred"] == true).astype(float), (z[f"{old}|{name}|pred"] == z[f"{old}|{name}|true"]).astype(float))
            if "monitor" not in sets or "fresh" not in sets or sets["monitor"][0].size < 100:
                continue
            cand, inc = sets.pop("monitor")
            out.append({"seed": s, "step": step, "delta": float(cand.mean() - inc.mean()), "sets": sets})
    return out


def damage_cycles(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    from infinitune.bench.gate_cycles import _unbits
    out = []
    for p in paths:
        res = json.loads(Path(p).read_text(encoding="utf-8"))
        for c in res["cycles"]:
            if c.get("status") == "ok" and c.get("scores") and c["level"] != "v1":
                out.append({"study": Path(p).parent.name, "level": c["level"], "delta": c["delta"],
                            "sets": {"fresh": (np.array(_unbits(c["scores"], "candidate")), np.array(_unbits(c["scores"], "incumbent")))}})
    return out


def rejudge(pairs: List[Dict[str, Any]], cycles: List[Dict[str, Any]], *, draws: int = 2000) -> Dict[str, Any]:
    stream, damage = [], []
    good = [p for p in pairs if p["delta"] >= IMPROVE]
    bad = [p for p in pairs if p["delta"] <= HARM]
    for margin in MARGINS:
        for rule in RULES:
            ok = [decide(p["sets"], rule, margin, draws=draws, seed=i) for i, p in enumerate(pairs)]
            verdict = {id(p): v for p, v in zip(pairs, ok)}
            stream.append({"rule": rule, "margin": margin, "pairs": len(pairs), "refused": sum(not v for v in ok), "good_updates": len(good),
                           "good_refused": sum(not verdict[id(p)] for p in good), "harmful_updates": len(bad), "harmful_promoted": sum(verdict[id(p)] for p in bad)})
            by_level: Dict[str, List[bool]] = {}
            for i, c in enumerate(cycles):
                by_level.setdefault(c["level"], []).append(decide(c["sets"], rule, margin, draws=draws, seed=i))
            damage.append({"rule": rule, "margin": margin, "promoted_by_level": {k: [int(sum(v)), len(v)] for k, v in sorted(by_level.items())}})
    return {"stream": stream, "damage": damage}


def render(res: Dict[str, Any]) -> str:
    levels = sorted({k for d in res["damage"] for k in d["promoted_by_level"]})
    L = ["# The gate's burden of proof, re-judged on recorded candidates (post hoc)", "",
         "No new training. The rules were compared after these data had been seen, so this is evidence for what to test next, not a test.", "",
         "## Clean drifting stream (no damage): updates held back", "",
         K.md_table(["rule", "margin", "updates refused", "good updates refused", "harmful updates promoted"],
                    [[r["rule"], r["margin"], f"{r['refused']} of {r['pairs']}", f"{r['good_refused']} of {r['good_updates']}", f"{r['harmful_promoted']} of {r['harmful_updates']}"] for r in res["stream"]]),
         "", "## Damaged training labels: candidates promoted", "",
         K.md_table(["rule", "margin"] + levels, [[d["rule"], d["margin"]] + [(f"{d['promoted_by_level'][k][0]} of {d['promoted_by_level'][k][1]}" if k in d["promoted_by_level"] else "-") for k in levels]
                                                  for d in res["damage"]])]
    return "\n".join(L)


def run(recorded: Path, cycle_files: Sequence[Path], out: Path, *, seeds: Sequence[int] = (51, 52, 53), draws: int = 2000) -> Dict[str, Any]:
    t0 = time.time()
    res = K.new_result(KIND, "gate_rule_rejudge", config={"seeds": list(seeds), "margins": list(MARGINS), "cycle_studies": [Path(p).parent.name for p in cycle_files],
                                                          "draws": draws, "post_hoc": True}, seed=None)
    res.update(rejudge(stream_pairs(recorded, seeds), damage_cycles(cycle_files), draws=draws))
    res["verdict"] = "post hoc; no rule was fixed in advance"
    res["summary_table"] = {"columns": ["rule", "margin", "updates refused", "good updates refused", "harmful updates promoted"],
                            "rows": [[r["rule"], str(r["margin"]), f"{r['refused']} of {r['pairs']}", f"{r['good_refused']} of {r['good_updates']}",
                                      f"{r['harmful_promoted']} of {r['harmful_updates']}"] for r in res["stream"]]}
    K.write_result(out, FILENAME, res, render(res), status=K.STATUS_OK, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recorded", required=True)
    ap.add_argument("--cycles", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(Path(a.recorded), [Path(p) for p in a.cycles], Path(a.out))
    print(render(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
