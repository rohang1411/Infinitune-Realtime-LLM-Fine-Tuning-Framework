"""Operating characteristics of the promotion gate by SIMULATION (no model is trained or scored here).

For a known true accuracy difference d between candidate and incumbent on paired 0/1 outcomes, how often does the gate promote?
  * d = 0       -> the rate is the false-promote rate under a tie
  * d < 0       -> the rate is the false-promote rate for a real regression
  * d > 0       -> the rate is the power to detect a real improvement
Two gate modes: non-inferiority with margin 0 (paired bootstrap) and superiority (exact McNemar).
Assumption stated in the output: the incumbent is right on 80% of rows and the two models disagree on 10% of rows
(candidate wins w, loses l, with w + l = 0.10 and w - l = d). Real discordance differs; the numbers are conditional on it.
Writes reports/measured/gate_operating_characteristics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infinitune.eval.gate import GateConfig, evaluate_gate  # noqa: E402

BASE_ACC, DISAGREE = 0.80, 0.10


def paired(n: int, d: float, rng: np.random.Generator):
    w, l = (DISAGREE + d) / 2, (DISAGREE - d) / 2
    u = rng.random(n)
    inc = np.zeros(n)
    cand = np.zeros(n)
    wins, loses = u < w, (u >= w) & (u < w + l)           # candidate right / incumbent wrong ; candidate wrong / incumbent right
    rest = u >= w + l
    agree_right = rng.random(n) < (BASE_ACC - l) / (1 - DISAGREE)
    inc[wins], cand[wins] = 0, 1
    inc[loses], cand[loses] = 1, 0
    inc[rest] = cand[rest] = agree_right[rest].astype(float)
    return inc, cand


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--out", default="reports/measured/gate_operating_characteristics.json")
    a = ap.parse_args()
    rng = np.random.default_rng(12345)
    rows = []
    for mode in ("non_inferiority", "superiority"):
        for n in (100, 200, 500, 1000):
            for d in (-0.05, -0.03, -0.01, 0.0, 0.01, 0.03, 0.05):
                cfg = GateConfig(primary="accuracy", min_n=1, draws=a.draws, require_improvement=(mode == "superiority"))
                k = 0
                for rep in range(a.reps):
                    inc, cand = paired(n, d, rng)
                    cfg.seed = rep
                    k += evaluate_gate(cand, inc, cfg, candidate_eval_sha="x", incumbent_eval_sha="x").promote
                rows.append({"mode": mode, "n": n, "true_diff": d, "promote_rate": k / a.reps, "reps": a.reps})
                print(mode, n, d, k / a.reps, flush=True)
    out = {"status": "ok", "suite": "gate_operating_characteristics", "kind": "simulation (no model is run)",
           "assumptions": {"incumbent_accuracy": BASE_ACC, "disagreement_rate": DISAGREE, "alpha": 0.05, "bootstrap_draws": a.draws},
           "rows": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
