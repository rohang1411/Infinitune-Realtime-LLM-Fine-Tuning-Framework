"""Promotion gate (WP-1.1) and the model registry's promote/rollback state.

Decision policy (declared before training, recorded in the run): the candidate is compared with the incumbent on
the SAME dev rows (identical eval-set hash) using the PRIMARY metric only. Per-example scores are paired, the test
is a one-sided paired bootstrap on the mean difference (and exact McNemar for 0/1 scores), and guardrails may not
regress by more than their tolerance. When several metrics gate, Holm correction controls the family error rate.
Every decision is explainable: it lists each check, the numbers, and why it passed or failed.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from infinitune.eval.stats import holm_correct, mcnemar_exact, paired_bootstrap_diff


@dataclass
class GateConfig:
    primary: str
    higher_is_better: bool = True
    noninferiority_margin: float = 0.0        # allowed loss in the primary metric; 0 means no regression tolerated
    require_improvement: bool = False        # True: superiority, not just non-inferiority
    refuse_only_if_worse: bool = False       # True: promote unless the candidate is PROVEN worse by more than the margin (default: promote only if proven not to be)
    alpha: float = 0.05
    min_n: int = 200
    guardrail_tolerance: Dict[str, float] = field(default_factory=dict)   # metric -> allowed regression (same units)
    draws: int = 2000
    seed: int = 0


@dataclass
class GateDecision:
    promote: bool
    reasons: List[str]
    checks: List[Dict[str, Any]]
    n: int = 0
    delta: Optional[float] = None
    ci95: Optional[List[float]] = None
    p_value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _binary(x: np.ndarray) -> bool:
    return bool(np.isin(x, (0, 1)).all())


def evaluate_gate(candidate_scores: Sequence[float], incumbent_scores: Sequence[float], cfg: GateConfig, *,
                  candidate_eval_sha: str, incumbent_eval_sha: str,
                  guardrail_values: Optional[Dict[str, Dict[str, float]]] = None) -> GateDecision:
    """``*_scores`` are per-example values of the primary metric on identical rows (1/0 for correctness).
    ``guardrail_values`` maps metric -> {"candidate": v, "incumbent": v}."""
    reasons: List[str] = []
    checks: List[Dict[str, Any]] = []
    if cfg.refuse_only_if_worse and cfg.require_improvement:
        raise ValueError("require_improvement and refuse_only_if_worse ask for opposite burdens of proof")
    a = np.asarray(incumbent_scores, dtype=float)
    b = np.asarray(candidate_scores, dtype=float)
    if candidate_eval_sha != incumbent_eval_sha:
        return GateDecision(False, ["eval sets differ (hash mismatch): scores are not comparable; re-score the incumbent on this set"],
                            [{"check": "same_eval_set", "passed": False}])
    checks.append({"check": "same_eval_set", "passed": True})
    if a.size != b.size or a.size == 0:
        return GateDecision(False, ["candidate and incumbent were not scored on the same rows"], [{"check": "paired_rows", "passed": False}], int(min(a.size, b.size)))
    n = int(a.size)
    if n < cfg.min_n:
        return GateDecision(False, [f"only {n} dev rows (< {cfg.min_n}): not enough evidence to promote"], [{"check": "min_n", "passed": False, "n": n}], n)
    checks.append({"check": "min_n", "passed": True, "n": n})
    sign = 1.0 if cfg.higher_is_better else -1.0
    a_adj, b_adj = a * sign, b * sign
    boot = paired_bootstrap_diff(a_adj, b_adj, draws=cfg.draws, seed=cfg.seed)
    delta, (lo, hi) = boot["delta"], boot["ci95"]
    # one-sided bootstrap p-value for H0: delta <= -margin (non-inferiority), or delta <= 0 (superiority)
    rng = np.random.default_rng(cfg.seed + 1)
    diff = b_adj - a_adj
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(cfg.draws)])
    null = 0.0 if cfg.require_improvement else -cfg.noninferiority_margin
    p_one = float((means <= null).mean())
    exact = _binary(a) and _binary(b) and cfg.require_improvement
    if exact:
        # exact one-sided McNemar: among discordant pairs, P(candidate wins >= observed | fair coin)
        wins, losses = (boot["b_only"], boot["a_only"]) if cfg.higher_is_better else (boot["a_only"], boot["b_only"])
        nd = wins + losses
        p_one = float(sum(math.comb(nd, k) for k in range(wins, nd + 1)) / 2 ** nd) if nd else 1.0
    passed_primary = p_one < cfg.alpha
    null_text = "no improvement" if cfg.require_improvement else f"drop >= {cfg.noninferiority_margin}"
    if cfg.refuse_only_if_worse:
        p_one = float((1 + int((means >= null).sum())) / (cfg.draws + 1))          # H0: the drop is NOT larger than the margin
        passed_primary = p_one >= cfg.alpha
        null_text = f"drop <= {cfg.noninferiority_margin} (refused only if rejected)"
    checks.append({"check": f"primary:{cfg.primary}", "passed": passed_primary, "delta": delta, "ci95": [lo, hi], "p_one_sided": p_one,
                   "test": "exact one-sided McNemar" if exact else "paired bootstrap", "null": null_text})
    if not passed_primary and cfg.refuse_only_if_worse:
        reasons.append(f"primary metric {cfg.primary}: delta {delta:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}]), proven worse by more than {cfg.noninferiority_margin} (p={p_one:.3f})")
    elif not passed_primary:
        reasons.append(f"primary metric {cfg.primary}: delta {delta:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}]), one-sided p={p_one:.3f} "
                       f"does not reject '{'no improvement' if cfg.require_improvement else 'regressed by the margin'}' at alpha={cfg.alpha}")
    guards_ok = True
    for name, tol in cfg.guardrail_tolerance.items():
        v = (guardrail_values or {}).get(name)
        if not v or v.get("candidate") is None or v.get("incumbent") is None:
            checks.append({"check": f"guardrail:{name}", "passed": False, "reason": "no value measured"})
            reasons.append(f"guardrail {name} was not measured, so it cannot be waived")
            guards_ok = False
            continue
        regress = (v["incumbent"] - v["candidate"]) if cfg.higher_is_better else (v["candidate"] - v["incumbent"])
        ok = regress <= tol
        checks.append({"check": f"guardrail:{name}", "passed": ok, "regression": regress, "tolerance": tol})
        if not ok:
            reasons.append(f"guardrail {name} regressed by {regress:.4f} (> tolerance {tol})")
            guards_ok = False
    promote = passed_primary and guards_ok
    if promote:
        reasons.append(f"primary {cfg.primary} {delta:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}]), p={p_one:.3f}; guardrails ok")
    return GateDecision(promote, reasons, checks, n, delta, [lo, hi], p_one)


# ---------------------------------------------------------------------------------------------------------------------
# Two-set gate for streaming updates (fresh window + anchor). Added beside ``evaluate_gate``; that function is unchanged.
#
#   fresh set : did the candidate learn the recent data?   non-inferior to the live version on the recent window (margin m_f)
#   anchor set: did it break what should still be true?    non-inferior to the live version on a fixed early set (margin m_a)
#
# Promote only if every ACTIVE test passes after multiplicity control. Policies: two_set (both), anchor_only (the
# older single-fixed-set design), fresh_only (an ablation). Every outcome is a StreamGateDecision with a status:
#   promoted | refused (the evidence says no, or there is too little of it) | error (the inputs were not comparable;
#   nothing was decided). An error never promotes.
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class SetScores:
    """Per-example scores of the candidate and the incumbent on ONE evaluation set, in the same row order."""
    name: str
    candidate: List[float]
    incumbent: List[float]
    candidate_eval_sha: str
    incumbent_eval_sha: str


@dataclass
class TwoSetGateConfig:
    m_f: float = 0.03                  # non-inferiority margin on the fresh set (score units, e.g. accuracy points / 100)
    m_a: float = 0.03                  # non-inferiority margin on the anchor set
    alpha: float = 0.05
    min_n_fresh: int = 500
    min_n_anchor: int = 500
    draws: int = 4000
    seed: int = 0
    multiplicity: str = "holm"         # "holm" | "none"
    refuse_only_if_worse: bool = False # True: a set blocks only when the candidate is PROVEN worse on it by more than the margin
    use_fresh: bool = True
    use_anchor: bool = True


@dataclass
class StreamGateDecision(GateDecision):
    status: str = "refused"            # promoted | refused | error
    reason_codes: List[str] = field(default_factory=list)


def promote_from_pvalues(pvalues: Dict[str, float], alpha: float, multiplicity: str = "holm"):
    """(promote, adjusted p-values by name). Every test must be below alpha after the chosen multiplicity control."""
    if multiplicity not in ("holm", "none"):
        raise ValueError(f"multiplicity must be 'holm' or 'none', got {multiplicity!r}")
    names = list(pvalues)
    raw = [float(pvalues[n]) for n in names]
    adj = holm_correct(raw) if multiplicity == "holm" and len(raw) > 1 else raw
    adjusted = dict(zip(names, adj))
    return bool(names) and all(v < alpha for v in adj), adjusted


def _noninferiority(cand: np.ndarray, inc: np.ndarray, margin: float, draws: int, seed: int, worse: bool = False) -> Dict[str, Any]:
    """One-sided paired bootstrap test of H0: mean(cand - inc) <= -margin (higher scores are better).

    The p-value is (1 + #{resampled mean <= -margin}) / (draws + 1), so it is never exactly 0. For 0/1 scores the exact
    one-sided McNemar p-value (H0: the candidate is no more likely than the incumbent to win a discordant pair) is
    computed too; it answers "better than", not "no worse than by a margin", so it is the test only when margin == 0."""
    diff = cand - inc
    n = int(diff.size)
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    step = max(1, 4_000_000 // max(n, 1))
    for lo in range(0, draws, step):
        hi = min(draws, lo + step)
        means[lo:hi] = diff[rng.integers(0, n, size=(hi - lo, n))].mean(axis=1)
    ci_lo, ci_hi = np.quantile(means, [0.025, 0.975])
    p_boot = float((1 + int((means <= -margin).sum())) / (draws + 1))
    binary = bool(np.isin(cand, (0, 1)).all() and np.isin(inc, (0, 1)).all())
    mcn = None
    wins = losses = None
    if binary:
        wins, losses = int(((inc == 0) & (cand == 1)).sum()), int(((inc == 1) & (cand == 0)).sum())
        nd = wins + losses
        mcn = float(sum(math.comb(nd, k) for k in range(wins, nd + 1)) / 2 ** nd) if nd else 1.0
    use_mcnemar = binary and margin == 0
    if worse:                                                      # H0: mean(cand - inc) >= -margin; a small p means "proven worse"
        p_worse = float((1 + int((means >= -margin).sum())) / (draws + 1))
        return {"n": n, "delta": float(diff.mean()), "ci95": [float(ci_lo), float(ci_hi)], "p_raw": p_worse, "test": "paired bootstrap", "p_bootstrap": p_worse,
                "mcnemar_p_superiority": mcn, "candidate_only_correct": wins, "incumbent_only_correct": losses}
    return {"n": n, "delta": float(diff.mean()), "ci95": [float(ci_lo), float(ci_hi)],
            "p_raw": mcn if use_mcnemar else p_boot, "test": "exact one-sided McNemar" if use_mcnemar else "paired bootstrap",
            "p_bootstrap": p_boot, "mcnemar_p_superiority": mcn, "candidate_only_correct": wins, "incumbent_only_correct": losses}


def _error(codes: List[str], reasons: List[str], checks: Optional[List[Dict[str, Any]]] = None) -> StreamGateDecision:
    return StreamGateDecision(False, reasons, checks or [{"check": c, "passed": False} for c in codes], status="error", reason_codes=codes)


def evaluate_two_set_gate(fresh: Optional[SetScores], anchor: Optional[SetScores], cfg: TwoSetGateConfig, *,
                          unavailable: Optional[Dict[str, str]] = None) -> StreamGateDecision:
    """Decide whether a candidate may replace the live version. ``unavailable`` maps a set name to a reason code
    (e.g. ``{"anchor": "anchor_not_ready"}``) for a required set that cannot be used yet; that refuses, it does not error."""
    if not (cfg.use_fresh or cfg.use_anchor):
        raise ValueError("a gate needs at least one active set")
    unavailable = dict(unavailable or {})
    active = [(name, ss, margin, min_n) for name, ss, margin, min_n, used in
              (("fresh", fresh, cfg.m_f, cfg.min_n_fresh, cfg.use_fresh), ("anchor", anchor, cfg.m_a, cfg.min_n_anchor, cfg.use_anchor)) if used]
    arrays: Dict[str, Any] = {}
    # 1. comparability: anything wrong here is an error, never a decision
    for name, ss, _, _ in active:
        if name in unavailable:
            continue
        if ss is None:
            return _error([f"missing_{name}_scores"], [f"the {name} set is required by this policy but no scores were supplied"])
        if ss.candidate_eval_sha != ss.incumbent_eval_sha:
            return _error(["hash_mismatch"], [f"{name}: eval sets differ (hash mismatch): scores are not comparable; nothing was decided"],
                          [{"check": "same_eval_set", "set": name, "passed": False}])
        a, b = np.asarray(ss.incumbent, dtype=float), np.asarray(ss.candidate, dtype=float)
        if a.size == 0 or a.size != b.size:
            return _error(["not_paired"], [f"{name}: candidate and incumbent were not scored on the same rows ({b.size} vs {a.size})"],
                          [{"check": "paired_rows", "set": name, "passed": False}])
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return _error(["bad_scores"], [f"{name}: non-finite scores; nothing was decided"], [{"check": "finite_scores", "set": name, "passed": False}])
        arrays[name] = (b, a)
    # 2. a required set that cannot be used yet
    if unavailable:
        needed = [n for n, _, _, _ in active if n in unavailable]
        if needed:
            return StreamGateDecision(False, [f"{n}: {unavailable[n]}" for n in needed], [{"check": unavailable[n], "set": n, "passed": False} for n in needed],
                                      status="refused", reason_codes=[unavailable[n] for n in needed])
    # 3. enough evidence
    short = [(name, arrays[name][0].size, min_n) for name, _, _, min_n in active if arrays[name][0].size < min_n]
    if short:
        return StreamGateDecision(False, [f"{n}: only {have} rows (< {need}): not enough evidence to promote" for n, have, need in short],
                                  [{"check": "min_n", "set": n, "passed": False, "n": have, "required": need} for n, have, need in short],
                                  n=int(min(h for _, h, _ in short)), status="refused", reason_codes=["insufficient_rows"])
    # 4. the tests
    results: Dict[str, Dict[str, Any]] = {}
    for off, (name, ss, margin, _) in zip((11, 23), active):
        b, a = arrays[name]
        r = _noninferiority(b, a, margin, cfg.draws, cfg.seed + off, worse=cfg.refuse_only_if_worse)
        r.update({"check": name, "margin": margin, "eval_sha": ss.candidate_eval_sha, "null": f"drop <= {margin}" if cfg.refuse_only_if_worse else f"drop >= {margin}"})
        results[name] = r
    promote, adjusted = promote_from_pvalues({n: r["p_raw"] for n, r in results.items()}, cfg.alpha, cfg.multiplicity)
    checks, reasons, codes = [], [], []
    for name, r in results.items():
        r["p_adjusted"] = adjusted[name]
        r["passed"] = bool(adjusted[name] >= cfg.alpha) if cfg.refuse_only_if_worse else bool(adjusted[name] < cfg.alpha)
        checks.append(r)
        lo, hi = r["ci95"]
        line = (f"{name}: delta {r['delta']:+.4f} (95% CI [{lo:+.4f}, {hi:+.4f}], n={r['n']}), one-sided p={r['p_raw']:.4f}"
                f" (adjusted {adjusted[name]:.4f}, {cfg.multiplicity}), margin {r['margin']}")
        if cfg.refuse_only_if_worse:
            reasons.append(line + (": not proven worse" if r["passed"] else ": proven worse by more than the margin"))
            if not r["passed"]:
                codes.append(f"{name}_worse")
        elif r["passed"]:
            reasons.append(line + ": non-inferior")
        else:
            reasons.append(line + f": does not reject 'worse by the margin' at alpha={cfg.alpha}")
            codes.append(f"{name}_inferior")
    if cfg.refuse_only_if_worse:
        promote = not codes
    first = results.get("fresh") or results["anchor"]
    return StreamGateDecision(promote, reasons, checks, n=int(min(r["n"] for r in results.values())), delta=first["delta"], ci95=first["ci95"],
                              p_value=float(max(adjusted.values())), status="promoted" if promote else "refused", reason_codes=["ok"] if promote else codes)


class ModelRegistry:
    """In-memory registry of adapter versions with a promoted pointer, promote/rollback and an audit trail.
    Persistence is the run store's job; this is the policy object the serving layer consults."""

    def __init__(self) -> None:
        self.versions: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []
        self.promoted: Optional[str] = None

    def register(self, version: str, *, adapter_sha: str, template_hash: str, base_model: str, metrics: Optional[Dict[str, Any]] = None,
                 adapter_path: Optional[str] = None, run_id: Optional[str] = None) -> None:
        if version in self.versions:
            raise ValueError(f"version {version} already registered")
        self.versions[version] = {"adapter_sha": adapter_sha, "template_hash": template_hash, "base_model": base_model,
                                  "metrics": metrics or {}, "registered": time.time(), "adapter_path": adapter_path, "run_id": run_id}

    def next_version(self) -> str:
        n = 1
        while f"v{n}" in self.versions:
            n += 1
        return f"v{n}"

    # ---- persistence: a registry that forgets its promoted pointer on restart would silently serve the wrong model
    def to_dict(self) -> Dict[str, Any]:
        return {"format": 1, "versions": self.versions, "history": self.history, "promoted": self.promoted}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelRegistry":
        if d.get("format") != 1:
            raise ValueError(f"unsupported registry format {d.get('format')!r}")
        r = cls()
        r.versions, r.history, r.promoted = dict(d["versions"]), list(d["history"]), d.get("promoted")
        if r.promoted is not None and r.promoted not in r.versions:
            raise ValueError(f"registry points at {r.promoted!r}, which is not a registered version (file damaged?)")
        return r

    def save(self, path: "os.PathLike[str] | str") -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        os.replace(tmp, p)                                   # atomic: readers see the old or the new file, never half of one

    @classmethod
    def load(cls, path: "os.PathLike[str] | str") -> "ModelRegistry":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8"))) if p.is_file() else cls()

    def promote(self, version: str, decision: Optional[GateDecision], *, manual: bool = False, actor: str = "gate") -> None:
        if version not in self.versions:
            raise KeyError(version)
        if not manual and (decision is None or not decision.promote):
            raise PermissionError(f"gate refused promotion of {version}: " + ("; ".join(decision.reasons) if decision else "no decision"))
        prev = self.promoted
        if prev:
            cur, new = self.versions[prev], self.versions[version]
            if cur["base_model"] != new["base_model"] or cur["template_hash"] != new["template_hash"]:
                raise PermissionError("incompatible adapter: base model or template differs from the promoted version")
        self.promoted = version
        self.history.append({"ts": time.time(), "action": "promote", "version": version, "previous": prev, "manual": manual, "actor": actor,
                             "decision": decision.to_dict() if decision else None})

    def rollback(self, reason: str = "") -> str:
        """Return to the previously promoted version. Pure pointer swap: no I/O, so it is as fast as a dict write."""
        for ev in reversed(self.history):
            if ev["action"] == "promote" and ev["version"] == self.promoted and ev["previous"]:
                prev = ev["previous"]
                self.history.append({"ts": time.time(), "action": "rollback", "version": prev, "previous": self.promoted, "reason": reason})
                self.promoted = prev
                return prev
        raise RuntimeError("nothing to roll back to")
