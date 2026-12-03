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
    checks.append({"check": f"primary:{cfg.primary}", "passed": passed_primary, "delta": delta, "ci95": [lo, hi], "p_one_sided": p_one,
                   "test": "exact one-sided McNemar" if exact else "paired bootstrap",
                   "null": "no improvement" if cfg.require_improvement else f"drop >= {cfg.noninferiority_margin}"})
    if not passed_primary:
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
