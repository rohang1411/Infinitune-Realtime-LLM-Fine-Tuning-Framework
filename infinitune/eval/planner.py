"""Eval framework (WP-2.0): TaskProfile -> registry -> plan.

``derive_profile`` builds a ``TaskProfile`` from the resolved config, the data inspection report and what the
backend can do. ``plan_evals`` sorts every registry metric into recommended / optional / not_applicable /
unavailable, each with a reason (and a fix for unavailable ones), proposes the primary metric and guardrails, and
sizes the evaluation. Conditions in the catalog are small expressions evaluated by a whitelisted AST walker, never
``eval``.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

from infinitune.catalog import load_catalog
from infinitune.eval.metrics import IMPLEMENTED
from infinitune.eval.stats import required_n
from infinitune.provenance import stable_hash

OUTPUT_KINDS = ("closed_label", "multi_label", "ordinal_score", "short_span", "numeric_answer", "structured_json",
                "code", "free_text", "preference_pair", "none")
GENERATIVE = frozenset(k for k in OUTPUT_KINDS if k not in ("preference_pair", "none"))
Z95 = 1.959964

FIXES = {
    "logprobs_available": "use a backend that can score label sequences (torch-peft or vLLM); some servers expose no log-probabilities",
    "has_reference": "add a reference/target column to the evaluation rows",
    "has_source_struct": "provide the structured source (for example E2E meaning representations) next to each row",
    "judge_configured": "set evaluation.judge to a judge model or endpoint (and verify it against 50 human-labeled pairs)",
    "tests_available": "provide unit tests per item",
    "sandbox_enabled": "enable the sandboxed code runner",
    "continual": "run in streaming/continual mode or configure a task sequence",
    "task_sequence_or_anchor": "configure a task sequence or an anchor evaluation set",
    "instruct_model": "use an instruct/chat model, or skip anchor regression",
    "temporal_or_domain_shift_data": "use time-ordered data or a domain sequence",
    "serving_enabled": "start the serving backend",
    "streaming": "use a serving backend with streaming",
    "promotion_enabled": "enable the promotion gate",
    "json_schema_given": "provide a JSON Schema for the outputs",
}
IMPLEMENTATION_NOTE = {
    "slot_fact_recall": "implemented by utils/e2e_facts.py and the E2E suite, not by the generic metric module",
    "prequential_accuracy": "implemented by the streaming suites (benchmarks/run.py), not the generic metric module",
    "plateau_detector": "implemented by the streaming suites, not the generic metric module",
    "forgetting_matrix": "implemented by the continual suite, not the generic metric module",
    "gate_decisions": "implemented by infinitune.eval.gate and the serving router",
    "drift_recovery": "implemented by benchmarks/drift_stream.py",
}


@dataclass
class TaskProfile:
    output_kind: str = "free_text"
    n_classes: int = 0
    imbalance: bool = False
    majority_share: float = 0.0
    min_class_n: int = 10 ** 9
    has_reference: bool = False
    has_source_struct: bool = False
    multi_turn: bool = False
    logprobs_available: bool = True
    judge_configured: bool = False
    tests_available: bool = False
    sandbox_enabled: bool = False
    continual: bool = False
    tokenizer_differs_from_baseline: bool = False
    eval_n: int = 0
    task_hint: str = ""
    single_task: bool = True
    anchor_set: bool = False
    instruct_model: bool = False
    one_vs_rest: bool = False
    serving_enabled: bool = False
    streaming: bool = False
    promotion_enabled: bool = False
    json_schema_given: bool = False
    task_sequence_or_anchor: bool = False
    temporal_or_domain_shift_data: bool = False

    def __post_init__(self) -> None:
        if self.output_kind not in OUTPUT_KINDS:
            raise ValueError(f"output_kind must be one of {OUTPUT_KINDS}")

    def signals(self) -> Dict[str, Any]:
        d = asdict(self)
        d["task_sequence_or_anchor"] = self.task_sequence_or_anchor or (not self.single_task) or self.anchor_set
        return d

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ------------------------------------------------------------------ safe expression evaluation

_CMP = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
        ast.GtE: operator.ge, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}

_ARITH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def eval_condition(expr: str, signals: Dict[str, Any]) -> bool:
    """Evaluate ``"output_kind == closed_label and imbalance"`` over ``signals``. Bare names that are not signals
    are string literals (so catalog authors need not quote ``free_text``). Only comparisons, and/or/not and lists."""
    tree = ast.parse(expr.strip(), mode="eval")

    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return not ev(n.operand)
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, right_node in zip(n.ops, n.comparators):
                right = ev(right_node)
                if type(op) not in _CMP or not _CMP[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.BinOp) and type(n.op) in _ARITH:
            l, r = ev(n.left), ev(n.right)
            if not (isinstance(l, (int, float)) and isinstance(r, (int, float))) or isinstance(l, bool) or isinstance(r, bool):
                raise ValueError(f"arithmetic on non-numbers in condition {expr!r}")
            return _ARITH[type(n.op)](l, r)
        if isinstance(n, ast.Name):
            return signals[n.id] if n.id in signals else n.id
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(e) for e in n.elts]
        raise ValueError(f"unsupported syntax in condition {expr!r}: {type(n).__name__}")

    return bool(ev(tree))


# ------------------------------------------------------------------ profile derivation

def derive_profile(config: Dict[str, Any], inspection: Optional[Dict[str, Any]] = None, *, canonical: Optional[str] = None,
                   backend: Optional[Dict[str, Any]] = None, output_kind: Optional[str] = None, **overrides: Any) -> TaskProfile:
    backend = backend or {}
    labels = (inspection or {}).get("checks", {}).get("labels", {})
    n_classes = int(labels.get("n_classes") or len(config.get("dataset", {}).get("label_map") or {}) or 0)
    counts = labels.get("counts") or {}
    majority = float(labels.get("majority_baseline") or 0.0)
    strategy = (config.get("evaluation") or {}).get("strategy", "class_match")
    ev = config.get("evaluation") or {}
    if output_kind is None:
        if canonical == "language_modeling":
            output_kind = "none"
        elif canonical in ("preference", "unpaired_preference"):
            output_kind = "preference_pair"
        elif canonical == "classification" or strategy in ("class_match", "forced_choice"):
            order = (inspection or {}).get("label_kind")
            output_kind = "ordinal_score" if order == "ordinal_score" else "closed_label"
        elif strategy == "regex_extract" and ev.get("answer_normalizer") == "numeric":
            output_kind = "numeric_answer"
        elif (config.get("testing_strategy") or {}).get("method"):
            output_kind = "free_text"
        elif strategy == "perplexity":
            output_kind = "none"
        else:
            output_kind = "free_text"
    ts = config.get("testing_strategy") or {}
    hint = ""
    method = str(ts.get("method") or "")
    if "slot" in method or "e2e" in method:
        hint = "data_to_text"
    p = TaskProfile(
        output_kind=output_kind, n_classes=n_classes, imbalance=majority > 0.6 and n_classes >= 2, majority_share=majority,
        min_class_n=min(counts.values()) if counts else 10 ** 9,
        has_reference=bool(backend.get("has_reference", output_kind in ("free_text", "short_span"))),
        has_source_struct=bool(hint == "data_to_text" or backend.get("has_source_struct")),
        multi_turn=canonical == "conversational", logprobs_available=bool(backend.get("logprobs_available", True)),
        judge_configured=bool(config.get("evaluation", {}).get("judge") or backend.get("judge_configured")),
        continual=bool(backend.get("continual", False)), eval_n=int(backend.get("eval_n") or ev.get("eval_pool_size") or 0),
        task_hint=hint, instruct_model="instruct" in str(config.get("model", {}).get("name", "")).lower() or "chat" in str(config.get("model", {}).get("name", "")).lower(),
        promotion_enabled=bool(backend.get("promotion_enabled", False)), serving_enabled=bool(backend.get("serving_enabled", False)),
    )
    for k, v in overrides.items():
        if not hasattr(p, k):
            raise KeyError(f"unknown TaskProfile field {k}")
        setattr(p, k, v)
    p.__post_init__()
    return p


# ------------------------------------------------------------------ planning

@dataclass
class MetricDecision:
    id: str
    bucket: str                    # recommended | optional | not_applicable | unavailable
    reason: str = ""
    fix: str = ""
    kind: str = ""
    cost: str = "low"
    ci: str = ""
    warn: str = ""
    implemented: bool = True


@dataclass
class EvalPlan:
    profile: TaskProfile
    mode: str
    metrics: List[MetricDecision]
    primary: Optional[str]
    primary_alternative: Optional[str]
    guardrails: List[str]
    sizing: Dict[str, Any]
    forced: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    auto_promotion_possible: bool = True

    def group(self, bucket: str) -> List[MetricDecision]:
        return [m for m in self.metrics if m.bucket == bucket]

    _active: List[str] = field(default_factory=list)

    def active(self) -> List[str]:
        """Metrics that will actually be computed under the current mode (empty when evaluation is off)."""
        return list(self._active)

    def to_dict(self) -> Dict[str, Any]:
        return {"profile": self.profile.to_dict(), "mode": self.mode, "primary": self.primary,
                "primary_alternative": self.primary_alternative, "guardrails": self.guardrails, "sizing": self.sizing,
                "forced": self.forced, "warnings": self.warnings, "auto_promotion_possible": self.auto_promotion_possible,
                "active": self._active, "plan_hash": self.plan_hash,
                "groups": {b: [asdict(m) for m in self.group(b)] for b in ("recommended", "optional", "not_applicable", "unavailable")}}

    @property
    def plan_hash(self) -> str:
        return stable_hash({"profile": self.profile.to_dict(), "primary": self.primary, "active": self._active})


def _kinds_match(metric_kinds: Sequence[str], output_kind: str) -> bool:
    ks = set(metric_kinds)
    return "all" in ks or output_kind in ks or ("all_generative" in ks and output_kind in GENERATIVE)


def classify_metric(m: Dict[str, Any], profile: TaskProfile, rules: Sequence[Dict[str, Any]], signals: Dict[str, Any]) -> MetricDecision:
    d = MetricDecision(id=m["id"], bucket="optional", kind=m["kind"], cost=m.get("cost", "low"), ci=m.get("ci", ""),
                       implemented=m["id"] in IMPLEMENTED)
    if not _kinds_match(m["output_kinds"], profile.output_kind):
        d.bucket, d.reason = "not_applicable", f"defined for {', '.join(m['output_kinds'])}, not for output kind '{profile.output_kind}'"
        return d
    for r in rules:
        ids = r["metric"] if isinstance(r["metric"], list) else [r["metric"]]
        if m["id"] in ids and eval_condition(r["when"], signals):
            d.bucket, d.reason = "not_applicable", r["reason"]
            return d
    if m.get("applicable_if") and not eval_condition(m["applicable_if"], signals):
        d.bucket, d.reason = "not_applicable", f"requires {m['applicable_if']}"
        return d
    missing = [req for req in m.get("requires", []) if not signals.get(req, False)]
    if missing:
        d.bucket = "unavailable"
        d.reason = "needs " + ", ".join(missing)
        d.fix = "; ".join(FIXES.get(x, f"provide {x}") for x in missing)
        return d
    d.bucket = m["default"]
    if m.get("recommend_if") and eval_condition(str(m["recommend_if"]), signals):
        d.bucket = "recommended"
        d.reason = f"recommended because {m['recommend_if']}"
    if m.get("warn_if") and eval_condition(str(m["warn_if"]), signals):
        d.warn = f"warning: {m['warn_if']}"
    if m.get("note") and not d.reason:
        d.reason = m["note"]
    if not d.implemented:
        d.reason = (d.reason + "; " if d.reason else "") + IMPLEMENTATION_NOTE.get(m["id"], "not implemented in this build: listed so the plan is honest about it")
    return d


def sizing_for(profile: TaskProfile, *, expected_accuracy: float = 0.85, halfwidth: Optional[float] = None) -> Dict[str, Any]:
    reg = load_catalog("eval_registry")["sizing"]
    h = halfwidth or reg["ci_target_halfwidth"]
    n_needed = required_n(expected_accuracy, h)
    out = {"target_ci_halfwidth": h, "assumed_accuracy": expected_accuracy, "n_for_target_ci": n_needed,
           "canary_n": reg["canary_n"], "full_eval": reg["full_eval"], "eval_budget_share": reg["eval_budget_share"]}
    if profile.eval_n:
        achieved = Z95 * math.sqrt(expected_accuracy * (1 - expected_accuracy) / profile.eval_n)
        out["eval_n"] = profile.eval_n
        out["achieved_ci_halfwidth"] = round(achieved, 4)
        if profile.eval_n < reg["min_n_warning"]:
            out["warning"] = f"n={profile.eval_n} is below {reg['min_n_warning']}: every number needs its CI and 'n too small' label"
        elif profile.eval_n < n_needed:
            out["note"] = f"{profile.eval_n} rows give about +/-{achieved:.1%}; {n_needed} rows reach the +/-{h:.1%} target"
    return out


def plan_evals(profile: TaskProfile, *, mode: str = "auto", select: Optional[Iterable[str]] = None, force: Optional[Iterable[str]] = None,
               primary: Optional[str] = None) -> EvalPlan:
    if mode not in ("auto", "custom", "off"):
        raise ValueError("mode must be auto, custom or off")
    reg = load_catalog("eval_registry")
    signals = profile.signals()
    decisions = [classify_metric(m, profile, reg["not_applicable_rules"], signals) for m in reg["metrics"]]
    by_id = {d.id: d for d in decisions}
    warnings: List[str] = []

    prim, alt = None, None
    for rule in reg["primary_metric_rules"]:
        if eval_condition(rule["when"], signals):
            prim, alt = rule["primary"], rule.get("alt")
            if by_id.get(prim) and by_id[prim].bucket in ("not_applicable", "unavailable"):
                warnings.append(f"proposed primary metric {prim} is {by_id[prim].bucket}: {by_id[prim].reason}")
                fallback = [r for r in reg["primary_metric_rules"] if r["primary"] != prim and eval_condition(r["when"], signals)
                            and by_id.get(r["primary"]) and by_id[r["primary"]].bucket not in ("not_applicable", "unavailable")]
                prim = fallback[0]["primary"] if fallback else "heldout_loss"
                alt = None
            break
    if prim is None:
        prim = "heldout_loss"
    if primary:
        if primary not in by_id:
            raise KeyError(f"unknown metric {primary!r}")
        prim = primary
    guard = [g for g in reg.get("guardrails_default", []) if by_id.get(g) and by_id[g].bucket == "recommended"]

    active: List[str] = []
    forced = list(force or [])
    for f in forced:
        if f not in by_id:
            raise KeyError(f"unknown metric {f!r}")
        if by_id[f].bucket != "not_applicable":
            warnings.append(f"{f} was forced but is {by_id[f].bucket}; forcing only applies to not_applicable metrics")
    if mode == "auto":
        active = [d.id for d in decisions if d.bucket == "recommended" and d.implemented]
    elif mode == "custom":
        chosen = list(select or [])
        for c in chosen:
            if c not in by_id:
                raise KeyError(f"unknown metric {c!r}")
            if by_id[c].bucket == "unavailable":
                warnings.append(f"{c} is unavailable: {by_id[c].fix}")
            elif by_id[c].bucket == "not_applicable" and c not in forced:
                warnings.append(f"{c} is not applicable ({by_id[c].reason}); force it explicitly to compute it")
            elif not by_id[c].implemented:
                warnings.append(f"{c} is not implemented in this build")
            else:
                active.append(c)
        active += [f for f in forced if by_id[f].bucket == "not_applicable" and by_id[f].implemented and f not in active]
    if mode != "off" and prim not in active and by_id[prim].implemented and by_id[prim].bucket not in ("not_applicable", "unavailable"):
        active.insert(0, prim)
    if profile.eval_n and profile.eval_n < 200:
        warnings.append(f"only {profile.eval_n} eval rows: confidence intervals will be wide")
    plan = EvalPlan(profile, mode, decisions, prim, alt, guard, sizing_for(profile), forced, warnings,
                    auto_promotion_possible=(mode != "off"))
    plan._active = active
    if mode == "off":
        plan.warnings.append("scheduled evaluation is off: auto-promotion is impossible; manual promotion still works")
    return plan


def eval_time_budget(seconds_per_eval: float, n_evals: int, train_seconds: float, share: Optional[float] = None) -> Dict[str, Any]:
    """Warn when evaluation would take more than ``share`` of wall time; suggest a smaller canary or lower cadence."""
    share = share or load_catalog("eval_registry")["sizing"]["eval_budget_share"]
    total = seconds_per_eval * n_evals
    frac = total / max(total + train_seconds, 1e-9)
    out = {"eval_seconds": total, "train_seconds": train_seconds, "eval_share": frac, "limit": share, "ok": frac <= share}
    if not out["ok"]:
        out["suggestion"] = (f"evaluation would take {frac:.0%} of wall time; evaluate a {load_catalog('eval_registry')['sizing']['canary_n']}-row canary "
                             f"per checkpoint and the full set only for promotion candidates, or halve the cadence")
    return out


# ------------------------------------------------------------------ cache and versioning

class EvalCache:
    """Never re-score an identical ``(adapter_sha, eval_set_sha, decoding_config_hash, metric_version)``."""

    def __init__(self) -> None:
        self._d: Dict[str, Any] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(adapter_sha: str, eval_set_sha: str, decoding_hash: str, metric_version: str) -> str:
        return stable_hash([adapter_sha, eval_set_sha, decoding_hash, metric_version])

    def get_or_compute(self, key: str, fn):
        if key in self._d:
            self.hits += 1
            return self._d[key]
        self.misses += 1
        self._d[key] = fn()
        return self._d[key]


class SeriesTracker:
    """A comparison series is defined by the eval set hash: changing the set starts a new series, never a silent mix."""

    def __init__(self) -> None:
        self.series: Dict[str, List[Dict[str, Any]]] = {}

    def add(self, eval_set_sha: str, label: str, value: float) -> str:
        sid = eval_set_sha[:12]
        self.series.setdefault(sid, []).append({"label": label, "value": value})
        return sid

    def comparable(self, sha_a: str, sha_b: str) -> bool:
        return sha_a == sha_b
