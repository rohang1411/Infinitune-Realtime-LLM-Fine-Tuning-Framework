"""The gate controller: runs inside the trainer at an optimizer-step boundary, never inside gradient accumulation.

Every ``every_k_steps`` it takes a CPU snapshot of the training adapter, loads it (and each policy's live version) into a
SEPARATE evaluation model, scores them on exactly the same rows, lets each policy decide, and hands back at most one
approved version to publish. The training model is only read. A refusal never stops training.

Policies (several may run on the same candidates; at most one publishes, the rest are "shadow" policies):
    publish_all   promote every candidate (today's behaviour)
    anchor_only   non-inferior on the fixed early anchor set only
    two_set       non-inferior on the fresh window AND on the anchor set (Holm)
    fresh_only    non-inferior on the fresh window only (an ablation)
    schedule      no evidence at all: promote the first candidate at step >= first_at, then one every ``every`` steps (0 = never again).
                  ``every: 0`` is a FROZEN model; ``every`` = one stream year is a scheduled yearly update. Baselines for a continual-learning claim.

Every decision, per-example score and set hash is written under ``out_dir`` so any gate setting can be re-decided offline.
"""

from __future__ import annotations

import difflib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from infinitune.eval.gate import ModelRegistry, SetScores, StreamGateDecision, TwoSetGateConfig, evaluate_two_set_gate
from infinitune.streaming import pools as P
from infinitune.streaming import scoring as S

POLICY_TYPES = ("two_set", "anchor_only", "fresh_only", "publish_all", "schedule")


class GateConfigError(ValueError):
    pass


class GateAbort(RuntimeError):
    """``on_gate_error: abort`` and the gate failed."""


class LeakError(RuntimeError):
    """A held-out row reached training and ``on_leak: error``."""


def _suggest(key: str, allowed: Sequence[str]) -> str:
    near = difflib.get_close_matches(key, list(allowed), n=1)
    return f" (did you mean {near[0]!r}?)" if near else ""


@dataclass
class PolicySpec:
    name: str
    type: str
    publish: bool = False
    m_f: float = 0.03
    m_a: float = 0.03
    anchor: str = "fixed"            # "fixed": the early anchor set; "lagged": a moving window of the recent past, just before the fresh window (pools.lagged_window)
    first_at: int = 0                # schedule policies only: first step at which a candidate may be promoted
    every: int = 0                   # schedule policies only: promote again after this many steps (0 = never again)
    refuse_only_if_worse: bool = False   # two_set / anchor_only / fresh_only: block only a candidate PROVEN worse by more than the margin

    def two_set_config(self, s: "GateSettings") -> TwoSetGateConfig:
        return TwoSetGateConfig(m_f=self.m_f, m_a=self.m_a, alpha=s.alpha, min_n_fresh=s.n_fresh, min_n_anchor=s.n_anchor, draws=s.draws, seed=s.seed,
                                multiplicity=s.multiplicity, refuse_only_if_worse=self.refuse_only_if_worse, use_fresh=self.type in ("two_set", "fresh_only"), use_anchor=self.type in ("two_set", "anchor_only"))


@dataclass
class GateSettings:
    enabled: bool = False
    record_only: bool = False
    every_k_steps: int = 100
    time_field: str = "date"
    eval_sets_dir: str = ""
    scorer: str = S.SCORER_ID
    n_fresh: int = 500
    n_fresh_max: int = 800
    n_anchor: int = 500
    window_days: int = 365
    max_window_days: int = 540
    alpha: float = 0.05
    draws: int = 4000
    seed: int = 0
    multiplicity: str = "holm"
    max_staleness_steps: int = 600
    on_leak: str = "error"
    on_gate_error: str = "hold"
    max_consecutive_errors: int = 3
    batch_size: int = 32
    record_lags: int = 3
    lagged_width_days: int = 365         # width of the moving "recent past" window used by policies with anchor: lagged
    save_run_state: bool = True          # write run_state.pt at every gate check so a disconnected run can resume
    resume: bool = False                 # continue from out_dir/run_state.pt when it exists
    monitor: Dict[str, Any] = field(default_factory=lambda: {"enabled": True, "horizon_days": 183})
    policies: List[PolicySpec] = field(default_factory=list)
    out_dir: str = ""


_TOP = {f for f in GateSettings.__dataclass_fields__}


def parse_gate_config(raw: Optional[Dict[str, Any]], *, default_out_dir: str = "") -> GateSettings:
    """Validate the ``gate:`` section. Absent or ``enabled: false`` yields a disabled settings object and is never an error."""
    if not raw:
        return GateSettings()
    if not isinstance(raw, dict):
        raise GateConfigError("gate must be a mapping")
    for k in raw:
        if k not in _TOP:
            raise GateConfigError(f"unknown gate setting {k!r}{_suggest(k, sorted(_TOP))}")
    data = dict(raw)
    pol_raw = data.pop("policies", None) or []
    mon = {"enabled": True, "horizon_days": 183}
    for k, v in (data.pop("monitor", None) or {}).items():
        if k not in mon:
            raise GateConfigError(f"unknown gate.monitor setting {k!r}{_suggest(k, list(mon))}")
        mon[k] = v
    s = GateSettings(**data)
    s.monitor = mon
    pol_fields = {f for f in PolicySpec.__dataclass_fields__} | {"m"}
    for p in pol_raw:
        for k in p:
            if k not in pol_fields:
                raise GateConfigError(f"unknown policy setting {k!r}{_suggest(k, sorted(pol_fields))}")
        p = dict(p)
        m = p.pop("m", None)
        if m is not None:
            p.setdefault("m_f" if p.get("type") == "fresh_only" else "m_a", m)
        if p.get("type") not in POLICY_TYPES:
            raise GateConfigError(f"policy type must be one of {POLICY_TYPES}, got {p.get('type')!r}")
        if p.get("anchor", "fixed") not in ("fixed", "lagged"):
            raise GateConfigError(f"policy {p.get('name')}: anchor must be 'fixed' or 'lagged', got {p.get('anchor')!r}")
        s.policies.append(PolicySpec(**p))
    s.out_dir = s.out_dir or default_out_dir
    if not s.enabled:
        return s
    problems: List[str] = []
    if s.every_k_steps < 1:
        problems.append("every_k_steps must be >= 1")
    if not (0 < s.alpha < 1):
        problems.append("alpha must be in (0, 1)")
    if s.multiplicity not in ("holm", "none"):
        problems.append("multiplicity must be 'holm' or 'none'")
    if s.on_leak not in ("error", "count"):
        problems.append("on_leak must be 'error' or 'count'")
    if s.on_gate_error not in ("hold", "abort"):
        problems.append("on_gate_error must be 'hold' or 'abort'")
    if s.scorer != S.SCORER_ID:
        problems.append(f"unknown scorer {s.scorer!r}")
    if min(s.n_fresh, s.n_anchor, s.draws) < 1 or s.n_fresh_max < s.n_fresh:
        problems.append("n_fresh, n_anchor and draws must be >= 1 and n_fresh_max >= n_fresh")
    if not s.eval_sets_dir:
        problems.append("eval_sets_dir is required when the gate is enabled")
    if not s.policies and not s.record_only:
        problems.append("at least one policy is required")
    names = [p.name for p in s.policies]
    if len(set(names)) != len(names):
        problems.append("policy names must be unique")
    if sum(p.publish for p in s.policies) > 1:
        problems.append("at most one policy may publish")
    if not s.record_only and s.policies and not any(p.publish for p in s.policies):
        problems.append("no policy has publish: true, so nothing would ever be sent to the server")
    if s.lagged_width_days < 1:
        problems.append("lagged_width_days must be >= 1")
    for p in s.policies:
        if p.anchor == "lagged" and p.type not in ("two_set", "anchor_only"):
            problems.append(f"policy {p.name}: anchor: lagged only applies to two_set and anchor_only policies")
        if p.m_f < 0 or p.m_a < 0:
            problems.append(f"policy {p.name}: margins must be >= 0")
        if p.type == "schedule" and (p.first_at < 1 or p.every < 0):
            problems.append(f"policy {p.name}: a schedule policy needs first_at >= 1 and every >= 0")
        if p.refuse_only_if_worse and p.type not in ("two_set", "anchor_only", "fresh_only"):
            problems.append(f"policy {p.name}: refuse_only_if_worse only applies to two_set, anchor_only and fresh_only policies")
        if p.type != "schedule" and (p.first_at or p.every):
            problems.append(f"policy {p.name}: first_at and every only apply to schedule policies")
    if problems:
        raise GateConfigError("; ".join(problems))
    return s


@dataclass
class PublishRequest:
    version: str
    state: Dict[str, torch.Tensor]
    gate_block: Dict[str, Any]


@dataclass
class CheckOutcome:
    step: int
    version: str
    wall_s: float = 0.0
    decisions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    publish: Optional[PublishRequest] = None
    error: Optional[str] = None
    served: Dict[str, str] = field(default_factory=dict)


def _pack(r: S.ScoreResult) -> Dict[str, Any]:
    return {"labels": r.labels, "pred": r.pred, "true": r.true, "logp": r.logp, "set_sha": r.set_sha}


def _unpack(d: Dict[str, Any]) -> S.ScoreResult:
    return S.ScoreResult(list(d["labels"]), d["pred"], d["true"], d["logp"], set_sha=d["set_sha"])


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


class GateController:
    def __init__(self, settings: GateSettings, spec: S.ScorerSpec, tokenizer, eval_model: S.EvalModel, *, fresh_rows: Sequence[Dict[str, Any]],
                 anchor_rows: Sequence[Dict[str, Any]], monitor_rows: Sequence[Dict[str, Any]], base_model: str, template_hash: str,
                 out_dir: Optional[str] = None, log=print) -> None:
        self.s, self.spec, self.tok, self.ev = settings, spec, tokenizer, eval_model
        self.fresh_rows, self.anchor_rows, self.monitor_rows = list(fresh_rows), list(anchor_rows), list(monitor_rows)
        self.base_model, self.template_hash, self.log = base_model, template_hash, log
        self.out = Path(out_dir or settings.out_dir or "gate_out")
        (self.out / "scores").mkdir(parents=True, exist_ok=True)
        heldout = {r["id"] for rows in (self.fresh_rows, self.anchor_rows, self.monitor_rows) for r in rows}
        self.leak_guard = P.LeakGuard(heldout)
        self.clock: Optional[date] = None
        self.consumed = 0
        self.states: Dict[str, Dict[str, torch.Tensor]] = {}
        self.registries: Dict[str, ModelRegistry] = {p.name: ModelRegistry() for p in settings.policies}
        self.live: Dict[str, str] = {}
        self.last_promotion_step: Dict[str, int] = {}
        self.anchor_cache: Dict[Tuple[str, str], S.ScoreResult] = {}
        self.lag_versions: List[str] = []
        self.consecutive_errors = 0
        self.unhealthy = False
        self.gate_time_total = 0.0
        self.n_checks = 0
        self.anchor_sha = S.set_sha(self.anchor_rows, spec, tokenizer) if self.anchor_rows else None
        self._loaded: Optional[str] = None

    # ------------------------------------------------------------------ stream bookkeeping
    def observe(self, record: Dict[str, Any]) -> None:
        """Called for every record the trainer consumes: leak guard, stream clock, position."""
        rid = record.get("id") or P.record_id(record["input"])
        if self.leak_guard.is_leak(rid, is_id=True) and self.s.on_leak == "error":
            raise LeakError(f"held-out row {rid[:12]} reached training; the run is stopped (gate.on_leak: error)")
        raw = record.get(self.s.time_field)
        if raw is None:
            raise GateConfigError(f"record has no {self.s.time_field!r} field; the gate needs a stream clock")
        d = P.parse_date(raw)
        self.clock = d if self.clock is None or d > self.clock else self.clock
        self.consumed += 1

    def due(self, step: int) -> bool:
        return step > 0 and step % self.s.every_k_steps == 0

    # ------------------------------------------------------------------ versions and scoring
    def start(self, initial_state: Dict[str, torch.Tensor], step: int = 0) -> None:
        """Register the untrained adapter (LoRA B = 0, equal to the base model) as every policy's first live version."""
        v = f"step_{step}"
        self.states[v] = initial_state
        for p in self.s.policies:
            reg = self.registries[p.name]
            reg.register(v, adapter_sha=S.adapter_digest(initial_state), template_hash=self.template_hash, base_model=self.base_model, metrics={"initial": True})
            reg.promote(v, None, manual=True, actor="init")
            self.live[p.name] = v
            self.last_promotion_step[p.name] = step

    def _load(self, version: str) -> None:
        if self._loaded != version:
            self.ev.load_adapter(self.states[version])
            self._loaded = version

    def _score(self, version: str, set_name: str, rows: Sequence[Dict[str, Any]], cache: Dict[Tuple[str, str], S.ScoreResult]) -> S.ScoreResult:
        key = (version, set_name)
        if key in cache:
            return cache[key]
        if set_name == "anchor":
            sha = self.anchor_sha
            if (version, sha) in self.anchor_cache:
                cache[key] = self.anchor_cache[(version, sha)]
                return cache[key]
        self._load(version)
        res = self.ev.score(rows, batch_size=self.s.batch_size)
        cache[key] = res
        if set_name == "anchor":
            self.anchor_cache[(version, self.anchor_sha)] = res
        return res

    # ------------------------------------------------------------------ the check
    def check(self, step: int, state: Dict[str, torch.Tensor]) -> CheckOutcome:
        t0 = time.perf_counter()
        version = f"step_{step}"
        out = CheckOutcome(step, version)
        try:
            self._check(step, version, state, out)
            self.consecutive_errors = 0
        except GateAbort:
            raise
        except Exception as exc:                                    # recorded as an error decision; never published, never silent
            out.error = f"{type(exc).__name__}: {exc}"
            out.publish = None
            self.consecutive_errors += 1
            self.log(f"[GATE] check at step {step} failed: {out.error}")
            if self.consecutive_errors >= self.s.max_consecutive_errors:
                self.unhealthy = True
                self.log(f"[GATE] {self.consecutive_errors} consecutive failures: the gate is unhealthy; the last approved version stays live")
            err_decision = StreamGateDecision(False, [out.error], [{"check": "gate_error", "passed": False}], status="error", reason_codes=["gate_error"])
            for p in self.s.policies:
                out.decisions[p.name] = err_decision.to_dict()
                self._append("gate_decisions.jsonl", {"step": step, "version": version, "policy": p.name, "live": self.live.get(p.name), **err_decision.to_dict()})
            self._loaded = None
            if self.s.on_gate_error == "abort":
                raise GateAbort(out.error) from exc
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        out.wall_s = time.perf_counter() - t0
        self.gate_time_total += out.wall_s
        self.n_checks += 1
        self._append("checks.jsonl", {"step": step, "version": version, "clock": self.clock.isoformat() if self.clock else None, "records_consumed": self.consumed,
                                      "wall_s": out.wall_s, "error": out.error, "served": out.served, "unhealthy": self.unhealthy})
        return out

    def _check(self, step: int, version: str, state: Dict[str, torch.Tensor], out: CheckOutcome) -> None:
        if self.clock is None:
            raise GateConfigError("no records consumed yet; the stream clock is unset")
        digest = S.adapter_digest(state)
        self.states[version] = state
        record_only = self.s.record_only
        uses_fresh = record_only or any(p.type in ("two_set", "fresh_only") for p in self.s.policies)
        uses_anchor = record_only or any(p.type in ("two_set", "anchor_only") and p.anchor == "fixed" for p in self.s.policies)
        uses_lagged = (not record_only) and any(p.type in ("two_set", "anchor_only") and p.anchor == "lagged" for p in self.s.policies)
        fresh_rows, finfo = P.fresh_window(self.fresh_rows, self.clock, window_days=self.s.window_days, max_window_days=self.s.max_window_days,
                                           n_fresh=self.s.n_fresh, n_fresh_max=self.s.n_fresh_max) if uses_fresh else ([], {})
        anchor_ok = bool(self.anchor_rows) and (record_only or P.anchor_usable(self.anchor_rows, self.clock))
        lagged_rows, linfo = (P.lagged_window(self.fresh_rows, self.clock, fresh_window_days=int(finfo.get("window_days", self.s.window_days)), width_days=self.s.lagged_width_days,
                                              n=self.s.n_anchor, n_max=self.s.n_fresh_max) if uses_lagged and finfo else ([], {}))
        mon_rows, minfo = P.monitor_window(self.monitor_rows, self.clock, int(self.s.monitor.get("horizon_days", 183))) if self.s.monitor.get("enabled", True) else ([], {})
        sets: Dict[str, Sequence[Dict[str, Any]]] = {}
        if fresh_rows:
            sets["fresh"] = fresh_rows
        if uses_anchor and anchor_ok:
            sets["anchor"] = self.anchor_rows
        if lagged_rows and linfo.get("sufficient"):
            sets["lagged"] = lagged_rows
        if mon_rows:
            sets["monitor"] = mon_rows
        refs = list(self.lag_versions[-self.s.record_lags:]) if record_only else []
        live_versions = sorted({self.live[p.name] for p in self.s.policies})
        cache: Dict[Tuple[str, str], S.ScoreResult] = {}
        for v in [version] + live_versions + refs:                  # the candidate first, then every distinct incumbent, on the SAME rows
            for name, rows in sets.items():
                self._score(v, name, rows, cache)
        scores_npz: Dict[str, np.ndarray] = {}
        for (v, name), r in cache.items():
            scores_npz[f"{v}|{name}|pred"] = r.pred.astype(np.int16)
            scores_npz[f"{v}|{name}|true"] = r.true.astype(np.int16)
        for name, rows in sets.items():
            scores_npz[f"ids|{name}"] = np.array([r["id"] for r in rows])
        np.savez_compressed(self.out / "scores" / f"check_{step:07d}.npz", **scores_npz)
        set_shas = {name: cache[(version, name)].set_sha for name in sets}
        info = {"fresh_window": finfo, "monitor_window": minfo, "anchor_usable": anchor_ok, "set_shas": set_shas, **({"lagged_window": linfo} if uses_lagged else {})}
        cand = {name: cache[(version, name)] for name in sets}
        out.served = {}
        if record_only:
            self._append("gate_decisions.jsonl", {"step": step, "version": version, "policy": "record_only", "refs": refs, "info": info,
                                                  "candidate": {n: r.summary() for n, r in cand.items()}})
            self.lag_versions.append(version)
            self._prune()
            return
        publish: Optional[PublishRequest] = None
        for p in self.s.policies:
            live_v = self.live[p.name]
            decision = self._decide(p, step, version, live_v, cache, sets, anchor_ok)
            reg = self.registries[p.name]
            reg.register(version, adapter_sha=digest, template_hash=self.template_hash, base_model=self.base_model,
                         metrics={n: r.accuracy for n, r in cand.items()} | {"decision": decision.status})
            promoted = False
            if decision.promote:
                reg.promote(version, decision)
                self.live[p.name], self.last_promotion_step[p.name], promoted = version, step, True
                if p.publish:
                    publish = PublishRequest(version, state, self._gate_block(p, version, step, decision, set_shas))
            stale_steps = step - self.last_promotion_step[p.name]
            alert = "stale" if stale_steps > self.s.max_staleness_steps else None
            if alert:
                self.log(f"[GATE] ALERT policy {p.name}: no promotion for {stale_steps} steps (limit {self.s.max_staleness_steps}); live={self.live[p.name]}")
            served_v = self.live[p.name]
            out.served[p.name] = served_v
            rec = {"step": step, "version": version, "policy": p.name, "live_before": live_v, "promoted": promoted, "served_after": served_v,
                   "steps_since_promotion": stale_steps, "alert": alert, "info": info, **decision.to_dict(),
                   "candidate": {n: r.summary() for n, r in cand.items()},
                   "incumbent": {n: cache[(live_v, n)].summary() for n in sets if (live_v, n) in cache},
                   "served_monitor": cache[(served_v, "monitor")].summary() if (served_v, "monitor") in cache else None}
            out.decisions[p.name] = rec
            self._append("gate_decisions.jsonl", rec)
            _atomic_json(self.out / f"registry_{p.name}.json", reg.to_dict())
        out.publish = publish
        self._prune()

    def _decide(self, p: PolicySpec, step: int, version: str, live_v: str, cache: Dict[Tuple[str, str], S.ScoreResult],
                sets: Dict[str, Sequence[Dict[str, Any]]], anchor_ok: bool) -> StreamGateDecision:
        if p.type == "publish_all":
            return StreamGateDecision(True, ["publish_all policy: every candidate is promoted"], [{"check": "publish_all", "passed": True}], status="promoted", reason_codes=["publish_all"])
        if p.type == "schedule":
            never_promoted = self.last_promotion_step[p.name] == 0 and live_v == "step_0"
            due = step >= p.first_at and (never_promoted or (p.every > 0 and step - self.last_promotion_step[p.name] >= p.every))
            code = "schedule_due" if due else "schedule_not_due"
            return StreamGateDecision(due, [f"schedule policy (first_at={p.first_at}, every={p.every}): {'due' if due else 'not due'} at step {step}"],
                                      [{"check": "schedule", "passed": due}], status="promoted" if due else "refused", reason_codes=[code])
        cfg = p.two_set_config(self.s)
        unavailable: Dict[str, str] = {}
        fresh = anchor = None
        if cfg.use_fresh:
            if "fresh" in sets:
                c, i = cache[(version, "fresh")], cache[(live_v, "fresh")]
                fresh = SetScores("fresh", list(c.correct), list(i.correct), c.set_sha, i.set_sha)
            else:
                unavailable["fresh"] = "insufficient_rows"
        if cfg.use_anchor:
            src = "lagged" if p.anchor == "lagged" else "anchor"
            if src in sets and (anchor_ok or src == "lagged"):
                c, i = cache[(version, src)], cache[(live_v, src)]
                anchor = SetScores("anchor", list(c.correct), list(i.correct), c.set_sha, i.set_sha)           # the gate's check is named "anchor" whichever set plays that part
            else:
                unavailable["anchor"] = "anchor_not_ready"
        return evaluate_two_set_gate(fresh, anchor, cfg, unavailable=unavailable)

    def _gate_block(self, p: PolicySpec, version: str, step: int, decision: StreamGateDecision, set_shas: Dict[str, str]) -> Dict[str, Any]:
        deltas = {c["check"]: round(c["delta"], 6) for c in decision.checks if "delta" in c}
        reg_entry = json.dumps(self.registries[p.name].versions[version], sort_keys=True, default=str).encode("utf-8")
        import hashlib
        return {"version": version, "decision_id": f"{p.name}:{step}", "policy": p.name, "approved": True, "scorer": self.spec.scorer,
                "registry_sha": hashlib.sha256(reg_entry).hexdigest(), "eval_sets": {k: v for k, v in set_shas.items() if k in ("fresh", "anchor", "lagged")},
                "deltas": deltas, "alpha": self.s.alpha, "margins": {"fresh": p.m_f, "anchor": p.m_a}}

    def _prune(self) -> None:
        keep = set(self.live.values()) | set(self.lag_versions[-self.s.record_lags:])
        for v in list(self.states):
            if v not in keep:
                self.states.pop(v)
        self._loaded = self._loaded if self._loaded in self.states else None

    def _append(self, name: str, row: Dict[str, Any]) -> None:
        with (self.out / name).open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, default=str, sort_keys=True) + "\n")
            fh.flush()

    def truncate_logs_after(self, step: int) -> None:
        """On resume: drop log lines written after the saved boundary, so the replayed steps are not recorded twice."""
        for name in ("gate_decisions.jsonl", "checks.jsonl"):
            path = self.out / name
            if not path.is_file():
                continue
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            kept = []
            for i, ln in enumerate(lines):
                try:
                    row = json.loads(ln)
                except ValueError:
                    if i == len(lines) - 1:      # the unfinished last line of a copy taken while the run was writing it: it is past the saved boundary anyway
                        continue
                    raise ValueError(f"{path}: line {i + 1} is damaged and is not the last line; this progress copy cannot be resumed")
                if row.get("step", 0) <= step:
                    kept.append(ln)
            path.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
        for f in (self.out / "scores").glob("check_*.npz"):
            if int(f.stem.split("_")[1]) > step:
                f.unlink()

    def summary(self) -> Dict[str, Any]:
        return {"checks": self.n_checks, "gate_time_total_s": self.gate_time_total, "consecutive_errors": self.consecutive_errors, "unhealthy": self.unhealthy,
                "live": dict(self.live), "records_consumed": self.consumed, "leaks": len(self.leak_guard.leaks), "leak_checks": self.leak_guard.checked,
                "policies": [asdict(p) for p in self.s.policies]}

    # ------------------------------------------------------------------ resume
    def state_dict(self) -> Dict[str, Any]:
        return {"registries": {k: v.to_dict() for k, v in self.registries.items()}, "live": dict(self.live), "last_promotion_step": dict(self.last_promotion_step),
                "states": dict(self.states), "clock": self.clock.isoformat() if self.clock else None, "consumed": self.consumed,
                "consecutive_errors": self.consecutive_errors, "unhealthy": self.unhealthy, "gate_time_total": self.gate_time_total, "n_checks": self.n_checks,
                "anchor_cache": {k: _pack(v) for k, v in self.anchor_cache.items()}, "lag_versions": list(self.lag_versions),
                "leaks": list(self.leak_guard.leaks), "leak_checked": self.leak_guard.checked}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.registries = {k: ModelRegistry.from_dict(v) for k, v in d["registries"].items()}
        self.live, self.last_promotion_step, self.states = dict(d["live"]), dict(d["last_promotion_step"]), dict(d["states"])
        self.clock = P.parse_date(d["clock"]) if d["clock"] else None
        self.consumed, self.consecutive_errors, self.unhealthy = d["consumed"], d["consecutive_errors"], d["unhealthy"]
        self.gate_time_total, self.n_checks = d["gate_time_total"], d["n_checks"]
        self.anchor_cache = {tuple(k): _unpack(v) for k, v in d["anchor_cache"].items()}
        self.lag_versions = list(d["lag_versions"])
        self.leak_guard.leaks, self.leak_guard.checked = list(d["leaks"]), d["leak_checked"]
        self._loaded = None
