"""When to train: new-example count, drift, or schedule, always under budgets so a flood of events cannot run up unbounded compute."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TriggerPolicy:
    min_new_examples: Optional[int] = 500
    on_drift: bool = True
    every_seconds: Optional[float] = None
    min_gap_seconds: float = 300.0            # never retrain more often than this, whatever fires


@dataclass
class Budget:
    max_train_seconds_per_day: Optional[float] = None
    max_examples_per_tenant_per_day: Optional[int] = None


@dataclass
class TriggerDecision:
    train: bool
    reasons: List[str] = field(default_factory=list)
    blocked_by: List[str] = field(default_factory=list)


def should_train(policy: TriggerPolicy, budget: Budget, *, new_examples: int, drift_fired: bool, seconds_since_last_train: Optional[float],
                 train_seconds_today: float = 0.0, examples_today_by_tenant: Optional[Dict[str, int]] = None) -> TriggerDecision:
    reasons: List[str] = []
    if policy.min_new_examples is not None and new_examples >= policy.min_new_examples:
        reasons.append(f"{new_examples} new examples (threshold {policy.min_new_examples})")
    if policy.on_drift and drift_fired:
        reasons.append("drift detector fired")
    if policy.every_seconds is not None and seconds_since_last_train is not None and seconds_since_last_train >= policy.every_seconds:
        reasons.append(f"schedule: {seconds_since_last_train:.0f}s since the last run")
    if not reasons:
        return TriggerDecision(False)
    blocked: List[str] = []
    if seconds_since_last_train is not None and seconds_since_last_train < policy.min_gap_seconds:
        blocked.append(f"last run was {seconds_since_last_train:.0f}s ago (minimum gap {policy.min_gap_seconds:.0f}s)")
    if budget.max_train_seconds_per_day is not None and train_seconds_today >= budget.max_train_seconds_per_day:
        blocked.append(f"daily training budget used ({train_seconds_today:.0f}s of {budget.max_train_seconds_per_day:.0f}s)")
    if budget.max_examples_per_tenant_per_day is not None:
        over = [t for t, n in (examples_today_by_tenant or {}).items() if n > budget.max_examples_per_tenant_per_day]
        if over:
            blocked.append(f"tenant(s) over their daily example cap: {', '.join(sorted(over))} (their extra events are not trained on)")
    return TriggerDecision(not blocked, reasons, blocked)
