"""Run state machine (plan section 3): every transition is explicit, validated and becomes an event."""

from __future__ import annotations

from typing import Dict, FrozenSet

STATES = ("created", "validating", "fit_check", "probing", "queued", "running", "paused",
          "finishing", "completed", "failed", "stopped")
TERMINAL: FrozenSet[str] = frozenset({"completed"})
RESUMABLE: FrozenSet[str] = frozenset({"failed", "stopped", "paused"})

TRANSITIONS: Dict[str, FrozenSet[str]] = {
    "created": frozenset({"validating", "stopped", "failed"}),
    "validating": frozenset({"fit_check", "failed", "stopped"}),
    "fit_check": frozenset({"probing", "queued", "failed", "stopped"}),
    "probing": frozenset({"queued", "failed", "stopped"}),
    "queued": frozenset({"running", "stopped", "failed"}),
    "running": frozenset({"paused", "finishing", "failed", "stopped"}),
    "paused": frozenset({"running", "stopped", "failed"}),
    "finishing": frozenset({"completed", "failed"}),
    "failed": frozenset({"queued"}),            # resume, only when a checkpoint exists (enforced by the store)
    "stopped": frozenset({"queued"}),
    "completed": frozenset(),
}


class RunStateError(RuntimeError):
    pass


def check_transition(old: str, new: str) -> None:
    if old not in TRANSITIONS or new not in TRANSITIONS:
        raise RunStateError(f"unknown state {old!r} -> {new!r}")
    if new not in TRANSITIONS[old]:
        raise RunStateError(f"illegal transition {old} -> {new}; allowed: {sorted(TRANSITIONS[old]) or 'none (terminal)'}")
