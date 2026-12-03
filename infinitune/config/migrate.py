"""v1 -> v2 configuration migration. Every change is returned so nothing happens silently."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

from infinitune.config.schema import SCHEMA_VERSION

V2_ONLY_SECTIONS = ("schema_version", "objective", "splits", "fit", "privacy")


def detect_version(raw: Dict[str, Any]) -> int:
    v = raw.get("schema_version")
    if v is None:
        return 1
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ValueError(f"schema_version must be an integer, got {v!r}")


def migrate(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Return ``(v2_dict, changes)``. Idempotent on v2 input; refuses versions newer than this build."""
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a mapping")
    out = copy.deepcopy(raw)
    changes: List[str] = []
    version = detect_version(out)
    if version > SCHEMA_VERSION:
        raise ValueError(f"config schema_version {version} is newer than this InfiniTune supports ({SCHEMA_VERSION}); upgrade InfiniTune")
    if version < 1:
        raise ValueError("schema_version must be >= 1")
    if version == 1:
        out["schema_version"] = SCHEMA_VERSION
        changes.append(f"schema_version: added {SCHEMA_VERSION} (v1 files had none)")
        ev = out.get("evaluation")
        if isinstance(ev, dict) and "mode" not in ev:
            mode = "auto" if ev.get("enabled", True) else "off"
            ev["mode"] = mode
            changes.append(f"evaluation.mode: set to '{mode}' from evaluation.enabled={ev.get('enabled', True)}")
        # v1 stored the response template on the dataset-level 'target'; v2 keeps both variable names working
        pre = out.get("preprocessing")
        if isinstance(pre, dict) and "response_template" in pre and "{{ target }}" in str(pre["response_template"]):
            changes.append("preprocessing.response_template: '{{ target }}' still works (alias of '{{ label }}')")
        training = out.get("training")
        if isinstance(training, dict):
            sched = training.get("lr_scheduler")
            if isinstance(sched, dict) and sched.get("T_max") is None and "max_steps" in training:
                sched["T_max"] = training["max_steps"]
                changes.append("training.lr_scheduler.T_max: defaulted to training.max_steps (full cosine decay)")
    return out, changes


def to_legacy_dict(cfg_dump: Dict[str, Any]) -> Dict[str, Any]:
    """The dict the v1 trainer/evaluator scripts expect: v2-only sections removed."""
    out = {k: copy.deepcopy(v) for k, v in cfg_dump.items() if k not in V2_ONLY_SECTIONS}
    ev = out.get("evaluation")
    if isinstance(ev, dict):
        ev.pop("mode", None)
        ev["enabled"] = ev.get("enabled", True) and cfg_dump.get("evaluation", {}).get("mode", "auto") != "off"
    return out
