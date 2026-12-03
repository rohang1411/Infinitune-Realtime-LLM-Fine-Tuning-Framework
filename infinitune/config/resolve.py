"""Layered configuration resolution with per-field source tracking (WP-1.4).

Layers, lowest to highest precedence::

    defaults -> template -> file -> overlay(s) -> auto-profile -> overrides (CLI/UI)

``resolve()`` returns the validated ``ConfigV2``, the plain dict, a ``sources`` map (dotted path -> layer name),
the migration changes and the cross-field warnings. ``explain()`` renders it for humans.
"""

from __future__ import annotations

import copy
import difflib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml
from pydantic import ValidationError

from infinitune.config.migrate import migrate, to_legacy_dict
from infinitune.config.schema import ConfigV2, field_meta
from infinitune.provenance import stable_hash

LAYERS = ("defaults", "template", "file", "overlay", "auto-profile", "override")


class ConfigError(ValueError):
    def __init__(self, issues: List[Dict[str, str]]):
        self.issues = issues
        super().__init__("; ".join(f"{i['path'] or '<root>'}: {i['message']}" + (f" (did you mean '{i['suggestion']}'?)" if i.get("suggestion") else "") for i in issues))


@dataclass
class Resolved:
    config: ConfigV2
    data: Dict[str, Any]
    sources: Dict[str, str]
    changes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def config_hash(self) -> str:
        return stable_hash(self.data)

    def legacy(self) -> Dict[str, Any]:
        return to_legacy_dict(self.data)


def deep_merge(base: Dict[str, Any], top: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in top.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _leaves(d: Any, prefix: str = "") -> Iterable[str]:
    if isinstance(d, dict) and d:
        for k, v in d.items():
            yield from _leaves(v, f"{prefix}.{k}" if prefix else str(k))
    else:
        yield prefix


def load_yaml(path: os.PathLike) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"configuration file not found: {p}")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError([{"path": str(p), "message": f"invalid YAML: {exc}", "suggestion": ""}]) from exc
    if not isinstance(data, dict):
        raise ConfigError([{"path": str(p), "message": "top level must be a mapping", "suggestion": ""}])
    return data


def parse_override(text: str) -> Tuple[str, Any]:
    """``training.learning_rate=2e-4`` -> ('training.learning_rate', 0.0002); values are YAML scalars."""
    if "=" not in text:
        raise ConfigError([{"path": text, "message": "override must look like section.field=value", "suggestion": ""}])
    key, raw = text.split("=", 1)
    return key.strip(), yaml.safe_load(raw)


def _set_path(d: Dict[str, Any], dotted: str, value: Any) -> None:
    cur = d
    parts = dotted.split(".")
    for p in parts[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def _model_at(path: Tuple[Any, ...]):
    model: Any = ConfigV2
    for part in path:
        if isinstance(part, int):
            continue
        fields = getattr(model, "model_fields", None)
        if not fields or part not in fields:
            return None
        model = fields[part].annotation
        args = getattr(model, "__args__", None)
        if args:
            model = next((a for a in args if hasattr(a, "model_fields")), model)
    return model if hasattr(model, "model_fields") else None


def _issues(exc: ValidationError) -> List[Dict[str, str]]:
    issues = []
    for e in exc.errors():
        loc = tuple(e["loc"])
        path = ".".join(str(x) for x in loc)
        sugg = ""
        if e["type"] == "extra_forbidden" and loc:
            model = _model_at(loc[:-1])
            if model is not None:
                close = difflib.get_close_matches(str(loc[-1]), list(model.model_fields), n=1, cutoff=0.6)
                sugg = close[0] if close else ""
            msg = "unknown field"
        else:
            msg = e["msg"]
        issues.append({"path": path, "message": msg, "suggestion": sugg})
    return issues


def resolve(file: Optional[os.PathLike] = None, *, raw: Optional[Dict[str, Any]] = None, template: Optional[Dict[str, Any]] = None,
            overlays: Iterable[os.PathLike | Dict[str, Any]] = (), auto_profile: Optional[Dict[str, Any]] = None,
            overrides: Iterable[str | Tuple[str, Any]] = ()) -> Resolved:
    base = load_yaml(file) if file is not None else (raw or {})
    changes: List[str] = []
    layers: List[Tuple[str, Dict[str, Any]]] = []
    if template:
        t, c = migrate(template)
        layers.append(("template", t)); changes += [f"template: {x}" for x in c]
    f, c = migrate(base)
    layers.append(("file", f)); changes += c
    for ov in overlays:
        d = load_yaml(ov) if not isinstance(ov, dict) else ov
        layers.append(("overlay", {k: v for k, v in d.items() if k != "schema_version"}))
    if auto_profile:
        layers.append(("auto-profile", auto_profile))
    ov_dict: Dict[str, Any] = {}
    for o in overrides:
        k, v = parse_override(o) if isinstance(o, str) else o
        _set_path(ov_dict, k, v)
    if ov_dict:
        layers.append(("override", ov_dict))

    merged: Dict[str, Any] = {}
    sources: Dict[str, str] = {}
    for name, d in layers:
        merged = deep_merge(merged, d)
        for leaf in _leaves(d):
            if leaf:
                sources[leaf] = name
    try:
        cfg = ConfigV2.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(_issues(exc)) from exc
    data = cfg.model_dump(mode="json")
    for leaf in _leaves(data):
        sources.setdefault(leaf, "defaults")
    return Resolved(cfg, data, sources, changes, cfg.warnings())


def explain(resolved: Resolved, *, only: Optional[str] = None) -> List[Dict[str, Any]]:
    """One row per leaf: value, source layer, help text, live flag. ``only`` filters by dotted prefix."""
    rows = []
    for path in _leaves(resolved.data):
        if only and not path.startswith(only):
            continue
        cur: Any = resolved.data
        for part in path.split("."):
            cur = cur[part] if isinstance(cur, dict) and part in cur else None
        try:
            meta = field_meta(path)
        except KeyError:
            meta = {}
        rows.append({"path": path, "value": cur, "source": resolved.sources.get(path, "defaults"),
                     "help": meta.get("help", ""), "live": bool(meta.get("live")), "advanced": bool(meta.get("advanced"))})
    return rows


def diff_against(resolved: Resolved, other: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    """Fields whose value differs from ``other`` (e.g. a template): path -> (other_value, this_value)."""
    out = {}
    paths = set(_leaves(resolved.data)) | set(_leaves(other))
    for p in sorted(paths):
        a = b = None
        ca, cb = resolved.data, other
        for part in p.split("."):
            ca = ca.get(part) if isinstance(ca, dict) else None
            cb = cb.get(part) if isinstance(cb, dict) else None
        if ca != cb:
            out[p] = (cb, ca)
    return out
