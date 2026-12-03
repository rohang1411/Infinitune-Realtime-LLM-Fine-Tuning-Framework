"""Loads and validates the shipped catalogs (hardware, models, eval registry, advisor rules, formats).

Catalogs are data, not code (plan section 5): thresholds, per-family exceptions and metric rules can change
without touching Python. Each file carries ``schema_version``; an unknown version refuses to load rather
than being half-understood.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml

CATALOG_DIR = Path(__file__).resolve().parent / "catalogs"
SUPPORTED_SCHEMA = 1
NAMES = ("dataset_formats", "eval_registry", "advisor_rules", "model_catalog", "hardware_catalog")


class CatalogError(ValueError):
    pass


@lru_cache(maxsize=None)
def load_catalog(name: str) -> Dict[str, Any]:
    if name not in NAMES:
        raise CatalogError(f"unknown catalog {name!r}; expected one of {NAMES}")
    path = CATALOG_DIR / f"{name}.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CatalogError(f"cannot read catalog {name}: {exc}") from exc
    if not isinstance(data, dict):
        raise CatalogError(f"catalog {name} is not a mapping")
    if data.get("schema_version") != SUPPORTED_SCHEMA:
        raise CatalogError(f"catalog {name}: schema_version {data.get('schema_version')!r} not supported")
    return data


def validate_all() -> Dict[str, int]:
    """Cheap structural checks used by tests and `infinitune doctor`. Returns counts per catalog."""
    out: Dict[str, int] = {}
    reg = load_catalog("eval_registry")
    metrics = reg.get("metrics") or []
    ids = [m["id"] for m in metrics]
    if len(ids) != len(set(ids)):
        raise CatalogError("eval_registry: duplicate metric ids")
    for m in metrics:
        for key in ("id", "kind", "output_kinds", "default"):
            if key not in m:
                raise CatalogError(f"eval_registry: metric {m.get('id')!r} lacks {key}")
        if m["default"] not in ("recommended", "optional"):
            raise CatalogError(f"eval_registry: metric {m['id']} has bad default {m['default']!r}")
    out["metrics"] = len(ids)
    models = load_catalog("model_catalog").get("models") or {}
    for name, spec in models.items():
        for key in ("params", "layers", "hidden", "heads", "kv_heads", "intermediate", "vocab"):
            if spec.get(key) in (None, 0):
                raise CatalogError(f"model_catalog: {name} lacks {key}")
    out["models"] = len(models)
    out["advisor_checks"] = len(load_catalog("advisor_rules").get("static_checks") or [])
    out["detectors"] = len(load_catalog("dataset_formats").get("detectors") or [])
    hw = load_catalog("hardware_catalog")
    out["gpus"] = len(hw.get("nvidia") or [])
    return out
