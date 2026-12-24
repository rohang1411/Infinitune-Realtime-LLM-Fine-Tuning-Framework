"""Build the results bundle: every table, fact and source the dashboard needs, as one JSON-ready dict.

    bundle = build_bundle(["reports"])                 # a folder, zips, CSV/Excel/JSON files, or (name, bytes) uploads
    bundle["tables"]["finetune_runs"]["rows"]           # tidy rows, each with "_src" -> bundle["sources"][i]
    bundle["facts"]["ft_imdb_gain_fewshot"]             # a headline number computed from the rows, with its sources

What is charted, in what order, with which axes, and which sentences sit beside it, is data in ``registry.yaml`` (plus an optional
``results_registry.yaml`` in any loaded folder, which adds or overrides entries by id). This module only loads and computes.
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

from . import extractors as ex
from .readers import DEFAULT_EXCLUDE, SourceFile, discover, fingerprint, generic_tables
from .tests_view import build_next, build_tests

SCHEMA_VERSION = 2
REGISTRY_PATH = Path(__file__).resolve().parent / "registry.yaml"
TESTS_PATH = Path(__file__).resolve().parent / "tests.yaml"
USER_REGISTRY_NAMES = ("results_registry.yaml", "results_registry.yml")
GENERIC_ROW_CAP = 5000


# ---------------------------------------------------------------------------------------------------------- registry

def _merge_list(base: List[Dict[str, Any]], extra: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = list(base)
    pos = {e.get("id"): i for i, e in enumerate(out) if isinstance(e, dict)}
    for e in extra or []:
        if not isinstance(e, dict):
            continue
        if e.get("id") in pos:
            out[pos[e["id"]]] = {**out[pos[e["id"]]], **e}
        else:
            out.append(e)
    return out


def load_registry(extra_files: Iterable[SourceFile] = (), warnings: Optional[List[str]] = None) -> Dict[str, Any]:
    reg = {**yaml.safe_load(REGISTRY_PATH.read_text(encoding="utf-8")), **yaml.safe_load(TESTS_PATH.read_text(encoding="utf-8"))}
    for sf in extra_files:
        try:
            user = yaml.safe_load(sf.text()) or {}
        except yaml.YAMLError as exc:
            if warnings is not None:
                warnings.append(f"{sf.path}: not valid YAML ({exc}); ignored")
            continue
        for key, val in user.items():
            if isinstance(val, list) and isinstance(reg.get(key), list):
                reg[key] = _merge_list(reg[key], val)
            elif isinstance(val, dict) and isinstance(reg.get(key), dict):
                reg[key] = {**reg[key], **val}
            else:
                reg[key] = val
        reg.setdefault("_user_files", []).append(sf.path)
        old = sorted(set(user) & {"kpis", "insights", "chapters", "catalog"})
        if old and warnings is not None:
            warnings.append(f"{sf.path}: {', '.join(old)} are no longer shown; facts and charts still are")
    return reg


# ---------------------------------------------------------------------------------------------------------- queries (shared shape with the browser)

def _match(value: Any, cond: Any) -> bool:
    if isinstance(cond, dict):
        for op, arg in cond.items():
            if op == "in" and value not in arg:
                return False
            if op == "not_in" and value in arg:
                return False
            if op == "ne" and value == arg:
                return False
            if op == "gte" and (value is None or value < arg):
                return False
            if op == "lte" and (value is None or value > arg):
                return False
            if op == "contains" and (value is None or str(arg) not in str(value)):
                return False
            if op == "exists" and (value is not None) != bool(arg):
                return False
        return True
    if isinstance(cond, list):
        return value in cond
    return value == cond


def select(rows: List[Dict[str, Any]], where: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not where:
        return list(rows)
    return [r for r in rows if all(_match(r.get(k), c) for k, c in where.items())]


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def compute_fact(spec: Dict[str, Any], tables: Dict[str, List[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """One headline number from the rows. Returns None when the rows are not there (the UI then shows 'not run yet')."""
    rows = select(tables.get(spec.get("table", ""), []), spec.get("where"))
    if not spec.get("all_runs"):          # an average must not count a run that was run again twice; counting runs asks for all_runs
        rows = [r for r in rows if not r.get("superseded")]
    if not rows:
        return None
    agg = spec.get("agg", "first")
    field = spec.get("field")
    srcs = sorted({r["_src"] for r in rows if "_src" in r})
    out: Dict[str, Any] = {"n_rows": len(rows), "sources": srcs}
    if agg == "frac":                                  # k of n, summed over rows
        k = sum(_num(r.get(spec["num"])) or 0 for r in rows)
        n = sum(_num(r.get(spec["den"])) or 0 for r in rows)
        if not n:
            return None
        out.update(value=k / n, k=int(k), n=int(n))
        return out
    if agg == "count":
        out["value"] = len(rows)
        return out
    if agg == "count_true":
        k = sum(1 for r in rows if r.get(field) is True)
        out.update(value=k, k=k, n=len(rows))
        return out
    vals = [r.get(field) for r in rows]
    nums = [x for x in (_num(v) for v in vals) if x is not None]
    if agg in ("first", "last"):
        v = vals[0] if agg == "first" else vals[-1]
        if v is None:
            return None
        out["value"] = v
        return out
    if agg == "values":
        out["value"] = [v for v in vals if v is not None]
        return out if out["value"] else None
    if not nums:
        return None
    if agg == "mean":
        out["value"] = statistics.fmean(nums)
    elif agg == "sum":
        out["value"] = sum(nums)
    elif agg == "min":
        out["value"] = min(nums)
    elif agg == "max":
        out["value"] = max(nums)
    elif agg == "max_abs":
        out["value"] = max(nums, key=abs)
    elif agg == "sd":
        out["value"] = statistics.stdev(nums) if len(nums) > 1 else None
    elif agg == "range":
        out.update(value=min(nums), lo=min(nums), hi=max(nums))
    elif agg == "ratio_max_min":
        out["value"] = max(nums) / min(nums) if min(nums) else None
    else:
        raise ValueError(f"unknown agg {agg!r}")
    out["count"] = len(nums)
    return out if out.get("value") is not None else None


# ---------------------------------------------------------------------------------------------------------- columns

def _col_type(values: List[Any]) -> str:
    seen = [v for v in values if v is not None and v != ""]
    if not seen:
        return "empty"
    if all(isinstance(v, bool) for v in seen):
        return "bool"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in seen):
        return "number"
    if all(isinstance(v, str) and len(v) >= 7 and v[:4].isdigit() and v[4] == "-" for v in seen):
        return "date"
    return "string"


def describe_columns(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    names: List[str] = []
    for r in rows[:2000]:
        for k in r:
            if k not in names and k != "_src":
                names.append(k)
    cols = []
    for name in names:
        vals = [r.get(name) for r in rows]
        t = _col_type(vals)
        if any(isinstance(v, (list, dict)) for v in vals):
            t = "object"
        col: Dict[str, Any] = {"name": name, "type": t, "missing": sum(1 for v in vals if v is None or v == "")}
        if t == "number":
            nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            col.update(min=min(nums), max=max(nums))
        if t in ("string", "bool", "date"):
            distinct = {str(v) for v in vals if v is not None}
            col["distinct"] = len(distinct)
        cols.append(col)
    return cols


# ---------------------------------------------------------------------------------------------------------- build

def build_bundle(paths: Iterable[Any], *, exclude: Optional[List[str]] = None, uploads: Iterable[Tuple[str, bytes]] = (),
                 row_files: Optional[Dict[str, SourceFile]] = None) -> Dict[str, Any]:
    """``row_files``, if given, receives each run id's saved-answers file, for rows.RowStore."""
    paths = list(paths)
    uploads = list(uploads)
    warnings: List[str] = []
    skipped: List[Dict[str, Any]] = []
    found: Dict[str, SourceFile] = {}
    files = discover(paths + uploads, exclude=exclude, warnings=warnings, skipped=skipped, row_files=found)
    user_regs = [f for f in files if f.name in USER_REGISTRY_NAMES]
    registry = load_registry(user_regs, warnings)
    ctx = ex.Ctx(files, registry.get("labels", {}), warnings, row_files=found)

    candidates = [f for f in files if f.ext not in (".md", ".yaml", ".yml")]
    for name, fn in ex.EXTRACTORS:
        for sf in candidates:
            if sf.path in ctx.claimed:
                continue
            try:
                fn(ctx, sf)
            except (KeyError, TypeError, ValueError, AttributeError, IndexError, ZeroDivisionError) as exc:
                warnings.append(f"{sf.path}: the {name} reader failed ({type(exc).__name__}: {exc}); the file is shown as a generic table instead")
                ctx.claimed.pop(sf.path, None)
    ex.derive(ctx)

    generic: List[str] = []
    for sf in candidates:
        if sf.path in ctx.claimed:
            continue
        try:
            tables = generic_tables(sf, warnings)
        except (ValueError, KeyError, OSError) as exc:
            warnings.append(f"{sf.path}: could not be read as a table ({type(exc).__name__}: {exc})")
            continue
        src = ctx.src(sf, "generic table")
        for tname, rows in tables:
            if not rows:
                continue
            key = f"file: {sf.path}" + (tname[len(Path(sf.name).stem):] if tname.startswith(Path(sf.name).stem) else f" / {tname}")
            if len(rows) > GENERIC_ROW_CAP:
                warnings.append(f"{sf.path}: {len(rows)} rows; the first {GENERIC_ROW_CAP} are shown")
                rows = rows[:GENERIC_ROW_CAP]
            ctx.add(key, [dict(r) for r in rows], src)
            generic.append(key)

    # which campaign results are loaded, whether or not a reader charts them: "Next tests" closes an entry on these
    for sf in candidates:
        if not sf.name.endswith("_result.json"):
            continue
        try:
            d = json.loads(sf.text())
        except (ValueError, OSError):
            continue
        if isinstance(d, dict) and d.get("status"):
            ctx.add("campaign_results", [{"file": sf.name, "kind": d.get("kind"), "name": d.get("name"), "status": d.get("status"), "quick": bool(d.get("quick"))}],
                    ctx.src(sf, "campaign result"))

    if row_files is not None:
        row_files.update(ctx.rows_of)

    facts: Dict[str, Any] = {}
    for fid, spec in (registry.get("facts") or {}).items():
        try:
            f = compute_fact(spec, ctx.tables)
        except (ValueError, TypeError, KeyError) as exc:
            warnings.append(f"fact {fid}: {exc}")
            f = None
        if f is not None:
            f.update(label=spec.get("label", fid), format=spec.get("format", "num"))
            facts[fid] = f

    ctx.tables.pop("headline_numbers", None)
    if facts:
        ctx.tables["headline_numbers"] = [{"id": fid, "name": f["label"], "value": f.get("value"), "count": f.get("k"), "out_of": f.get("n"),
                                           "low": f.get("lo"), "high": f.get("hi"), "format": f["format"], "_src": (f["sources"] or [0])[0]} for fid, f in facts.items()]

    # charts a results_registry.yaml asks for: the rows are picked here, so the page only draws them
    charts: List[Dict[str, Any]] = []
    for spec in registry.get("charts") or []:
        if not isinstance(spec, dict) or not spec.get("table"):
            continue
        try:
            rows = select(ctx.tables.get(spec["table"], []), spec.get("where"))
        except (ValueError, TypeError) as exc:
            warnings.append(f"chart {spec.get('id')}: {exc}")
            continue
        charts.append({**{k: spec[k] for k in ("id", "title", "subtitle", "takeaway", "type", "x", "y", "x_format", "y_format", "lo", "hi", "series", "color") if k in spec}, "rows": rows[:2000]})

    hide = [str(g) for g in (registry.get("explore_hide") or [])]
    hidden = {k for k in generic if any(fnmatch.fnmatch(k[len("file: "):].split(" / ")[0], g) or fnmatch.fnmatch(k[len("file: "):], g) for g in hide)}
    tables_out = {name: {"columns": describe_columns(rows), "rows": rows, "generic": name in generic, "hidden": name in hidden}
                  for name, rows in ctx.tables.items()}
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "roots": [str(p) for p in paths] + [u[0] for u in uploads],
        "fingerprint": fingerprint(paths + uploads, exclude=exclude),
        "tables": tables_out,
        "facts": facts,
        "charts": charts,
        "tests": build_tests(ctx.tables, registry),
        "next": build_next(ctx.tables, registry, select, warnings),
        "sources": ctx.sources,
        "files_seen": len(files),
        "warnings": warnings,
        "skipped": skipped,
        "registry": registry,
    }


# ---------------------------------------------------------------------------------------------------------- what a page asks for

#: The tables the pages draw, sent with the data (a tuple keeps only those columns). Every other table is fetched by name when someone opens it.
PAGE_TABLES: Dict[str, Optional[Tuple[str, ...]]] = {
    "drift_probe": None, "finetune_metrics": ("run", "metric", "system", "value"), "finetune_runs": None, "gate_cycles": None, "gate_levels": None,
    "gate_margin_sweep": None, "live_checks": None, "live_latency": None, "live_runs": None, "live_versions": None, "memory_fit": None,
    "speed_variants": None, "stream_arms": None, "stream_hypotheses": None, "stream_series": None, "stream_windows": None, "throughput": None,
    "throughput_rounds": None, "train_curves": ("run", "step", "loss"),
    "drift_arms": None, "drift_series": None, "drift_diffs": None, "drift_hypotheses": None, "drift_posthoc": None, "propagation": None, "judged_answers": None, "fit_accuracy": None,
    "curve_levels": None, "curve_rules": None, "repro_runs": None, "repro_differences": None, "serving_paths": None, "serving_levels": None, "serving_swaps": None,
}


def slim(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """The bundle without the rows no page draws: what ``/api/results`` sends, so a large folder stays quick to open."""
    tables = {}
    for name, t in bundle["tables"].items():
        out = {"generic": t["generic"], "hidden": t["hidden"], "n_rows": len(t["rows"])}
        if name in PAGE_TABLES:
            keep = PAGE_TABLES[name]
            out["rows"] = t["rows"] if keep is None else [{k: r[k] for k in (*keep, "_src") if k in r} for r in t["rows"]]
        tables[name] = out
    return {**{k: v for k, v in bundle.items() if k != "registry"}, "tables": tables}


def default_roots(start: Optional[Path] = None) -> List[Path]:
    """``reports/`` of this repository if it is there (the UI's default), else nothing."""
    here = Path(start or Path.cwd())
    for cand in (here / "reports", Path(__file__).resolve().parents[2] / "reports"):
        if cand.is_dir():
            return [cand]
    return []


__all__ = ["build_bundle", "slim", "PAGE_TABLES", "compute_fact", "select", "load_registry", "default_roots", "DEFAULT_EXCLUDE"]
