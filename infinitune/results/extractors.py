"""Turn known result files into tidy tables the dashboard can chart.

Extractors recognise a file by its **content** (a ``kind`` field, a set of keys), not by its path, so a results zip from Colab is
understood wherever its files sit. Each extractor appends rows to named tables through ``Ctx.add``; every row gets a ``_src`` index
into the bundle's source list, which is how a tooltip names the raw file behind a number.

A file that no extractor claims still becomes a generic table (see ``readers.generic_tables``) and can be charted in Explore.
Adding support for a new result format = one function here plus a line in ``EXTRACTORS``; adding a chart of an existing table
needs no code (``registry.yaml``).

Rule kept everywhere: an extractor copies or re-arranges numbers that are in the file. It never fills a gap with a default
number; a missing value stays ``None`` and the chart shows it as missing.
"""

from __future__ import annotations

import math
import re
import statistics
from pathlib import PurePosixPath
from typing import Any, Callable, Dict, List, Optional, Tuple

from infinitune.bench.ledger import CORRECTIONS, corrected

from .readers import SourceFile, parse_json, parse_jsonl

Row = Dict[str, Any]


class Ctx:
    """Shared state of one load: parsed-file cache, an index of every file, the output tables and the claimed files."""

    def __init__(self, files: List[SourceFile], labels: Dict[str, Dict[str, str]], warnings: List[str], row_files: Optional[Dict[str, SourceFile]] = None):
        self.files = files
        self.row_files = row_files or {}              # per-row prediction files that exist but are not loaded
        self.rows_of: Dict[str, SourceFile] = {}      # run id -> its row file
        self.by_rel = {f.rel: f for f in files}
        self.by_path = {f.path: f for f in files}
        self.labels = labels
        self.warnings = warnings
        self.tables: Dict[str, List[Row]] = {}
        self.sources: List[Dict[str, Any]] = []
        self._src_index: Dict[str, int] = {}
        self._json: Dict[str, Any] = {}
        self.claimed: Dict[str, str] = {}             # path -> extractor name
        self.dedupe: Dict[str, set] = {}

    # ------------------------------------------------------------------ files
    def json(self, sf: SourceFile) -> Any:
        if sf.path not in self._json:
            try:
                self._json[sf.path] = parse_jsonl(sf, self.warnings) if sf.ext in (".jsonl", ".ndjson") else parse_json(sf)
            except ValueError as exc:
                self.warnings.append(f"{sf.path}: not valid JSON ({exc})")
                self._json[sf.path] = None
        return self._json[sf.path]

    def _join(self, sf: SourceFile, rel: str) -> Tuple[str, str]:
        """``(zip prefix or "", path)`` of ``rel`` relative to ``sf``'s folder (``..`` allowed)."""
        prefix = sf.path.rsplit("!", 1)[0] + "!" if "!" in sf.path else ""
        base = PurePosixPath(sf.rel).parent
        parts: List[str] = list(base.parts)
        for p in PurePosixPath(rel).parts:
            if p == "..":
                parts = parts[:-1]
            else:
                parts.append(p)
        return prefix, "/".join(parts)

    def near(self, sf: SourceFile, rel: str) -> Optional[SourceFile]:
        """A file at ``rel`` relative to ``sf``'s folder (``..`` allowed), in the same root or zip."""
        prefix, target = self._join(sf, rel)
        return self.by_path.get(prefix + target) or (self.by_rel.get(target) if not prefix else None)

    def row_file(self, sf: SourceFile, rel: str) -> Optional[SourceFile]:
        prefix, target = self._join(sf, rel)
        return self.row_files.get(prefix + target)

    def src(self, sf: SourceFile, extractor: str) -> int:
        if sf.path not in self._src_index:
            self._src_index[sf.path] = len(self.sources)
            self.sources.append({"path": sf.path, "bytes": sf.size, "sha256": sf.sha256[:16], "extractor": extractor, "origin": sf.origin})
        return self._src_index[sf.path]

    def claim(self, sf: SourceFile, extractor: str) -> int:
        self.claimed[sf.path] = extractor
        return self.src(sf, extractor)

    def add(self, table: str, rows: List[Row], src: int, key: Optional[Callable[[Row], Any]] = None) -> int:
        out = self.tables.setdefault(table, [])
        seen = self.dedupe.setdefault(table, set())
        n = 0
        for r in rows:
            if key is not None:
                k = key(r)
                if k in seen:
                    continue
                seen.add(k)
            r["_src"] = src
            out.append(r)
            n += 1
        return n

    # ------------------------------------------------------------------ labels
    def label(self, kind: str, value: Any) -> Any:
        if value is None:
            return None
        m = self.labels.get(kind, {})
        if value in m:
            return m[value]
        low = str(value).lower()
        for k, v in m.items():
            if k.lower() == low:
                return v
        return value


# ---------------------------------------------------------------------------------------------------------- helpers

def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _ci(d: Any) -> Tuple[Optional[float], Optional[float]]:
    if isinstance(d, (list, tuple)) and len(d) == 2:
        return _f(d[0]), _f(d[1])
    return None, None


def _metric(block: Any, name: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not isinstance(block, dict):
        return None, None, None
    m = block.get(name)
    if not isinstance(m, dict) or m.get("status", "ok") != "ok":
        return None, None, None
    lo, hi = _ci(m.get("ci95"))
    return _f(m.get("value")), lo, hi


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    if not n:
        return None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _short_gpu(name: Any) -> Optional[str]:
    if not name:
        return None
    s = str(name)
    for pre in ("NVIDIA ", "Tesla "):
        s = s.replace(pre, "")
    return s


def _hardware(ctx: Ctx, hw: Any, device: Any = None) -> str:
    if isinstance(hw, dict):
        gpu = hw.get("gpu") or hw.get("name")
        if gpu:
            return ctx.label("hardware", _short_gpu(gpu))
        if hw.get("device") == "cpu" or hw.get("cuda") is False:
            return "CPU"
    if isinstance(hw, str) and hw:
        return ctx.label("hardware", _short_gpu(hw))
    if device == "cpu":
        return "CPU"
    return ctx.label("hardware", _short_gpu(device)) if device else "unknown"


_SEED_RE = re.compile(r"__seed(\d+)$")


# ---------------------------------------------------------------------------------------------------------- fine-tuning benchmarks

RUN_SETTINGS = ("lora_r", "lora_alpha", "lora_dropout", "learning_rate", "max_steps", "batch_size", "grad_accum", "max_seq_length", "max_new_tokens",
                "label_masking", "few_shot_k", "precision", "gradient_checkpointing")


def _bench_row(ctx: Ctx, d: Row, *, entry_id: Optional[str], src_label: Optional[str]) -> Optional[Row]:
    """One benchmark run (a ledger line or a raw result.json) as a flat row."""
    preset = d.get("preset")
    if not preset:
        return None
    ev = d.get("evaluation") if isinstance(d.get("evaluation"), dict) else d
    primary = ev.get("primary_metric") or d.get("primary_metric")
    tuned_block = ev.get("tuned") if "tuned" in ev else d.get("metrics_tuned")
    base_block = ev.get("base") if "base" in ev else d.get("metrics_base")
    fs_block = ev.get("base_fewshot") if "base_fewshot" in ev else d.get("metrics_base_fewshot")
    metric = primary
    hib = True
    if primary == "neg_loss" or (primary and "loss" in str(primary)):
        metric, hib = "heldout_loss", False
    elif primary is None and isinstance(tuned_block, dict) and tuned_block:
        metric = next(iter(tuned_block))
    tv, tlo, thi = _metric(tuned_block, metric)
    bv, blo, bhi = _metric(base_block, metric)
    fv, flo, fhi = _metric(fs_block, metric)
    pc = ev.get("paired_comparison") or d.get("paired_comparison") or {}
    pf = ev.get("paired_comparison_vs_fewshot") or d.get("paired_vs_fewshot") or d.get("paired_comparison_vs_fewshot") or {}
    variant = d.get("variant") or preset
    change = ""
    seed = d.get("seed")
    tail = variant[len(preset):].lstrip("_") if variant.startswith(preset) else ""
    if tail and not _SEED_RE.search(variant):
        change = tail
    overrides = d.get("overrides") or {}
    config_diff = {k: overrides[k] for k in sorted(overrides) if k != "seed"}
    config = d.get("config") or {}
    eval_sha = config.get("eval_rows_sha") or (((d.get("steps") or {}).get("data") or {}).get("eval_rows_sha") if isinstance(d.get("steps"), dict) else None)
    if not change and overrides:
        change = ", ".join(f"{k}={v}" for k, v in overrides.items() if k != "seed")
    quick = bool(d.get("quick")) or variant.endswith("quick")
    tags = d.get("tags") or []
    # protocol v2 is the one that records its few-shot setting (0 for a preset without that baseline), so a run ingested without the tag is still recognised
    protocol = "v2" if ("protocol-v2" in tags or "few_shot_k" in config or d.get("metrics_base_fewshot") is not None or (isinstance(ev, dict) and ev.get("base_fewshot"))) else "v1"
    kind = "quick" if quick else ("ablation" if change else "default")
    train = d.get("train") or ((d.get("steps") or {}).get("train") if isinstance(d.get("steps"), dict) else None) or {}
    fit = d.get("fit_estimate") or ((d.get("steps") or {}).get("fit_check") if isinstance(d.get("steps"), dict) else None) or {}
    hw = d.get("hardware") or ((d.get("provenance") or {}).get("hardware"))
    task = d.get("task") or preset.split("-")[0]
    model = d.get("model")
    wall = _f(d.get("wall_seconds"))
    code = d.get("code_sha") or ((d.get("provenance") or {}).get("code_sha"))
    dlo, dhi = _ci(pc.get("ci95"))
    flo2, fhi2 = _ci(pf.get("ci95"))
    return {
        "entry_id": entry_id or "", "preset": preset, "task": task, "dataset": ctx.label("dataset", task), "model": model,
        "model_label": ctx.label("model", model), "hardware": _hardware(ctx, hw, d.get("device")), "seed": seed, "variant": variant,
        "change": change, "config_key": ",".join(f"{k}={v}" for k, v in config_diff.items()) or "default", "config_diff": config_diff,
        "settings": {k: config[k] for k in RUN_SETTINGS if k in config},
        "eval_sha": eval_sha, "scorer_version": config.get("scorer_version"), "has_rows": False, "kind": kind, "quick": quick, "protocol": protocol, "metric": metric, "metric_label": ctx.label("metric", metric),
        "higher_is_better": hib, "n": d.get("n_eval_rows") or ev.get("n_eval_rows") or pc.get("n"),
        "tuned": tv, "tuned_lo": tlo, "tuned_hi": thi, "base": bv, "base_lo": blo, "base_hi": bhi,
        "base_fewshot": fv, "base_fewshot_lo": flo, "base_fewshot_hi": fhi,
        "delta_base": _f(pc.get("delta_tuned_minus_base")) if pc else None, "delta_base_lo": dlo, "delta_base_hi": dhi,
        "delta_fewshot": _f(pf.get("delta_tuned_minus_base")) if pf else None, "delta_fewshot_lo": flo2, "delta_fewshot_hi": fhi2,
        "mcnemar_p_fewshot": _f(pf.get("mcnemar_exact_p_two_sided")) if pf else None,
        "base_off_format": _metric(base_block, "off_format_rate")[0],
        "wall_min": round(wall / 60.0, 2) if wall else None, "tokens_per_s": _f(train.get("tokens_per_second")),
        "peak_gpu_gb": _f(train.get("peak_gpu_gb")), "predicted_peak_gb": _f(fit.get("predicted_peak_gb")), "fit_verdict": fit.get("verdict"),
        "first_loss": _f(train.get("first_loss")), "last_loss": _f(train.get("last_loss")), "steps": train.get("steps"),
        "trainable_params": train.get("trainable_params"), "code": (code or "")[:7], "label": src_label or d.get("label") or "",
        "ingested_at": d.get("ingested_at") or "", "file": str(d.get("artifact") or "").replace("reports/", "", 1),
    }


def _bench_metrics(ctx: Ctx, d: Row, run_key: str) -> List[Row]:
    ev = d.get("evaluation") if isinstance(d.get("evaluation"), dict) else {}
    blocks = {"tuned": ev.get("tuned") or d.get("metrics_tuned"), "base": ev.get("base") or d.get("metrics_base"),
              "base_fewshot": ev.get("base_fewshot") or d.get("metrics_base_fewshot")}
    out = []
    for system, block in blocks.items():
        if not isinstance(block, dict):
            continue
        for name in block:
            v, lo, hi = _metric(block, name)
            if v is None:
                continue
            out.append({"run": run_key, "preset": d.get("preset"), "dataset": ctx.label("dataset", d.get("task") or str(d.get("preset", "")).split("-")[0]),
                        "seed": d.get("seed"), "variant": d.get("variant") or d.get("preset"), "system": system, "metric": name,
                        "metric_label": ctx.label("metric", name), "value": v, "lo": lo, "hi": hi})
    return out


def _bench_key(r: Row) -> str:
    t = r.get("tuned")
    return f"{r['preset']}|{r['variant']}|{r['seed']}|{r['code']}|{round(t, 6) if isinstance(t, float) else t}"


def _train_curve(ctx: Ctx, tel: Optional[SourceFile], run: Row) -> None:
    if tel is None:
        return
    rows = ctx.json(tel) or []
    src = ctx.claim(tel, "train_curve")
    pts = []
    for r in rows:
        if isinstance(r, dict) and r.get("step") is not None and _f(r.get("loss")) is not None:
            pts.append({"run": run["entry_id"] or _bench_key(run), "preset": run["preset"], "dataset": run["dataset"], "model_label": run["model_label"],
                        "seed": run["seed"], "variant": run["variant"], "kind": run["kind"], "protocol": run["protocol"], "hardware": run["hardware"],
                        "step": r["step"], "loss": _f(r["loss"]), "lr": _f(r.get("lr")), "step_s": _f(r.get("step_s"))})
    ctx.add("train_curves", pts, src)


def ex_ledger(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext not in (".jsonl", ".ndjson"):
        return False
    rows = ctx.json(sf)
    if not rows or not isinstance(rows[0], dict) or "ledger_version" not in rows[0] or "entry_id" not in rows[0]:
        return False
    src = ctx.claim(sf, "ledger")
    fixes_file = ctx.near(sf, CORRECTIONS)
    fixes = {c["entry_id"]: c for c in (ctx.json(fixes_file) or []) if isinstance(c, dict) and "fields" in c and "entry_id" in c} if fixes_file is not None else {}
    if fixes:
        ctx.claim(fixes_file, "ledger (corrections)")
    for d in (corrected(x, fixes) for x in rows):
        r = _bench_row(ctx, d, entry_id=d.get("entry_id"), src_label=d.get("label"))
        if r is None:
            continue
        rows_file = ctx.row_file(sf, f"artifacts/{d['entry_id']}/telemetry/predictions.jsonl")
        r["has_rows"] = rows_file is not None
        if ctx.add("finetune_runs", [r], src, key=lambda x: "id:" + x["entry_id"]):
            ctx.dedupe["finetune_runs"].add(_bench_key(r))        # a loose copy of the same result.json elsewhere is not counted twice
            ctx.add("finetune_metrics", _bench_metrics(ctx, d, r["entry_id"]), src)
            if rows_file is not None:
                ctx.rows_of[r["entry_id"]] = rows_file
            art = d.get("artifact") or ""
            tel = ctx.near(sf, f"artifacts/{d['entry_id']}/telemetry/train_metrics.jsonl")
            if tel is None and art:
                tel = ctx.by_rel.get(str(PurePosixPath(art).parent / "telemetry" / "train_metrics.jsonl").replace("reports/", "", 1))
            _train_curve(ctx, tel, r)
            res = ctx.near(sf, f"artifacts/{d['entry_id']}/result.json")
            if res is not None:
                ctx.claim(res, "ledger (artifact)")
    return True


def ex_bench_result(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.name != "result.json" and not sf.name.endswith("_result.json"):
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or "preset" not in d or "evaluation" not in d:
        return False
    src = ctx.claim(sf, "bench result")
    r = _bench_row(ctx, d, entry_id=None, src_label=d.get("label"))
    if r is not None:
        rows_file = ctx.row_file(sf, "telemetry/predictions.jsonl")
        r["has_rows"] = rows_file is not None
    if r is not None and ctx.add("finetune_runs", [r], src, key=_bench_key):
        ctx.add("finetune_metrics", _bench_metrics(ctx, d, _bench_key(r)), src)
        if rows_file is not None:
            ctx.rows_of[r["variant"]] = rows_file
        _train_curve(ctx, ctx.near(sf, "telemetry/train_metrics.jsonl"), r)
    return True


# ---------------------------------------------------------------------------------------------------------- promotion gate (IMDb cycles)

def _study_label(ctx: Ctx, sf: SourceFile) -> Tuple[str, str]:
    folder = PurePosixPath(sf.rel).parent.name
    idx = ctx.near(sf, "../index.jsonl")
    if idx is not None:
        for e in ctx.json(idx) or []:
            if isinstance(e, dict) and (e.get("entry_id") == folder or str(e.get("file", "")).endswith(f"{folder}/{sf.name}")):
                ctx.claim(idx, "studies index")
                return folder, e.get("label") or folder
    return folder, folder


def ex_gate_cycles(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or d.get("kind") != "gate_cycles":
        return False
    src = ctx.claim(sf, "gate cycles")
    study, label = _study_label(ctx, sf)
    cfg = d.get("config") or {}
    margin = _f((cfg.get("gate") or {}).get("noninferiority_margin"))
    hw = _hardware(ctx, (d.get("provenance") or {}).get("hardware") or (d.get("environment") or {}).get("gpu"), d.get("device"))
    order = {lv.get("id"): i for i, lv in enumerate(cfg.get("levels") or [])}
    common = {"study": study, "study_label": label, "seed": d.get("seed"), "margin": margin, "hardware": hw,
              "dataset": ctx.label("dataset", "imdb" if "imdb" in str(cfg.get("preset", "")) else cfg.get("preset")),
              "model_label": ctx.label("model", cfg.get("model")), "n_eval": cfg.get("n_eval"), "quick": bool(d.get("quick")),
              "evidence": "smoke" if d.get("quick") else "single seed"}
    rows = []
    for c in d.get("cycles") or []:
        lo, hi = _ci(c.get("ci95"))
        level = c.get("level")
        rows.append({**common, "cycle": c.get("cycle"), "level": level, "level_order": order.get(level, 99), "damage": c.get("damage") or ctx.label("damage", level),
                     "rep": c.get("rep"), "candidate_acc": _f(c.get("candidate_score")), "incumbent_acc": _f(c.get("incumbent_score")),
                     "delta": _f(c.get("delta")), "delta_lo": lo, "delta_hi": hi, "p_value": _f(c.get("p_value")), "promoted": bool(c.get("promoted")),
                     "decision": "promoted" if c.get("promoted") else "refused", "n": c.get("n"), "reason": c.get("reason")})
    # the operating-curve study (infinitune/credibility/gate_curve.py) has its own tables: its cycles would otherwise be pooled with the earlier studies' counts
    tables = ("curve_cycles", "curve_cycle_levels") if str(d.get("name") or "").startswith("curve_") else ("gate_cycles", "gate_levels")
    ctx.add(tables[0], rows, src)
    lv_rows = []
    for s in d.get("summary") or []:
        lo, hi = _ci(s.get("promote_rate_ci95"))
        if lo is None and s.get("cycles"):
            lo, hi = wilson(int(s.get("promoted") or 0), int(s["cycles"]))
        lv_rows.append({**common, "level": s.get("level"), "level_order": order.get(s.get("level"), 99), "damage": s.get("damage"),
                        "cycles": s.get("cycles"), "promoted": s.get("promoted"), "refused": s.get("refused"), "promote_rate": _f(s.get("promote_rate")),
                        "promote_lo": lo, "promote_hi": hi, "mean_delta": _f(s.get("mean_delta")), "mean_candidate_acc": _f(s.get("mean_candidate_accuracy")),
                        "incumbent_acc": _f(s.get("mean_incumbent_accuracy"))})
    ctx.add(tables[1], lv_rows, src)
    ms = d.get("margin_sweep") if tables[0] == "gate_cycles" else None
    if isinstance(ms, dict):
        sw = []
        for lv in ms.get("levels") or []:
            for m, k in (lv.get("promoted_by_margin") or {}).items():
                sw.append({**{k2: common[k2] for k2 in ("study", "study_label", "seed", "hardware", "dataset")}, "run_margin": margin, "level": lv.get("level"),
                           "level_order": order.get(lv.get("level"), 99), "damage": lv.get("damage"), "margin": _f(m), "promoted": k, "cycles": lv.get("cycles"),
                           "share": (k / lv["cycles"]) if lv.get("cycles") else None})
        ctx.add("gate_margin_sweep", sw, src)
    return True


def ex_throughput(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or d.get("kind") != "throughput":
        return False
    src = ctx.claim(sf, "throughput")
    study, label = _study_label(ctx, sf)
    hw = _hardware(ctx, (d.get("provenance") or {}).get("hardware") or (d.get("environment") or {}).get("gpu"), d.get("device"))
    rows, rounds = [], []
    for case in d.get("cases") or []:
        systems = ((case.get("summary") or {}).get("systems")) or {}
        ref = systems.get("hf_trainer") or {}
        for name, s in systems.items():
            tps, peak = _f(s.get("tokens_per_second")), _f(s.get("peak_gpu_gb"))
            per = [r for r in case.get("rounds") or [] if r.get("system") == name]
            tvals = [_f(r.get("tokens_per_second")) for r in per if _f(r.get("tokens_per_second")) is not None]
            rows.append({"study": study, "study_label": label, "hardware": hw, "preset": case.get("preset"), "model_label": ctx.label("model", case.get("model")),
                         "system": name, "system_label": ctx.label("system", name), "tokens_per_s": tps, "tokens_per_s_min": min(tvals) if tvals else None,
                         "tokens_per_s_max": max(tvals) if tvals else None, "peak_gpu_gb": peak,
                         "speed_ratio": (tps / _f(ref.get("tokens_per_second"))) if tps and _f(ref.get("tokens_per_second")) else None,
                         "memory_ratio": (peak / _f(ref.get("peak_gpu_gb"))) if peak and _f(ref.get("peak_gpu_gb")) else None,
                         "rounds": s.get("rounds"), "batch": f"{case.get('batch_size')} x {case.get('grad_accum')}", "steps": (d.get("config") or {}).get("steps")})
            for r in per:
                rounds.append({"study": study, "preset": case.get("preset"), "system": name, "round": r.get("round"), "tokens_per_s": _f(r.get("tokens_per_second")),
                               "peak_gpu_gb": _f(r.get("peak_gpu_gb")), "loss_path": r.get("loss_path")})
    ctx.add("throughput", rows, src)
    ctx.add("throughput_rounds", rounds, src)
    return True


def ex_classical_baselines(ctx: Ctx, sf: SourceFile) -> bool:
    """TF-IDF + logistic regression on the rows of a benchmark (infinitune/credibility/baselines.py)."""
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or d.get("kind") != "baselines" or d.get("status") != "ok":
        return False
    src = ctx.claim(sf, "classical baselines")
    imdb, rows = d.get("imdb") or {}, []
    for s in imdb.get("systems") or []:
        lo, hi = (s.get("accuracy_ci95") or [None, None])[:2]
        rows.append({"dataset": ctx.label("dataset", "imdb"), "system": s.get("system"), "test_set": s.get("test"), "train_rows": s.get("n_train"), "n": s.get("n"),
                     "accuracy": _f(s.get("accuracy")), "lo": _f(lo), "hi": _f(hi), "macro_f1": _f(s.get("macro_f1"))})
    ctx.add("classical_baselines", rows, src)
    ctx.add("classical_vs_tuned", [{"dataset": ctx.label("dataset", "imdb"), "tuned_seed": c.get("tuned_seed"), "baseline": c.get("baseline"), "tuned": _f(c.get("tuned_accuracy")),
                                    "baseline_acc": _f(c.get("baseline_accuracy")), "delta": _f((c.get("tuned_minus_baseline") or {}).get("diff")),
                                    "delta_lo": _f(((c.get("tuned_minus_baseline") or {}).get("ci95") or [None, None])[0]),
                                    "delta_hi": _f(((c.get("tuned_minus_baseline") or {}).get("ci95") or [None, None])[1])} for c in imdb.get("comparisons") or []], src)
    return True


# ---------------------------------------------------------------------------------------------------------- gate in the live stream (HuffPost)

def _experiment(ctx: Ctx, sf: SourceFile, d: Optional[Row] = None) -> str:
    """Which gate-in-stream experiment a file belongs to: a ``gate-stream*`` folder in its path, else the progress manifest of
    the zip it came in (``"experiment": "v2"``), else its pre-registration hash looked up in ``labels.prereg``."""
    for up in range(len(PurePosixPath(sf.rel).parts)):          # a progress manifest that names its experiment wins (the confirmation run is stored inside the first experiment's folder)
        man = ctx.near(sf, "../" * up + "PROGRESS_MANIFEST.json")
        if man is not None:
            exp = (ctx.json(man) or {}).get("experiment")
            if exp:
                return ctx.labels.get("experiment", {}).get(exp, f"gate-stream-{exp}")
    for part in PurePosixPath(sf.rel).parts:
        if part.startswith("gate-stream") or part.startswith("gate_stream"):
            return part
    sha = str((d or {}).get("prereg_sha256") or "")
    for k, v in (ctx.labels.get("prereg") or {}).items():
        if sha.startswith(str(k)):
            return v
    return ("prereg " + sha[:8]) if sha else "gate-stream"


def _run_name(sf: SourceFile) -> str:
    parts = PurePosixPath(sf.rel).parts
    for i, part in enumerate(parts):
        if part.startswith("gate-stream") or part.startswith("gate_stream"):
            return parts[i + 1] if i + 1 < len(parts) else "run"
    return parts[-2] if len(parts) > 1 else "run"


def _arm_meta(ctx: Ctx, arm: str) -> Dict[str, Any]:
    m = re.match(r"^([A-Z]\d*)_", arm)
    letter = m.group(1) if m else arm
    reg = ctx.labels.get("arm_registered", {})
    return {"arm_id": letter, "arm_label": ctx.label("arm", arm) if arm in ctx.labels.get("arm", {}) else arm.replace("_", " "),
            "registered": reg.get(letter, reg.get(arm, "unknown"))}


def _kn(x: Any) -> Tuple[Optional[int], Optional[int], Optional[float], Optional[float]]:
    if isinstance(x, dict):
        return x.get("k"), x.get("n"), _f(x.get("lo")), _f(x.get("hi"))
    return None, None, None, None


def _evidence_for_arm(ctx: Ctx, base: Row, arm: str, n_seeds: int) -> str:
    meta = _arm_meta(ctx, arm)
    if meta["registered"] != "pre-registered":
        return "exploratory"
    return f"{n_seeds} seeds" if n_seeds >= 3 else "single seed"


def _arm_row(ctx: Ctx, base: Row, arm: str, s: Row) -> Row:
    hk, hn, hlo, hhi = _kn(s.get("false_promotions"))
    gk, gn, glo, ghi = _kn(s.get("false_refusals"))
    return {**base, "arm": arm, **_arm_meta(ctx, arm), "served_acc": _f(s.get("mean_served_acc")),
            "served_acc_in_spans": _f(s.get("mean_served_acc_in_tainted_spans")), "served_acc_outside_spans": _f(s.get("mean_served_acc_outside_tainted_spans")),
            "served_macro_f1": _f(s.get("mean_served_macro_f1")), "anchor_acc": _f(s.get("mean_anchor_acc")), "final_acc": _f(s.get("final_acc")),
            "promotions": s.get("promotions"), "refusals": s.get("refusals"), "harmful_promoted": hk, "harmful_total": hn,
            "harmful_rate": (hk / hn) if hn else None, "harmful_lo": hlo, "harmful_hi": hhi, "good_refused": gk, "good_total": gn,
            "good_refused_rate": (gk / gn) if gn else None, "good_refused_lo": glo, "good_refused_hi": ghi,
            "damage_exposure_checks": s.get("damage_exposure_checks"), "tainted_span_checks": s.get("tainted_span_checks"),
            "max_staleness_steps": s.get("steps_since_promotion_max"), "mean_staleness_steps": _f(s.get("steps_since_promotion_mean")),
            "gate_share": _f(s.get("gate_share_of_run")), "n_checks": s.get("n_checks")}


def _series_rows(ctx: Ctx, base: Row, arm: str, series: List[Row]) -> List[Row]:
    out = []
    for p in series or []:
        out.append({**base, "arm": arm, **_arm_meta(ctx, arm), "step": p.get("step"), "date": p.get("clock"), "acc": _f(p.get("acc")),
                    "anchor_acc": _f(p.get("anchor_acc")), "macro_f1": _f(p.get("macro_f1")), "served": p.get("served"), "n": p.get("n"),
                    "damaged_span": bool(p.get("tainted_span")), "served_damaged": bool(p.get("served_tainted")),
                    "staleness_steps": p.get("steps_since_promotion")})
    return out


def ex_stream_results(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or "per_seed" not in d or "hypotheses" not in d:
        return False
    if d.get("kind"):                            # the experiment writes no kind; a study that names one has its own shape and reader
        return False
    src = ctx.claim(sf, "gate-in-stream results")
    exp = _experiment(ctx, sf, d)
    transport = ", ".join(d.get("transport") or []) or "unknown"
    meta_hw = None
    for seed in d.get("included_seeds") or []:
        # the seed's own run_meta, else the campaign's calibration run (same Colab session, same GPU)
        rm = ctx.near(sf, f"../main_seed{seed}/run_meta.json") or ctx.near(sf, "../run_meta.json") or ctx.near(sf, "../calibration/run_meta.json")
        if rm is not None:
            meta_hw = ((ctx.json(rm) or {}).get("environment") or {}).get("gpu")
    n_seeds = len(d.get("per_seed") or {})
    for seed, arms in (d.get("per_seed") or {}).items():
        base = {"experiment": exp, "run": _run_name(sf), "transport": transport.replace("_", "-"), "seed": int(seed) if str(seed).isdigit() else seed,
                "dataset": ctx.label("dataset", "huffpost"), "hardware": ctx.label("hardware", _short_gpu(meta_hw)) if meta_hw else None}
        for arm, s in arms.items():
            ev = {**base, "evidence": _evidence_for_arm(ctx, base, arm, n_seeds)}
            ctx.add("stream_arms", [_arm_row(ctx, ev, arm, s)], src)
            ctx.add("stream_series", _series_rows(ctx, ev, arm, s.get("series")), src)
            rec = []
            for i, t in enumerate(s.get("time_to_recover_steps") or []):
                rec.append({**base, "arm": arm, **_arm_meta(ctx, arm), "injection": i + 1, "kind": t.get("kind"), "recovered": t.get("recovered"),
                            "steps_to_recover": t.get("steps_to_recover"), "pre_acc": _f(t.get("pre_acc"))})
            ctx.add("stream_recovery", rec, src)
    for hid, h in (d.get("hypotheses") or {}).items():
        per = h.get("per_seed") or []
        ctx.add("stream_hypotheses", [{"experiment": exp, "id": hid, "criterion": h.get("criterion"), "holds": h.get("holds"),
                                       "verdict": "holds" if h.get("holds") else ("does not hold" if h.get("holds") is False else "not decided"),
                                       "seeds": len(per), "per_seed": per}], src)
    for seed, pairs in (d.get("paired_diffs") or {}).items():
        rows = [{"experiment": exp, "seed": int(seed) if str(seed).isdigit() else seed, "comparison": k.replace("-", " minus "),
                 "mean_diff": _f(v.get("mean_diff")), "lo": _f(v.get("lo")), "hi": _f(v.get("hi")), "n_checks": v.get("n_checks")} for k, v in pairs.items()]
        ctx.add("stream_paired_diffs", rows, src)
    for seed, ps in (d.get("pair_sensitivity") or {}).items():
        rows = []
        for m, v in (ps.get("B_anchor_only_by_margin") or {}).items():
            rows.append({"experiment": exp, "seed": int(seed), "arm": "B_anchor_only", "margin": _f(m), "harmful_promoted": v.get("harmful_promoted"),
                         "improving_promoted": v.get("improving_promoted"), "n_harmful": ps.get("n_harmful"), "n_improving": ps.get("n_improving")})
        ctx.add("stream_margin_pairs", rows, src)
    return True


_MAIN_SEED_RE = re.compile(r"^main_seed(\d+)$")


def ex_stream_windows(ctx: Ctx, sf: SourceFile) -> bool:
    """The steps in which training data was damaged on purpose, per seed, from the stream's prep manifest. (A series' ``damaged_span``
    is wider: it adds the rollback distance to every window, which merges neighbouring windows into one.)"""
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or not isinstance(d.get("injection_schedules"), dict):
        return False
    src = ctx.claim(sf, "stream damage windows")
    exp, run = _experiment(ctx, sf, d), _run_name(sf)
    rows = []
    for name, windows in d["injection_schedules"].items():
        m = _MAIN_SEED_RE.match(name)
        if not m:                                   # "calib" is the calibration run, which no chart shows
            continue
        for w in windows:
            rows.append({"experiment": exp, "run": run, "seed": int(m.group(1)), "kind": w.get("kind"), "start_step": w["start_step"],
                         "end_step": w["start_step"] + w["n_steps"]})
    ctx.add("stream_windows", rows, src, key=lambda r: (r["experiment"], r["run"], r["seed"], r["start_step"]))
    return True


def ex_drift_probe(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or not str(d.get("kind", "")).startswith("gate_stream_drift_probe"):
        return False
    src = ctx.claim(sf, "drift probe")
    exp = _experiment(ctx, sf, d)
    tv = d.get("label_tv_distance_from_2012") or {}
    nov = d.get("vocab_novelty_vs_2012_training_rows") or {}
    n = d.get("eval_rows_per_year") or {}
    rows = []
    for probe, years in (d.get("accuracy") or {}).items():
        trained = ctx.labels.get("probe", {}).get(probe, probe)
        for y, acc in years.items():
            rows.append({"experiment": exp, "probe": probe, "trained_on": trained, "year": int(y), "accuracy": _f(acc), "n": n.get(y),
                         "label_shift_tv": _f(tv.get(y)), "vocab_novelty": _f(nov.get(y)), "dataset": ctx.label("dataset", "huffpost"),
                         "decision": d.get("decision")})
    ctx.add("drift_probe", rows, src)
    return True


def ex_speed_profile(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or "variants" not in d or "chosen_variant" not in d:
        return False
    src = ctx.claim(sf, "speed probe")
    hw = _hardware(ctx, d.get("hardware"))
    asrun = _f(((d.get("variants") or {}).get("as_run") or {}).get("s_per_step"))
    parts = PurePosixPath(sf.rel).parts
    probe = parts[-3] if len(parts) >= 3 and parts[-2] == "speed" else (parts[-2] if len(parts) >= 2 else "")      # the folder the probe was stored in: one row set per probe
    rows = []
    for name, v in (d.get("variants") or {}).items():
        sps = _f(v.get("s_per_step"))
        rows.append({"experiment": _experiment(ctx, sf, d), "probe": probe, "hardware": hw, "variant": name, "variant_label": ctx.label("speed_variant", name), "s_per_step": sps,
                     "speedup": (asrun / sps) if asrun and sps else None, "peak_gb": _f(v.get("peak_gb")), "same_math": bool(v.get("same_math")),
                     "adopted": name == d.get("chosen_variant"),
                     "status": "adopted" if name == d.get("chosen_variant") else ("baseline (as run)" if name == "as_run" else ("changes the maths: measured, not adopted" if not v.get("same_math") else "same maths, superseded")),
                     "adapter_distance": _f(v.get("adapter_rel_distance")), "steps_timed": v.get("n_steps_timed")})
    ctx.add("speed_variants", rows, src)
    gb = [{"experiment": _experiment(ctx, sf, d), "hardware": hw, "gate_batch": int(k), "wall_s": _f(v.get("wall_s")), "agreement": _f(v.get("agreement")),
           "peak_gb": _f(v.get("peak_gb"))} for k, v in (d.get("gate_batch") or {}).items()]
    ctx.add("gate_batch", gb, src)
    return True


def _run_meta(ctx: Ctx, sf: SourceFile) -> Row:
    for rel in ("../run_meta.json", "../../run_meta.json", "run_meta.json"):
        rm = ctx.near(sf, rel)
        if rm is not None:
            m = ctx.json(rm)
            if isinstance(m, dict):
                return m
    return {}


def _run_evidence(ctx: Ctx, sf: SourceFile, meta: Row) -> str:
    model = str(((meta.get("config") or {}).get("model") or {}).get("name", ""))
    env = meta.get("environment") or {}
    if "smoke" in sf.rel or model.startswith("/tmp") or env.get("cuda_available") is False:
        return "toy"
    return "single seed"


def ex_stream_decisions(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext not in (".jsonl", ".ndjson"):
        return False
    rows = ctx.json(sf)
    if not rows or not isinstance(rows[0], dict) or "policy" not in rows[0] or "reason_codes" not in rows[0]:
        return False
    src = ctx.claim(sf, "gate decisions")
    meta = _run_meta(ctx, sf)
    run = _run_name(sf) + ("/in-process reference" if "in_process_reference" in sf.rel else "")
    base = {"experiment": _experiment(ctx, sf, meta), "run": run, "transport": "in-process" if "in_process_reference" in sf.rel else meta.get("transport", "unknown"),
            "seed": meta.get("seed"), "evidence": _run_evidence(ctx, sf, meta), "hardware": _hardware(ctx, meta.get("environment") or {})}
    out = []
    for r in rows:
        c, i = r.get("candidate") or {}, r.get("incumbent") or {}
        deltas = {}
        for k in ("anchor", "fresh", "monitor", "lagged"):
            if isinstance(c.get(k), dict) and isinstance(i.get(k), dict) and _f(c[k].get("accuracy")) is not None and _f(i[k].get("accuracy")) is not None:
                deltas[k] = c[k]["accuracy"] - i[k]["accuracy"]
        codes = r.get("reason_codes") or []
        lo, hi = _ci(r.get("ci95"))
        out.append({**base, "policy": r.get("policy"), **_arm_meta(ctx, str(r.get("policy"))), "step": r.get("step"), "version": r.get("version"),
                    "status": r.get("status"), "promoted": bool(r.get("promoted")), "reasons": ", ".join(codes),
                    "refusal_kind": "promoted" if r.get("promoted") else ("old anchor only" if codes == ["anchor_inferior"] else ("fresh data (and anchor)" if "fresh_inferior" in codes else ("not ready" if any("not_ready" in x for x in codes) else ", ".join(codes)))),
                    "delta_anchor": deltas.get("anchor"), "delta_fresh": deltas.get("fresh"), "delta_monitor": deltas.get("monitor"), "delta_recent": deltas.get("lagged"),
                    "delta": _f(r.get("delta")), "delta_lo": lo, "delta_hi": hi, "staleness_steps": r.get("steps_since_promotion")})
    ctx.add("stream_decisions", out, src)
    return True


def ex_live_verification(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.name != "verification.json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or not isinstance(d.get("verdict"), dict) or "checks" not in d["verdict"]:
        return False
    src = ctx.claim(sf, "live verification")
    meta = _run_meta(ctx, sf)
    base = {"experiment": _experiment(ctx, sf, meta), "run": _run_name(sf), "seed": meta.get("seed"), "evidence": _run_evidence(ctx, sf, meta),
            "hardware": _hardware(ctx, meta.get("environment") or {}), "transport": meta.get("transport", "kafka")}
    checks = []
    for c in d["verdict"]["checks"]:
        detail = {k: v for k, v in c.items() if k not in ("id", "ok", "what")}
        checks.append({**base, "check": c.get("id"), "ok": bool(c.get("ok")), "what": c.get("what"),
                       "detail": "; ".join(f"{k}: {v if not isinstance(v, list) or len(v) <= 6 else str(len(v)) + ' items'}" for k, v in detail.items())})
    ctx.add("live_checks", checks, src)
    eq = d.get("equivalence_with_in_process") or {}
    live = meta.get("live") or {}
    ctx.add("live_runs", [{**base, "passed": bool(d["verdict"].get("passed")), "checks_passed": sum(1 for c in checks if c["ok"]), "checks_total": len(checks),
                           "answers": live.get("client_requests"), "failed_answers": live.get("client_errors"),
                           "decisions_compared": eq.get("decisions_compared"), "decisions_identical": eq.get("decisions_identical"),
                           "digests_compared": eq.get("candidate_digests_compared"), "digests_identical": eq.get("candidate_digests_identical"),
                           "served_versions": ", ".join(d["verdict"].get("served_versions") or []), "approved": len(d["verdict"].get("approved") or []),
                           "refused": len(d["verdict"].get("refused") or []), "wall_min": round(_f(live.get("wall_s")) / 60, 1) if _f(live.get("wall_s")) else None,
                           "publisher": meta.get("publisher")}], src)
    if base["evidence"] != "toy":
        bstream = {"experiment": base["experiment"], "run": base["run"], "transport": base["transport"], "seed": base["seed"],
                   "dataset": ctx.label("dataset", "huffpost"), "hardware": base["hardware"]}
        for arm, s in (d.get("all_policies") or {}).items():
            ctx.add("stream_arms", [_arm_row(ctx, {**bstream, "evidence": _evidence_for_arm(ctx, bstream, arm, 1)}, arm, s)], src)
        pq = d.get("publisher_quality") or {}
        if pq.get("series") and meta.get("publisher"):
            ctx.add("stream_series", _series_rows(ctx, {**bstream, "evidence": "single seed"}, meta["publisher"], pq["series"]), src)
    return True


def ex_client_log(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.name != "client.jsonl":
        return False
    rows = ctx.json(sf)
    if not rows or not isinstance(rows[0], dict) or "version_header" not in rows[0]:
        return False
    src = ctx.claim(sf, "live client log")
    meta = _run_meta(ctx, sf)
    t0 = _f(rows[0].get("t")) or 0.0
    segs: List[Row] = []
    for r in rows:
        v = r.get("version_header") or r.get("version_body")
        t = (_f(r.get("t")) or t0) - t0
        ok = r.get("status") == 200
        if segs and segs[-1]["version"] == v:
            s = segs[-1]
            s["answers"] += 1
            s["failed"] += 0 if ok else 1
            s["end_min"] = round(t / 60, 3)
            s["mismatched"] += 0 if r.get("version_header") == r.get("version_body") else 1
        else:
            segs.append({"experiment": _experiment(ctx, sf, meta), "run": _run_name(sf), "seed": meta.get("seed"), "evidence": _run_evidence(ctx, sf, meta),
                         "version": v, "segment": len(segs) + 1, "start_min": round(t / 60, 3), "end_min": round(t / 60, 3), "answers": 1,
                         "failed": 0 if ok else 1, "mismatched": 0 if r.get("version_header") == r.get("version_body") else 1})
    ctx.add("live_versions", segs, src)
    ctx.add("live_latency", [_latency_row(rows, {k: segs[0][k] for k in ("experiment", "run", "seed", "evidence")})], src)
    return True


def _percentile(ordered: List[float], q: float) -> float:
    """Linear interpolation between the two nearest ranks (the usual default)."""
    at = (len(ordered) - 1) * q
    low = int(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


def _latency_row(rows: List[Row], base: Row, around: int = 20) -> Row:
    """Response times of one client log: every answered request, its percentiles, and the requests around each version change."""
    ok = [(r, _f(r.get("latency_ms"))) for r in rows if r.get("status") == 200]
    ok = [(r, v) for r, v in ok if v is not None]
    ordered = sorted(v for _, v in ok)
    version = [r.get("version_header") or r.get("version_body") for r, _ in ok]
    changes = [{"version": version[i], "before": [round(v, 1) for _, v in ok[max(0, i - around):i]], "after": [round(v, 1) for _, v in ok[i:i + around]]}
               for i in range(1, len(ok)) if version[i] != version[i - 1]]
    at = {name: round(_percentile(ordered, q), 1) if ordered else None for name, q in (("p50", .5), ("p95", .95), ("p99", .99))}
    return {**base, "n": len(ordered), **at, "values": [round(v, 1) for _, v in ok], "changes": changes}


# ---------------------------------------------------------------------------------------------------------- measured checks (memory, evaluation integrity)

def ex_suite(ctx: Ctx, sf: SourceFile) -> bool:
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or "suite" not in d:
        return False
    suite = d["suite"]
    if suite == "probe_estimate":
        src = ctx.claim(sf, "memory probe")
        when = "before the padded-length fix" if "before" in sf.name else "current estimator"
        rows = [{"source": "CPU probe (real steps)", "estimator": when, "model_label": ctx.label("model", r.get("model")), "device": d.get("device", "cpu").upper(),
                 "variant": "response-only head" if r.get("response_only_head") else "full head", "predicted_gb": _f(r.get("predicted_gb")),
                 "measured_gb": _f(r.get("measured_gb")), "ratio": (_f(r.get("predicted_gb")) / _f(r.get("measured_gb"))) if _f(r.get("measured_gb")) else None}
                for r in d.get("rows") or [] if r.get("status") == "ok"]
        ctx.add("memory_fit", rows, src)
        return True
    if suite == "run10_truncation_check":
        src = ctx.claim(sf, "truncation check")
        rows = [
            {"check": "IMDb run10 adapter, all 4,000 rows", "variant": "right truncation (v1 evaluator)", "accuracy": _f(d.get("accuracy_if_v1_truncation")), "n": d.get("n")},
            {"check": "IMDb run10 adapter, all 4,000 rows", "variant": "left truncation (fixed)", "accuracy": _f(d.get("accuracy_left_truncation_all")), "n": d.get("n")},
            {"check": "only reviews longer than the context", "variant": "right truncation (v1 evaluator)", "accuracy": _f(d.get("accuracy_right_truncation_long_rows")), "n": d.get("n_long_rows")},
            {"check": "only reviews longer than the context", "variant": "left truncation (fixed)", "accuracy": _f(d.get("accuracy_left_truncation_long_rows")), "n": d.get("n_long_rows")},
        ]
        for r in rows:
            r["v1_reported"] = _f(d.get("v1_csv_accuracy"))
        ctx.add("eval_truncation", [r for r in rows if r["accuracy"] is not None], src)
        return True
    if suite == "text_metric_crosscheck":
        src = ctx.claim(sf, "metric cross-check")
        rows = []
        for lvl, v in (d.get("levels") or {}).items():
            for m in ("bleu", "chrf"):
                if _f(v.get(f"{m}_mine")) is not None:
                    rows.append({"corruption": _f(lvl), "metric": m.upper() if m == "bleu" else "chrF", "ours": _f(v.get(f"{m}_mine")),
                                 "reference": _f(v.get(f"{m}_sacrebleu")), "max_abs_diff_pair": _f(v.get(f"{m}_max_abs_diff_single_pair")),
                                 "reference_impl": f"sacreBLEU {d.get('sacrebleu', '')}".strip(), "n": d.get("n_per_level")})
        ctx.add("metric_crosscheck", rows, src)
        return True
    if suite == "gate_operating_characteristics":
        src = ctx.claim(sf, "gate simulation")
        a = d.get("assumptions") or {}
        rows = [{"mode": r.get("mode"), "n": r.get("n"), "true_diff": _f(r.get("true_diff")), "promote_rate": _f(r.get("promote_rate")), "reps": r.get("reps"),
                 "margin": _f(r.get("margin")), "evidence": "simulation", "incumbent_acc": _f(a.get("incumbent_accuracy"))} for r in d.get("rows") or []]
        ctx.add("gate_simulation", rows, src)
        return True
    return False


# ---------------------------------------------------------------------------------------------------------- credibility tests with their own result shapes

def _done(ctx: Ctx, sf: SourceFile, kind: str) -> Optional[Row]:
    """A finished, full-size campaign result of ``kind``; None for anything else (a rehearsal stays a generic table)."""
    if sf.ext != ".json":
        return None
    d = ctx.json(sf)
    if not isinstance(d, dict) or d.get("kind") != kind or d.get("status") != "ok" or d.get("quick"):
        return None
    return d


def ex_clean_stream(ctx: Ctx, sf: SourceFile) -> bool:
    """Continual updating against never updating on an undamaged stream (infinitune/credibility/clean_stream.py)."""
    d = _done(ctx, sf, "clean_stream")
    if d is None:
        return False
    src = ctx.claim(sf, "clean-stream test")
    prereg = str(d.get("prereg_sha256") or (d.get("config") or {}).get("prereg_sha256") or "")
    for seed, res in (d.get("per_seed") or {}).items():
        base = {"prereg": prereg[:12], "seed": int(seed) if str(seed).isdigit() else seed}
        arms = [{**base, "arm": a, "served_acc": _f(x.get("mean_served_acc")), "updates": x.get("promotions"), "refused": x.get("refusals"), "n_checks": x.get("n_checks")}
                for a, x in (res.get("arms") or {}).items()]
        ctx.add("drift_arms", arms, src, key=lambda r: (r["prereg"], r["seed"], r["arm"]))
        diffs = [{**base, "pair": k, "diff": _f(x.get("mean_diff")), "lo": _f(x.get("lo")), "hi": _f(x.get("hi"))} for k, x in (res.get("diffs") or {}).items()]
        ctx.add("drift_diffs", diffs, src, key=lambda r: (r["prereg"], r["seed"], r["pair"]))
        series = [{**base, "arm": a, "step": p.get("step"), "date": p.get("clock"), "acc": _f(p.get("acc"))} for a, pts in (res.get("series") or {}).items() for p in pts or []]
        ctx.add("drift_series", series, src, key=lambda r: (r["prereg"], r["seed"], r["arm"], r["step"]))
    hyps = []
    for hid, h in (d.get("hypotheses") or {}).items():
        if not isinstance(h, dict):
            continue
        hyps.append({"prereg": prereg[:12], "id": hid, "rule": h.get("rule"), "holds": h.get("holds"), "primary": hid == "K1"})
    ctx.add("drift_hypotheses", hyps, src, key=lambda r: (r["prereg"], r["id"]))
    return True


def ex_clean_stream_posthoc(ctx: Ctx, sf: SourceFile) -> bool:
    """The checks done after that result was seen (infinitune/credibility/clean_stream_posthoc.py)."""
    d = _done(ctx, sf, "clean_stream_posthoc")
    if d is None:
        return False
    src = ctx.claim(sf, "clean-stream post-hoc checks")
    prereg = str(d.get("prereg_sha256") or "")[:12]
    rows = []
    for seed, res in (d.get("per_seed") or {}).items():
        for pair, x in (res.get("pairs") or {}).items():
            once = (x.get("headlines_resampled") or {}).get("mean_over_checks") or {}
            anchor = (res.get("anchor") or {}).get(pair.split("-")[0]) or []
            rows.append({"prereg": prereg, "seed": int(seed) if str(seed).isdigit() else seed, "pair": pair, "diff": _f(x.get("as_registered")),
                         "lo": _f(once.get("lo")), "hi": _f(once.get("hi")), "diff_categories_equal": _f((x.get("categories_equal") or {}).get("mean_over_checks")),
                         "old_news_first": _f(anchor[0].get("acc")) if anchor else None, "old_news_last": _f(anchor[-1].get("acc")) if anchor else None})
    ctx.add("drift_posthoc", rows, src, key=lambda r: (r["prereg"], r["seed"], r["pair"]))
    return True


def ex_propagation(ctx: Ctx, sf: SourceFile) -> bool:
    """How long an approved update took to reach the server (infinitune/credibility/propagation.py)."""
    d = _done(ctx, sf, "propagation")
    if d is None or not d.get("available", True):
        return False
    src = ctx.claim(sf, "delivery timing")
    total, sent, loaded = (d.get(k) or {} for k in ("end_to_end_s", "transport_s", "load_s"))
    check = d.get("verification") or {}
    checks = check.get("checks") or []
    ctx.add("propagation", [{"swaps": d.get("n_promotions"), "p50_s": _f(total.get("p50")), "p95_s": _f(total.get("p95")), "max_s": _f(total.get("max")),
                             "send_p50_s": _f(sent.get("p50")), "load_p50_s": _f(loaded.get("p50")), "limit_s": _f((d.get("config") or {}).get("p95_limit_s")),
                             "requests": d.get("client_requests"), "failed": d.get("client_failed"), "checks_passed": sum(1 for c in checks if c.get("ok")),
                             "checks_total": len(checks), "passed": d.get("passed")}], src, key=lambda r: (r["swaps"], r["p50_s"], r["requests"]))
    return True


def ex_alpaca_judge(ctx: Ctx, sf: SourceFile) -> bool:
    """A judge model's choice between the tuned and untuned answer, asked in both orders (infinitune/credibility/alpaca_judge.py)."""
    d = _done(ctx, sf, "alpaca_judge")
    if d is None or not d.get("summary"):
        return False
    src = ctx.claim(sf, "judged answers")
    s, cfg = d["summary"], d.get("config") or {}
    lo, hi = _ci(s.get("tuned_share_ci95"))
    ctx.add("judged_answers", [{"preset": cfg.get("preset"), "judge": cfg.get("judge_model"), "seed": d.get("seed"), "prompts": s.get("n_prompts"), "tuned_wins": s.get("tuned_wins"),
                                "base_wins": s.get("base_wins"), "ties": s.get("ties"), "inconsistent": s.get("inconsistent"), "decisive": s.get("decisive"),
                                "tuned_share": _f(s.get("tuned_share_of_decisive")), "lo": lo, "hi": hi, "consistency": _f(s.get("position_consistency")),
                                "reliable": s.get("judge_reliable"), "verdict": s.get("verdict")}], src, key=lambda r: (r["preset"], r["judge"], r["seed"]))
    return True


def ex_fit_accuracy(ctx: Ctx, sf: SourceFile) -> bool:
    """The memory estimate against measured peaks on settings it was not fitted to (infinitune/credibility/fit_accuracy.py)."""
    if sf.ext != ".json":
        return False
    d = ctx.json(sf)
    if not isinstance(d, dict) or d.get("kind") != "fit_accuracy" or d.get("quick") or d.get("status") != "ok":
        return False
    src = ctx.claim(sf, "memory estimate test")
    a = d.get("analysis") or {}
    rule = (a.get("rules") or {}).get("F1") or {}
    held_out = [r for r in (d.get("rows") or {}).get("held_out") or [] if r.get("status") == "ok"]
    ctx.add("fit_accuracy", [{"device": ctx.label("hardware", _short_gpu(((d.get("machine") or {}).get("device") or {}).get("name"))), "settings_tested": len(held_out),
                              "median_rel_error": _f(rule.get("value")), "met": rule.get("met"), "verdict": a.get("verdict")}], src)
    return True


_CURVE_DATASETS = {"imdb": "IMDb", "yelp": "Yelp"}


def ex_gate_curve(ctx: Ctx, sf: SourceFile) -> bool:
    """The safety check against seven amounts of label damage on two datasets, judged by rules fixed before the run (infinitune/credibility/gate_curve.py)."""
    d = _done(ctx, sf, "gate_curve")
    if d is None or not d.get("curves") or not d.get("rules"):
        return False
    src = ctx.claim(sf, "safety-check damage curve")
    cfg = d.get("config") or {}
    common = {"n_eval": cfg.get("n_eval"), "reps": cfg.get("reps"), "margin": _f(cfg.get("margin")),
              "hardware": _hardware(ctx, (d.get("environment") or {}).get("gpu"), d.get("device"))}
    levels = []
    for ds, rows in d["curves"].items():
        for i, r in enumerate(rows or []):
            lo, hi = _ci(r.get("ci95"))
            flipped = _f(r.get("flipped"))
            levels.append({**common, "dataset": _CURVE_DATASETS.get(ds, ds), "level": r.get("level"), "level_order": i, "flipped": flipped,
                           "damage": "No damage" if not flipped else f"{100 * flipped:.0f}% of labels wrong", "cycles": r.get("cycles"), "promoted": r.get("promoted"),
                           "promote_rate": _f(r.get("promote_rate")), "promote_lo": lo, "promote_hi": hi, "mean_delta": _f(r.get("mean_delta"))})
    ctx.add("curve_levels", levels, src, key=lambda r: (r["dataset"], r["level"], r["promoted"], r["cycles"], r["mean_delta"]))
    rules = []
    for rid, rule in d["rules"].items():
        for ds, x in (rule.get("per_dataset") or {}).items():
            value = x.get("value")
            rules.append({"id": rid, "rule": rule.get("rule"), "dataset": _CURVE_DATASETS.get(ds, ds), "met": bool(x.get("met")), "all_met": bool(rule.get("met")),
                          "value": _f(value) if not isinstance(value, dict) else None,
                          "crossing": _f((d.get("crossings") or {}).get(ds))})
    ctx.add("curve_rules", rules, src, key=lambda r: (r["id"], r["dataset"], r["met"], r["value"], r["crossing"]))
    return True


def ex_e2e_repro(ctx: Ctx, sf: SourceFile) -> bool:
    """A published LoRA result trained and scored again on the paper's own data (infinitune/credibility/e2e_repro.py)."""
    d = _done(ctx, sf, "e2e_repro")
    if d is None:
        return False
    cfg = d.get("config") or {}
    paper, limits = cfg.get("paper") or {}, cfg.get("rules") or {}
    rows = []
    for r in d.get("runs") or []:
        tuned, base = r.get("tuned") or {}, r.get("base") or {}
        if r.get("status") != "ok" or _f(tuned.get("bleu_multi_ref")) is None:
            continue
        rows.append({"seed": r.get("seed"), "bleu": _f(tuned.get("bleu_multi_ref")), "bleu_case_sensitive": _f(tuned.get("bleu_multi_ref_case_sensitive")),
                     "rouge_l": _f(tuned.get("rouge_l_best_of_refs")), "base_bleu": _f(base.get("bleu_multi_ref")), "verdict": (r.get("verdict") or {}).get("label"),
                     "n_items": r.get("n_eval_mrs"), "paper_bleu": _f(paper.get("bleu")), "paper_source": paper.get("source"),
                     "reproduced_within": _f(limits.get("reproduced_within")), "close_within": _f(limits.get("close_within"))})
    if not rows:
        return False
    src = ctx.claim(sf, "published-result check")
    ctx.add("repro_runs", rows, src, key=lambda r: (r["seed"], r["bleu"]))
    ctx.add("repro_differences", [{"difference": x} for x in cfg.get("deviations") or []], src, key=lambda r: r["difference"])
    return True


def ex_loadtest(ctx: Ctx, sf: SourceFile) -> bool:
    """Requests per second within a latency limit, per server, and adapter swaps while requests run (infinitune/bench/load_study.py)."""
    d = _done(ctx, sf, "loadtest")
    if d is None or not d.get("engines"):
        return False
    src = ctx.claim(sf, "load test")
    cfg = d.get("config") or {}
    hw = _hardware(ctx, (d.get("environment") or {}).get("gpu"), d.get("device"))
    common = {"hardware": hw, "limit_ms": _f(cfg.get("slo_p95_ms")), "max_tokens": cfg.get("max_tokens"), "simulated": False,
              "model_label": ctx.label("model", (d.get("adapters") or {}).get("base_model"))}
    paths, levels, swaps = [], [], []
    for e in d["engines"]:
        engine = e.get("engine")
        if e.get("simulated") or engine == "simulated":
            continue
        head = {**common, "engine": engine, "version": e.get("version")}
        if e.get("status") != "ok":
            paths.append({**head, "path": "-", "status": e.get("status"), "reason": str(e.get("reason") or "")[:400]})
            continue
        for path, sw in (e.get("paths") or {}).items():
            paths.append({**head, "path": path, "status": "ok", "max_qps": _f(sw.get("max_qps_at_slo")), "saturated": sw.get("saturated"),
                          "infeasible": sw.get("infeasible"), "unloaded_ms": _f(sw.get("unloaded_latency_ms"))})
            for lv in sw.get("levels") or []:
                lat = lv.get("latency_ms") or {}
                levels.append({"engine": engine, "path": path, "qps": _f(lv.get("qps")), "achieved_qps": _f(lv.get("achieved_qps")), "p50_ms": _f(lat.get("p50")),
                               "p95_ms": _f(lat.get("p95")), "ttft_p95_ms": _f((lv.get("ttft_ms") or {}).get("p95")), "error_rate": _f(lv.get("error_rate")),
                               "result": (lv.get("slo") or {}).get("verdict")})
        swap = e.get("swap")
        if swap:
            a = swap.get("analysis") or {}
            if swap.get("status") != "ok" or not a:
                swaps.append({**head, "status": swap.get("status"), "reason": str(swap.get("reason") or "")[:400]})
                continue
            p95, load, rules = a.get("latency_p95_ms") or {}, a.get("load_ms") or {}, a.get("rules") or {}
            swaps.append({**head, "status": "ok", "qps": _f((swap.get("spec") or {}).get("qps")), "swaps": load.get("n"), "p95_steady_ms": _f(p95.get("steady")),
                          "p95_during_ms": _f(p95.get("during_swaps")), "p95_outside_ms": _f(p95.get("outside_swaps")), "failed": a.get("failed_requests"),
                          "load_p50_ms": _f(load.get("p50")), "load_p95_ms": _f(load.get("p95")), "passed": bool(a.get("passed")),
                          **{k.lower(): bool((rules.get(k) or {}).get("met")) for k in ("S1", "S2", "S3", "S4")},
                          "p95_ratio": _f((rules.get("S2") or {}).get("value")),
                          "requests": (a.get("requests") or {}).get("swapping")})
    ctx.add("serving_paths", paths, src, key=lambda r: (r["engine"], r["path"], r["status"], r.get("max_qps"), r.get("unloaded_ms")))
    ctx.add("serving_levels", levels, src, key=lambda r: (r["engine"], r["path"], r["qps"], r["p95_ms"], r["achieved_qps"]))
    ctx.add("serving_swaps", swaps, src, key=lambda r: (r["engine"], r["status"], r.get("p95_during_ms"), r.get("failed")))
    return True


EXTRACTORS: List[Tuple[str, Callable[[Ctx, SourceFile], bool]]] = [
    ("ledger", ex_ledger),                     # first: its rows win the de-duplication over loose result.json copies
    ("gate cycles", ex_gate_cycles),
    ("throughput", ex_throughput),
    ("classical baselines", ex_classical_baselines),
    ("gate-in-stream results", ex_stream_results),
    ("clean-stream test", ex_clean_stream),
    ("clean-stream post-hoc checks", ex_clean_stream_posthoc),
    ("delivery timing", ex_propagation),
    ("judged answers", ex_alpaca_judge),
    ("memory estimate test", ex_fit_accuracy),
    ("safety-check damage curve", ex_gate_curve),
    ("published-result check", ex_e2e_repro),
    ("load test", ex_loadtest),
    ("live verification", ex_live_verification),
    ("stream damage windows", ex_stream_windows),
    ("drift probe", ex_drift_probe),
    ("speed probe", ex_speed_profile),
    ("gate decisions", ex_stream_decisions),
    ("live client log", ex_client_log),
    ("measured suite", ex_suite),
    ("bench result", ex_bench_result),
]


_DECISION_COUNTS = ("promotions", "refusals", "harmful_promoted", "harmful_total", "good_refused", "good_total")


def mark_duplicate_arms(ctx: Ctx) -> None:
    """A Kafka run that repeats an in-process run of the same experiment, seed and arm with the same decisions is the same result
    delivered another way, not another result: ``duplicate_of`` names the run it repeats."""
    arms = ctx.tables.get("stream_arms", [])
    originals = {(r["experiment"], r["seed"], r["arm"]): r for r in arms if r["transport"] == "in-process"}
    for r in arms:
        o = originals.get((r["experiment"], r["seed"], r["arm"])) if r["transport"] == "kafka" else None
        same = (o is not None and all(o.get(k) == r.get(k) for k in _DECISION_COUNTS) and o.get("served_acc") is not None
                and r.get("served_acc") is not None and math.isclose(o["served_acc"], r["served_acc"], abs_tol=1e-9))
        r["duplicate_of"] = o["run"] if same else None


def derive(ctx: Ctx) -> None:
    """Columns that need more than one row: how many seeds back a benchmark preset, and the static memory check."""
    runs = ctx.tables.get("finetune_runs", [])
    newest: Dict[Tuple[Any, ...], Row] = {}       # the same preset, setting and seed run again replaces the earlier run in every summary
    for r in sorted(runs, key=lambda r: (str(r.get("ingested_at") or ""), str(r.get("entry_id") or ""))):
        newest[(r["preset"], r["protocol"], r["config_key"], r["seed"], r["quick"])] = r
    for r in runs:
        r["superseded"] = newest[(r["preset"], r["protocol"], r["config_key"], r["seed"], r["quick"])] is not r
    seeds: Dict[Tuple[str, str], set] = {}
    for r in runs:
        if r["kind"] == "default":
            seeds.setdefault((r["preset"], r["protocol"]), set()).add(r["seed"])
    defaults = {(r["preset"], r["protocol"], r["seed"], r["hardware"]): r for r in runs if r["kind"] == "default"}
    for r in runs:
        ref = defaults.get((r["preset"], r["protocol"], r["seed"], r["hardware"])) if r["kind"] == "ablation" else None
        r["default_tuned"] = ref["tuned"] if ref else None
        r["diff_from_default"] = (r["tuned"] - ref["tuned"]) if ref and r.get("tuned") is not None and ref.get("tuned") is not None else None
        same = [x["tuned"] for x in runs if x["kind"] == "default" and not x["superseded"] and x["preset"] == r["preset"] and x["protocol"] == r["protocol"] and x.get("tuned") is not None]
        r["seed_sd"] = statistics.stdev(same) if len(same) >= 2 else None
    for r in runs:
        n = len(seeds.get((r["preset"], r["protocol"]), ()))
        r["seeds_in_preset"] = n
        r["evidence"] = "smoke" if r["kind"] == "quick" else ("single seed" if r["kind"] == "ablation" or n < 3 else f"{n} seeds")
    for name in ("speed_variants", "gate_batch", "drift_probe", "throughput", "eval_truncation", "metric_crosscheck"):
        for r in ctx.tables.get(name, []):
            r.setdefault("evidence", "single seed" if name not in ("metric_crosscheck",) else "deterministic check")
    ledger_memory_rows(ctx)
    for r in ctx.tables.get("memory_fit", []):
        r.setdefault("evidence", "single seed")
    mark_duplicate_arms(ctx)


def ledger_memory_rows(ctx: Ctx) -> None:
    """Static fit estimate vs measured peak GPU memory, from benchmark runs that recorded both."""
    rows = []
    for r in ctx.tables.get("finetune_runs", []):
        if r.get("predicted_peak_gb") and r.get("peak_gpu_gb") and not r.get("quick") and r.get("kind") == "default" and r.get("seed") == 42:
            rows.append({"source": "static estimate vs Colab run", "estimator": "static estimate (before any probe)", "model_label": r["model_label"],
                         "device": r["hardware"], "variant": r["preset"], "predicted_gb": r["predicted_peak_gb"], "measured_gb": r["peak_gpu_gb"],
                         "ratio": r["predicted_peak_gb"] / r["peak_gpu_gb"], "_src": r["_src"], "protocol": r["protocol"]})
    # one row per preset: the newest protocol wins
    best: Dict[str, Row] = {}
    for r in rows:
        if r["variant"] not in best or r["protocol"] == "v2":
            best[r["variant"]] = r
    ctx.tables.setdefault("memory_fit", []).extend(best.values())
