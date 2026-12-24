"""One summary and one verdict per test, computed from the bundle's tables (``bundle["tests"]``).

What a test is called, which baseline it is judged against and which sentences it gets are data in ``tests.yaml``; the rules that
choose a verdict are here, one function per kind. Nothing here reads a file: the input is the tables the extractors built.

Placeholders in sentences are filled from computed values. A value that is missing drops a point, and turns a summary into the
generic "not measured" one, so that no sentence is ever shown with a hole in it.
"""

from __future__ import annotations

import math
import re
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

Row = Dict[str, Any]
Tables = Dict[str, List[Row]]

PLACEHOLDER = re.compile(r"\{([a-z0-9_]+)\}")
_SETTING_ORDER = ("lora_r", "learning_rate", "max_steps", "label_masking")


# ---------------------------------------------------------------------------------------------------------- formatting

def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v) if math.isfinite(v) else None


def fmt(v: Optional[float], kind: str) -> Optional[str]:
    """The text of one value: percent "91.8%", dec3 "0.516", dec2 "1.38", int "2,808". None stays None."""
    if v is None:
        return None
    if kind == "percent":
        out = f"{v * 100:.1f}%"
    elif kind == "dec1":
        out = f"{v:.1f}"
    elif kind == "dec3":
        out = f"{v:.3f}"
    elif kind == "dec2":
        out = f"{v:.2f}"
    elif kind == "int":
        out = f"{v:,.0f}"
    else:
        out = f"{v:g}"
    return out.replace("-", "−")


def fmt_diff(v: Optional[float], kind: str, signed: bool = False) -> Optional[str]:
    """A difference between two values of a metric: percentages are written in points."""
    if v is None:
        return None
    if kind == "percent":
        body, unit = f"{abs(v) * 100:.1f}", " points"
    else:
        body, unit = (fmt(abs(v), kind) or ""), ""
    sign = ("+" if v > 0 else "−" if v < 0 else "") if signed else ""
    return sign + body + unit


def fill(template: str, values: Dict[str, Optional[str]], strict: bool = False) -> Optional[str]:
    """``template`` with its placeholders filled, or None when one of them has no value. ``strict`` raises on a name nobody computes."""
    missing = False

    def sub(m: "re.Match[str]") -> str:
        nonlocal missing
        name = m.group(1)
        if name not in values:
            if strict:
                raise KeyError(f"unknown placeholder {{{name}}} in {template!r}")
            missing = True
            return ""
        if values[name] is None:
            missing = True
            return ""
        return str(values[name])

    out = PLACEHOLDER.sub(sub, template)
    return None if missing else out


def _mean(xs: List[Optional[float]]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _srcs(rows: List[Row]) -> List[int]:
    return sorted({r["_src"] for r in rows if "_src" in r})


def _bar(role: str, label: str, value: Optional[float], kind: str, rows: List[Row], n_runs: Optional[int] = None, text: Optional[str] = None) -> Optional[Row]:
    if value is None:
        return None
    return {"role": role, "label": label, "value": value, "text": text or fmt(value, kind), "n_runs": n_runs, "src": _srcs(rows)}


def _count(k: int, n: int) -> str:
    return f"{k:,} of {n:,}"


def _result(verdict: str = "not_measured", why: str = "", one_run: bool = False, **extra: Any) -> Row:
    return {"verdict": verdict, "why": why, "one_run": one_run, "values": {}, "bars": [], "rows": [], **extra}


# ---------------------------------------------------------------------------------------------------------- model quality tests

def _setting_label(key: str, value: Any, labels: Dict[str, str]) -> str:
    template = labels.get(f"{key}={value}") or labels.get(key)  # a label for one value wins over the label for the setting
    return template.replace("{value}", str(value)) if template else f"{key}={value}"


def _latest(rows: List[Row]) -> List[Row]:
    """One run per configuration and seed: the newest ledger entry wins."""
    best: Dict[Any, Row] = {}
    for r in sorted(rows, key=lambda r: (str(r.get("ingested_at") or ""), str(r.get("entry_id") or ""))):
        best[(r.get("config_key"), r.get("seed"))] = r
    return list(best.values())


def _full_size(tables: Tables, task: str) -> List[Row]:
    return [r for r in tables.get("finetune_runs", []) if r.get("task") == task and not r.get("quick") and r.get("protocol") == "v2" and _num(r.get("tuned")) is not None]


def _eval_runs(tables: Tables, task: str, preset: Optional[str] = None) -> Any:
    """The full-size runs of the newest protocol as ``(comparable, others)``: those scored like the newest default run (same test items,
    same scorer), and those that were not. A configuration made only of the second kind is shown, but never compared. ``preset`` keeps
    a test to one model: runs of a larger model on the same task are a different experiment and must not be averaged in."""
    rows = [r for r in _full_size(tables, task) if preset is None or r.get("preset") in (None, preset)]
    defaults = [r for r in rows if r.get("config_key") == "default"]
    if not defaults:
        return [], []
    newest = max(defaults, key=lambda r: str(r.get("ingested_at") or ""))
    key = (newest.get("eval_sha"), newest.get("scorer_version"))
    same = [r for r in rows if (r.get("eval_sha"), r.get("scorer_version")) == key]
    known = {r.get("config_key") for r in same}
    return _latest(same), _latest([r for r in rows if r.get("config_key") not in known])


def _triple(r: Row, name: str) -> Optional[List[Optional[float]]]:
    return None if _num(r.get(name)) is None else [r.get(name), r.get(name + "_lo"), r.get(name + "_hi")]


def _larger_models(tables: Tables, task: str, preset: Optional[str], kind: str, skip: tuple = ()) -> Dict[str, Optional[str]]:
    """What the other models tried on the same task did. ``larger`` is set only when none of them beat its prompted starting point."""
    of: Dict[str, List[Row]] = {}
    for r in _full_size(tables, task):
        if preset and r.get("preset") not in (None, preset, *skip) and r.get("config_key") == "default":
            of.setdefault(r["preset"], []).append(r)
    said, gained, used = [], False, []
    for name in sorted(of):
        runs = _latest(of[name])
        before, after = _mean([_num(r.get("base_fewshot")) for r in runs]), _mean([_num(r.get("tuned")) for r in runs])
        lows = [_num(r.get("delta_fewshot_lo")) for r in runs]
        if before is None or after is None or any(x is None for x in lows):
            return {"larger": None, "larger_rows": []}
        gained = gained or all(x > 0 for x in lows)
        said.append(f"{runs[0].get('model_label') or name} scored {fmt(before, kind)} prompted and {fmt(after, kind)} fine-tuned")
        used += runs
    return {"larger": ". ".join(said) + "." if said and not gained else None, "larger_rows": used}


def _judged(defn: Row, tables: Tables, seeds: set) -> Optional[Row]:
    """A judge model's comparison of the two answers, when the test names one and a reliable result for one of its runs is loaded."""
    spec = defn.get("judge") or {}
    where = spec.get("where") or {}
    rows = [r for r in tables.get(spec.get("table", ""), []) if all(r.get(k) == v for k, v in where.items()) and r.get("reliable") and r.get("seed") in seeds and r.get("decisive")]
    return rows[-1] if rows else None


def build_eval(defn: Row, tables: Tables, references: Row, setting_labels: Dict[str, str]) -> Row:
    metric = defn.get("metric") or {}
    kind = metric.get("format", "dec3")
    match = defn.get("match") or {}
    task, preset = match.get("task", defn["id"]), match.get("preset")
    runs, others = _eval_runs(tables, task, preset)
    default = sorted((r for r in runs if r.get("config_key") == "default"), key=lambda r: r.get("seed") or 0)
    if not default:
        return _result(why="no full-size run of the current protocol")

    use_fewshot = defn.get("main_baseline", "base_fewshot") == "base_fewshot" and all(_num(r.get("base_fewshot")) is not None for r in default)
    base_field, delta = ("base_fewshot", "delta_fewshot") if use_fewshot else ("base", "delta_base")
    tuned = _mean([_num(r.get("tuned")) for r in default])
    base_vals = [v for v in (_num(r.get(base_field)) for r in default) if v is not None]
    prompted = _mean(base_vals)
    # the stored paired interval is on a score where higher is better (for loss it is the negative loss)
    paired = [(r, _num(r.get(delta + "_lo")), _num(r.get(delta + "_hi"))) for r in default]
    paired = [p for p in paired if p[1] is not None and p[2] is not None]
    seeds = {r.get("seed") for r in default}
    shots = next((r["settings"].get("few_shot_k") for r in default if isinstance(r.get("settings"), dict) and r["settings"].get("few_shot_k")), None)

    simple_def = defn.get("simple_baseline") or {}
    simple_rows: List[Row] = []
    comparisons: List[Row] = []
    if simple_def:
        where = simple_def.get("where") or {}
        simple_rows = [r for r in tables.get(simple_def.get("table", ""), []) if all(r.get(k) == v for k, v in where.items()) and _num(r.get("accuracy")) is not None]
        systems = {r.get("system") for r in simple_rows}
        comparisons = [c for c in tables.get("classical_vs_tuned", []) if c.get("baseline") in systems and c.get("tuned_seed") in seeds and c.get("dataset") == where.get("dataset")]
    simple_vals = [_num(r.get("accuracy")) for r in simple_rows]
    simple = _mean(simple_vals)
    ties = {c.get("tuned_seed") for c in comparisons if _num(c.get("delta_lo")) is None or c["delta_lo"] <= 0}

    if len(paired) < len(default):
        verdict, why = "not_measured", "no paired interval against the starting model for every run"
    elif metric.get("proxy"):
        verdict, why = "proxy_only", "the metric is an indirect measure"
    elif all(hi < 0 for _, _, hi in paired):
        verdict, why = "clear_loss", "every run is clearly worse than the baseline"
    elif not all(lo > 0 for _, lo, _ in paired):
        verdict, why = "no_clear_change", "not every run is clearly better than the baseline"
    elif simple is not None and ties:
        verdict, why = "matched_by_simple", "in at least one run the difference from the simple baseline is not clearly above zero"
    else:
        verdict, why = "clear_gain", "every run is clearly better than the baseline" + ("" if comparisons else "; no simple baseline has been compared")

    deltas = [_num(r.get(delta)) for r in default]
    deltas = [d for d in deltas if d is not None]
    # smallest change noticed 80% of the time at 5% two-sided: 2.8 standard errors, the error taken from the stored 95% intervals
    smallest = _mean([2.8 * (hi - lo) / (2 * 1.959963984540054) for _, lo, hi in paired])
    tuned_vals = [_num(r.get("tuned")) for r in default]
    ref = (references.get(defn.get("reference") or "") or {}).get("value")
    many = len(default) > 1
    values: Dict[str, Optional[str]] = {
        "metric_name": metric.get("label"), "tuned": fmt(tuned, kind), "prompted": fmt(prompted, kind), "simple": fmt(simple, kind),
        "prompted_min": fmt(min(base_vals), kind) if base_vals else None, "prompted_max": fmt(max(base_vals), kind) if base_vals else None,
        "simple_min": fmt(min(simple_vals), kind) if simple_vals else None, "simple_max": fmt(max(simple_vals), kind) if simple_vals else None,
        "simple_rows": fmt((simple_def.get("where") or {}).get("train_rows"), "int"),
        "simple_ties": _count(len(ties), len(seeds)) if ties else None,
        "n_items": fmt(default[0].get("n"), "int"), "n_runs": str(len(default)), "n_runs_many": str(len(default)) if many else None,
        "runs_phrase": f"all {len(default)} runs" if many else "the one run",
        "shots": str(shots) if shots else None,
        "spread": fmt_diff(max(tuned_vals) - min(tuned_vals), kind) if many else None,
        "min_gain": fmt_diff(min(deltas), kind) if deltas else None,
        "delta_min": fmt_diff(min(deltas), kind, signed=True) if deltas else None,
        "delta_max": fmt_diff(max(deltas), kind, signed=True) if deltas else None,
        "smallest": fmt_diff(smallest, kind),
        "direction": None if tuned is None or prompted is None else ("fell" if tuned < prompted else "rose" if tuned > prompted else "stayed"),
        "ref_above_tuned": fmt(ref, kind) if ref is not None and tuned is not None and ref > tuned else None,
        "ref_above_prompted": fmt(ref, kind) if ref is not None and prompted is not None and ref > prompted else None,
    }

    base_label = fill(defn.get("baseline_label") or "Before training", values) or "Before training"
    bars = [_bar("prompt", base_label, prompted, kind, default, len(base_vals)),
            _bar("simple", simple_def.get("label", "Simpler method"), simple, kind, simple_rows) if simple_def else None,
            _bar("tuned", "Fine-tuned", tuned, kind, default, len(default))]

    everything = runs + others
    configs: List[Row] = []
    def order(key: str) -> Any:
        diff = next(r.get("config_diff") or {} for r in everything if r.get("config_key") == key)
        first = next(iter(sorted(diff, key=lambda k: (_SETTING_ORDER.index(k) if k in _SETTING_ORDER else 99, k))), "")
        return (key != "default", _SETTING_ORDER.index(first) if first in _SETTING_ORDER else 99, first, _num(diff.get(first)) or 0.0, key)

    for key in sorted({r.get("config_key") for r in everything}, key=order):
        of_key = sorted((r for r in everything if r.get("config_key") == key), key=lambda r: r.get("seed") or 0)
        diff = of_key[0].get("config_diff") or {}
        label = ", ".join(_setting_label(k, v, setting_labels) for k, v in diff.items()) or "Default"
        differs = None
        if of_key[0] in others:
            differs = "test items" if of_key[0].get("eval_sha") != default[0].get("eval_sha") else "scorer versions"
        configs.append({"key": key, "label": label, "diff": diff, "differs": differs, "runs": [r.get("entry_id") or r.get("variant") for r in of_key]})
    run_map = {(r.get("entry_id") or r.get("variant")): {
        "seed": r.get("seed"), "tuned": _triple(r, "tuned"), "prompted": _triple(r, "base_fewshot"), "zero_shot": _triple(r, "base"), "simple": None,
        "minutes": r.get("wall_min"), "peak_gpu_gb": r.get("peak_gpu_gb"), "hardware": r.get("hardware"), "code": r.get("code"), "has_rows": bool(r.get("has_rows")),
        "config": r.get("settings") or {}, "src": r.get("_src")} for r in everything}

    against_simple = sorted(({"seed": c.get("tuned_seed"), "baseline": c.get("baseline"), "delta": c.get("delta"), "lo": c.get("delta_lo"), "hi": c.get("delta_hi"),
                              "src": c.get("_src")} for c in comparisons), key=lambda c: (c["seed"] or 0, str(c["baseline"])))
    published = defn.get("published") or {}
    cited = [references[k] for k in published.get("refs", []) if k in references]
    said = fill(published.get("text", ""), {k: fmt(references[k]["value"], references[k].get("format", "dec3")) for k in published.get("refs", []) if k in references})
    dates = [str(r.get("ingested_at"))[:10] for r in runs if r.get("ingested_at")]

    larger = _larger_models(tables, task, preset, kind, tuple(defn.get("other_experiments") or []))
    values["larger"] = larger["larger"]
    bars = [b for b in bars if b]
    caption = f"{metric.get('label')}, " + (f"average of {len(default)} runs" if many else "one run")
    one_run = len(default) == 1
    judged = _judged(defn, tables, seeds)
    if judged:          # a direct comparison of the answers outranks the indirect measure
        won, lost, decided = judged["tuned_wins"], judged["base_wins"], judged["decisive"]
        verdict = {"TUNED BETTER": "clear_gain", "BASE BETTER": "clear_loss"}.get(judged.get("verdict"), "no_clear_change")
        why = f"a judge model preferred the fine-tuned answer in {won} of {decided} decided comparisons (95% interval of the share {fmt(judged.get('lo'), 'percent')} to {fmt(judged.get('hi'), 'percent')})"
        values.update({"judge_tuned": str(won), "judge_base": str(lost), "judge_inconsistent": str(judged["inconsistent"]) if judged.get("inconsistent") else None,
                       "judge_prompts": str(judged["prompts"]), "loss_fell": "1" if tuned is not None and prompted is not None and tuned < prompted else None})
        bars = [_bar("prompt", "Before training", lost / decided, "percent", [judged], text=_count(lost, decided)),
                _bar("tuned", "Fine-tuned", won / decided, "percent", [judged], text=_count(won, decided))]
        caption, one_run = f"How often the judge preferred each answer, of {decided} pairs it decided", True
    return _result(verdict, why, one_run=one_run, values=values, bars=bars, rows=everything + simple_rows + larger["larger_rows"] + ([judged] if judged else []), judged=bool(judged),
                   n_items=default[0].get("n"), eval_sha=default[0].get("eval_sha"), scorer_version=default[0].get("scorer_version"),
                   configs=configs, runs=run_map, against_simple=against_simple,
                   published={"text": said, "sources": sorted({c["source"] for c in cited})} if said else None, newest_result=max(dates) if dates else None,
                   caption=caption)


# ---------------------------------------------------------------------------------------------------------- safety check, stream, delivery, speed

def build_gate(defn: Row, tables: Tables) -> Row:
    margin = float(defn.get("margin", 0.0))
    rows = [r for r in tables.get("gate_levels", []) if not r.get("quick") and _num(r.get("margin")) is not None and abs(r["margin"] - margin) < 1e-9]
    levels = defn.get("levels") or {}

    def total(group: str) -> Any:
        of = [r for r in rows if r.get("level") in (levels.get(group) or {}).get("ids", [])]
        return sum(int(r.get("promoted") or 0) for r in of), sum(int(r.get("cycles") or 0) for r in of), of

    (ck, cn, clean), (lk, ln, light), (hk, hn, _), (bk, bn, bad) = total("clean"), total("light"), total("heavy"), total("bad")
    if not cn or not hn:
        return _result(why=f"no study at the margin of {margin:g} with both clean and damaged updates")
    studies = {r.get("study") for r in rows}
    verdict = "checks_passed" if hk == 0 and ck * 2 >= cn else "no_clear_change"
    why = f"heavily damaged updates accepted: {hk} of {hn}; clean updates accepted: {ck} of {cn}; margin {margin:g}"
    values = {"clean_k": str(ck), "clean_n": str(cn), "clean_refused": str(cn - ck), "light_k": str(lk) if ln else None, "light_n": str(ln) if ln else None,
              "light_slipped": str(lk) if lk else None, "bad_k": str(bk), "bad_n": str(bn), "bad_blocked": str(bn - bk)}
    bars = [_bar("tuned", levels["clean"]["label"], ck / cn, "percent", clean, text=_count(ck, cn)),
            _bar("prompt", levels["light"]["label"], lk / ln, "percent", light, text=_count(lk, ln)) if ln else None,
            _bar("prompt", levels["bad"]["label"], bk / bn, "percent", bad, text=_count(bk, bn))]
    return _result(verdict, why, one_run=len(studies) == 1, values=values, bars=[b for b in bars if b], rows=rows,
                   n_items=rows[0].get("n_eval"), caption=(defn.get("metric") or {}).get("label"))


def build_curve(defn: Row, tables: Tables) -> Row:
    """The safety check against graded label damage. The rules fixed before the run decide the verdict, as the test itself judged them."""
    levels, rules = tables.get("curve_levels", []), tables.get("curve_rules", [])
    latest = max(r["_src"] for r in levels)                  # one run of the study only: two runs are never added up
    levels = [r for r in levels if r["_src"] == latest]
    rules = [r for r in rules if r["_src"] == latest]
    if not levels or not rules:
        return _result(why="no finished study of graded damage")

    def total(low: float, high: float) -> Any:
        of = [r for r in levels if _num(r.get("flipped")) is not None and low <= r["flipped"] <= high]
        return sum(int(r.get("promoted") or 0) for r in of), sum(int(r.get("cycles") or 0) for r in of), of

    (ck, cn, clean), (lk, ln, light), (hk, hn, heavy) = total(0.0, 0.0), total(0.001, 0.2), total(0.2001, 1.0)
    ids = sorted({r["id"] for r in rules})
    missed = [i for i in ids if not all(r["all_met"] for r in rules if r["id"] == i)]
    heavy_blocked = "R2" not in missed
    verdict = "checks_passed" if not missed else "below_target" if heavy_blocked else "clear_loss"
    datasets = sorted({r["dataset"] for r in levels})
    crossings = {r["dataset"]: _num(r.get("crossing")) for r in rules}
    said = "; ".join(f"{ds}: " + (f"about {100 * crossings[ds]:.0f}% wrong labels" if crossings.get(ds) is not None else "no such point found") for ds in datasets)
    plain = (defn.get("text") or {}).get("rules") or {}
    values = {"clean_k": str(ck), "clean_n": str(cn), "clean_refused": str(cn - ck) if cn - ck else None, "light_k": str(lk) if ln else None, "light_n": str(ln) if ln else None,
              "heavy_k": str(hk), "heavy_n": str(hn), "heavy_blocked_n": str(hn - hk), "rules_met": str(len(ids) - len(missed)), "rules_total": str(len(ids)),
              "crossings": said, "missed": "; ".join(plain.get(i, i) for i in missed) if missed else None, "n_datasets": str(len(datasets))}
    labels = defn.get("bar_labels") or {}
    bars = [_bar("tuned", labels.get("clean", "Clean"), ck / cn, "percent", clean, text=_count(ck, cn)) if cn else None,
            _bar("prompt", labels.get("light", "Some damage"), lk / ln, "percent", light, text=_count(lk, ln)) if ln else None,
            _bar("prompt", labels.get("heavy", "Heavy damage"), hk / hn, "percent", heavy, text=_count(hk, hn)) if hn else None]
    why = f"rules fixed before the run: {len(ids) - len(missed)} of {len(ids)} held; margin {levels[0].get('margin'):g}"
    return _result(verdict, why, values=values, bars=[b for b in bars if b], rows=levels + rules, n_items=levels[0].get("n_eval"), caption=(defn.get("metric") or {}).get("label"))


def build_repro(defn: Row, tables: Tables) -> Row:
    """Training and scoring against a published number on the same data. The test's own limits, fixed before the run, decide the verdict."""
    rows = tables.get("repro_runs", [])
    if not rows:
        return _result(why="no finished run on the paper's data")
    latest = max(r["_src"] for r in rows)
    rows = sorted((r for r in rows if r["_src"] == latest), key=lambda r: str(r.get("seed")))
    scores, base = [r["bleu"] for r in rows], [r["base_bleu"] for r in rows if _num(r.get("base_bleu")) is not None]
    paper = rows[0].get("paper_bleu")
    labels = {r.get("verdict") for r in rows}
    verdict = {"REPRODUCED": "reproduced", "CLOSE": "close", "NOT REPRODUCED": "not_reproduced"}.get(next(iter(labels)), "mixed") if len(labels) == 1 else "mixed"
    mean, many = statistics.fmean(scores), len(rows) > 1
    values = {"score": fmt(mean, "dec1"), "paper": fmt(paper, "dec1"), "gap": fmt(abs(paper - mean), "dec1") if paper is not None else None,
              "side": None if paper is None else ("below" if mean < paper else "above"), "lowest": fmt(min(scores), "dec1"), "highest": fmt(max(scores), "dec1"),
              "n_runs": str(len(rows)), "n_runs_many": str(len(rows)) if many else None, "runs_phrase": f"all {len(rows)} runs" if many else "the one run",
              "base": fmt(_mean(base), "dec1"), "n_items": fmt(rows[0].get("n_items"), "int"),
              "limit_close": fmt(rows[0].get("close_within"), "dec1"), "limit_match": fmt(rows[0].get("reproduced_within"), "dec1")}
    bars = [_bar("prompt", "Before training", _mean(base), "dec1", rows, len(base)),
            _bar("simple", "Published", paper, "dec1", rows),
            _bar("tuned", "Fine-tuned here", mean, "dec1", rows, len(rows))]
    why = f"mean BLEU {mean:.1f} against {paper:g} published; per run: " + ", ".join(str(r.get("verdict")).lower() for r in rows)
    return _result(verdict, why, one_run=not many, values=values, bars=[b for b in bars if b], rows=rows, n_items=rows[0].get("n_items"),
                   caption=(defn.get("metric") or {}).get("label") + (f", average of {len(rows)} runs" if many else ", one run"))


def build_serving(defn: Row, tables: Tables) -> Row:
    """Requests per second within the latency limit, and adapter swaps while requests run. Only the batching server (vLLM) decides the verdict."""
    paths = tables.get("serving_paths", [])
    if not paths:
        return _result(why="no load test on a GPU")
    latest = max(r["_src"] for r in paths)
    paths = [r for r in paths if r["_src"] == latest]
    swaps = [r for r in tables.get("serving_swaps", []) if r["_src"] == latest]
    of = lambda engine, path: next((r for r in paths if r.get("engine") == engine and r.get("path") == path and r.get("status") == "ok"), None)
    via, direct, builtin = of("vllm", "via_infinitune"), of("vllm", "direct"), of("peft", "via_infinitune")
    main = via or direct
    if not main:
        failed = next((r for r in paths if r.get("engine") == "vllm"), None)
        return _result(why="the batching server did not run" + (f": {failed.get('reason')}" if failed else ""), rows=paths)

    def rate(r: Optional[Row]) -> Optional[str]:
        if not r or _num(r.get("max_qps")) is None:
            return None
        return ("" if r.get("saturated") else "at least ") + f"{r['max_qps']:g}"

    limit = _num(main.get("limit_ms"))
    swap = next((r for r in swaps if r.get("status") == "ok"), None)
    if all(_num(r.get("max_qps")) is None for r in (via, direct) if r):
        verdict, why = "clear_loss", "no request rate met the latency limit"
    elif not swap:
        verdict, why = "measured", "the swap part did not finish"
    else:
        verdict = "checks_passed" if swap.get("passed") else "swaps_failed"
        why = "swap rules fixed before the run: " + ", ".join(f"{k.upper()} {'held' if swap.get(k) else 'failed'}" for k in ("s1", "s2", "s3", "s4"))
    secs = lambda ms: None if _num(ms) is None else (f"{ms / 1000:g} seconds" if ms >= 1000 else f"{ms:.0f} ms")
    names = (defn.get("text") or {}).get("rules") or {}
    missed = [names.get(k.upper(), k.upper()) for k in ("s1", "s2", "s3", "s4") if swap and not swap.get(k)]
    values = {"rate_via": rate(via), "rate_direct": rate(direct), "rate": rate(main), "limit": secs(limit),
              "builtin_alone": secs((builtin or {}).get("unloaded_ms")) if builtin and builtin.get("infeasible") else None,
              "builtin_rate": rate(builtin), "swaps": fmt((swap or {}).get("swaps"), "int"), "failed": fmt((swap or {}).get("failed"), "int"),
              "p95_during": secs((swap or {}).get("p95_during_ms")), "p95_steady": secs((swap or {}).get("p95_steady_ms")),
              "missed": "; ".join(missed) if missed else None}
    bar_names = defn.get("bar_labels") or {}
    bars = [_bar("tuned", bar_names.get("via", "Through InfiniTune"), _num((via or {}).get("max_qps")), "dec2", [via] if via else [], text=rate(via)),
            _bar("simple", bar_names.get("direct", "Server alone"), _num((direct or {}).get("max_qps")), "dec2", [direct] if direct else [], text=rate(direct))]
    if builtin:
        bars.append(_bar("prompt", bar_names.get("builtin", "Built-in server"), _num(builtin.get("max_qps")) or 0.0, "dec2", [builtin],
                         text=rate(builtin) or "cannot meet the limit"))
    return _result(verdict, why, one_run=True, values=values, bars=[b for b in bars if b], rows=paths + swaps, caption=(defn.get("metric") or {}).get("label"))


def build_stream(defn: Row, tables: Tables) -> Row:
    where = defn.get("where") or {}
    arms = [r for r in tables.get("stream_arms", []) if not r.get("duplicate_of") and r.get("transport") == "in-process" and all(r.get(k) == v for k, v in where.items())]
    hyps = tables.get("stream_hypotheses", [])
    if arms:      # several experiments could use the same run name: the one with the most seeds, then the latest by name
        best = max(sorted({str(r.get("experiment")) for r in arms}), key=lambda e: (len({r.get("seed") for r in arms if str(r.get("experiment")) == e}), e))
        arms = [r for r in arms if str(r.get("experiment")) == best]
    policies = defn.get("policies") or {}
    by_arm = {a: [r for r in arms if r.get("arm_id") == a and _num(r.get("served_acc")) is not None] for a in policies}
    served = {a: _mean([r.get("served_acc") for r in rs]) for a, rs in by_arm.items()}
    decided = [h for h in hyps if h.get("holds") is not None]
    held = sum(1 for h in decided if h["holds"])
    if not decided or not arms:
        verdict, why = "not_measured", "no decided prediction, or no run of the policies"
    elif held == 0:
        verdict, why = "design_not_supported", f"none of {len(hyps)} registered predictions held"
    elif held == len(hyps):
        verdict, why = "clear_gain", f"all {len(hyps)} registered predictions held"
    else:
        verdict, why = "no_clear_change", f"{held} of {len(hyps)} registered predictions held"

    strict, simple, none = defn.get("strict"), defn.get("simple"), defn.get("none")

    def summed(arm: str, field: str) -> Optional[str]:
        vals = [r.get(field) for r in by_arm.get(arm, []) if r.get(field) is not None]
        return str(sum(vals)) if vals else None

    others = [served.get(a) for a in (strict, none)]
    simple_best = served.get(simple) is not None and all(o is not None and served[simple] > o for o in others)
    values = {"held": str(held), "total": str(len(hyps)) if hyps else None,
              "strict": fmt(served.get(strict), "percent"), "simple": fmt(served.get(simple), "percent"), "none": fmt(served.get(none), "percent"),
              "simple_best": fmt(served.get(simple), "percent") if simple_best else None,
              "strict_harm_k": summed(strict, "harmful_promoted"), "strict_harm_n": summed(strict, "harmful_total"),
              "strict_good_k": summed(strict, "good_refused"), "strict_good_n": summed(strict, "good_total")}
    bars = [_bar({strict: "simple", simple: "tuned"}.get(a, "prompt"), label, served.get(a), "percent", by_arm.get(a, []), len(by_arm.get(a, []))) for a, label in policies.items()]
    n_runs = len({r.get("seed") for r in arms})
    return _result(verdict, why, one_run=n_runs == 1, values=values, bars=[b for b in bars if b], rows=arms + hyps,
                   n_items=next((r.get("n_checks") for r in arms), None),
                   caption=f"{(defn.get('metric') or {}).get('label')}, " + ("one run" if n_runs == 1 else f"{n_runs} runs"))


def build_drift(defn: Row, tables: Tables) -> Row:
    """Continual updating against never updating, on an undamaged stream. The registered predictions decide the verdict."""
    every = tables.get("drift_arms", [])
    if not every:
        return _result(why="no clean-stream result")
    prereg = max(sorted({str(r.get("prereg")) for r in every}), key=lambda p: len({r.get("seed") for r in every if str(r.get("prereg")) == p}))
    of = lambda name: [r for r in tables.get(name, []) if str(r.get("prereg")) == prereg]
    arms, hyps = of("drift_arms"), of("drift_hypotheses")
    policies = defn.get("policies") or {}
    updated, frozen, strict, recent = (defn.get(k) for k in ("updated", "frozen", "strict", "recent"))
    by_arm = {a: [r for r in arms if r.get("arm") == a and _num(r.get("served_acc")) is not None] for a in {r.get("arm") for r in arms}}
    served = {a: _mean([r["served_acc"] for r in rs]) for a, rs in by_arm.items()}
    seeds = sorted({r.get("seed") for r in by_arm.get(updated, [])}, key=str)
    pair = f"{updated}-{frozen}"
    leads = [r for r in of("drift_diffs") if r.get("pair") == pair and _num(r.get("diff")) is not None]
    posthoc = [r for r in of("drift_posthoc") if r.get("pair") == pair]
    if len(posthoc) == len(seeds):          # intervals that resample whole headlines: the report's treat overlapping windows as independent, so they are too narrow
        lows = [_num(r.get("lo")) for r in posthoc]
    else:
        lows = [_num(r.get("lo")) for r in leads]
    primary = next((h for h in hyps if h.get("primary")), None)
    held, decided = sum(1 for h in hyps if h.get("holds")), [h for h in hyps if h.get("holds") is not None]
    if not primary or len(decided) < len(hyps) or served.get(updated) is None or served.get(frozen) is None or len(leads) != len(seeds):
        verdict, why = "not_measured", "no decided prediction, or a run is missing"
    elif primary["holds"]:
        verdict, why = "clear_gain", f"the main prediction held; {held} of {len(hyps)} held"
    elif all(x is not None and x > 0 for x in lows):
        verdict, why = "below_target", f"the main prediction failed although the lead is above zero in every run; {held} of {len(hyps)} predictions held"
    else:
        verdict, why = "no_clear_change", f"the main prediction failed; {held} of {len(hyps)} held"

    pts = lambda xs, f: fmt_diff(f(xs), "percent") if xs else None
    gaps = [r["diff"] for r in leads]
    equal = [r["diff_categories_equal"] for r in posthoc if _num(r.get("diff_categories_equal")) is not None]
    first, last = _mean([_num(r.get("old_news_first")) for r in posthoc]), _mean([_num(r.get("old_news_last")) for r in posthoc])
    target = re.search(r">=\s*(\d+) points", str((primary or {}).get("rule") or ""))
    costs = [-r["diff"] for r in of("drift_diffs") if r.get("pair") == f"{recent}-{updated}" and _num(r.get("diff")) is not None]
    values = {"updated": fmt(served.get(updated), "percent"), "frozen": fmt(served.get(frozen), "percent"), "strict": fmt(served.get(strict), "percent"),
              "lead_min": pts(gaps, min), "lead_max": pts(gaps, max), "target": f"{target.group(1)} points" if target else None,
              "held": str(held), "total": str(len(hyps)) if hyps else None,
              "equal_min": pts(equal, min), "equal_max": pts(equal, max),
              "mix_heavy": "1" if equal and gaps and statistics.fmean(equal) < 0.6 * statistics.fmean(gaps) else None,
              "old_start": fmt(first, "percent"), "old_end": fmt(last, "percent"), "forgets": "1" if first is not None and last is not None and last < first - 0.05 else None,
              "strict_stuck": "1" if served.get(strict) is not None and served.get(frozen) is not None and abs(served[strict] - served[frozen]) < 1e-9 else None,
              "recent_cost_min": pts(costs, min) if costs and min(costs) > 0 else None, "recent_cost_max": pts(costs, max) if costs and min(costs) > 0 else None}
    bars = [_bar({updated: "tuned", frozen: "simple"}.get(a, "prompt"), label, served.get(a), "percent", by_arm.get(a, []), len(by_arm.get(a, []))) for a, label in policies.items()]
    return _result(verdict, why, one_run=len(seeds) == 1, values=values, bars=[b for b in bars if b], rows=arms + hyps + leads + posthoc,
                   n_items=next((r.get("n_checks") for r in arms), None),
                   caption=f"{(defn.get('metric') or {}).get('label')}, " + ("one run" if len(seeds) == 1 else f"{len(seeds)} runs"))


def _delivery_runs(tables: Tables) -> Any:
    """``(runs, timing)``: every live run on real data once, and the delivery-timing result if there is one. The same run can be saved in
    more than one file (a zip holds the live folder and a copy of it): the versions it served identify it. A timing result whose own run
    is not among the loaded files counts as a run of its own."""
    runs: Dict[Any, Row] = {}
    for i, r in enumerate(r for r in tables.get("live_runs", []) if r.get("evidence") != "toy" and r.get("checks_total")):
        key = (r.get("served_versions"), r.get("decisions_compared"), r.get("digests_compared")) if r.get("served_versions") else i
        if key not in runs or runs[key].get("answers") is None:
            runs[key] = r
    out = list(runs.values())
    timing = next(iter(tables.get("propagation", [])), None)
    if timing and timing.get("checks_total") and not any((r.get("answers"), r.get("failed_answers")) == (timing.get("requests"), timing.get("failed")) for r in out):
        out.append({"run": "delivery timing", "checks_passed": timing.get("checks_passed"), "checks_total": timing.get("checks_total"), "answers": timing.get("requests"),
                    "failed_answers": timing.get("failed"), "approved": timing.get("swaps"), "passed": timing.get("passed"), "_src": timing.get("_src")})
    return out, timing


def build_delivery(defn: Row, tables: Tables) -> Row:
    runs, timing = _delivery_runs(tables)
    if not runs:
        return _result(why="no run on real data")
    checks_k, checks_n = sum(r.get("checks_passed") or 0 for r in runs), sum(r.get("checks_total") or 0 for r in runs)
    have_answers = all(r.get("answers") is not None and r.get("failed_answers") is not None for r in runs)
    answers = sum(r["answers"] for r in runs) if have_answers else None
    answered = answers - sum(r["failed_answers"] for r in runs) if have_answers else None
    ok = all(r.get("passed") for r in runs) and checks_k == checks_n
    compared = sum(r.get("decisions_compared") or 0 for r in runs)
    values = {"answers": fmt(answers, "int"), "answered": fmt(answered, "int"), "checks_passed": str(checks_k), "checks_total": str(checks_n),
              "one_swap": "1" if not timing and sum(r.get("approved") or 0 for r in runs) == 1 else None,
              "swaps": fmt((timing or {}).get("swaps"), "int"),
              **{k: f"{timing[f]:.1f} seconds" if timing and _num(timing.get(f)) is not None else None for k, f in (("delay_typical", "p50_s"), ("delay_slow", "p95_s"), ("delay_send", "send_p50_s"))},
              "decisions_compared": fmt(compared, "int") if compared else None,
              "decisions_identical": fmt(sum(r.get("decisions_identical") or 0 for r in runs), "int") if compared else None}
    bars = [_bar("tuned", "Requests answered", answered / answers, "percent", runs, len(runs), _count(answered, answers)) if answers else None,
            _bar("tuned", "Checks passed", checks_k / checks_n, "percent", runs, len(runs), _count(checks_k, checks_n))]
    return _result("checks_passed" if ok else "clear_loss", f"{checks_k} of {checks_n} checks passed in {len(runs)} run(s) on real data", one_run=len(runs) == 1,
                   values=values, bars=[b for b in bars if b], rows=runs + ([timing] if timing else []), caption=(defn.get("metric") or {}).get("label"))


def build_speed(defn: Row, tables: Tables) -> Row:
    system, reference = defn.get("system"), defn.get("reference_system")
    all_rows = tables.get("throughput", [])
    rows = sorted((r for r in all_rows if r.get("system") == system and _num(r.get("speed_ratio")) is not None), key=lambda r: (str(r.get("preset")), str(r.get("study"))))
    if not rows:
        return _result(why="no timed run of the current training loop")
    lo, hi = defn.get("band") or [0.9, 1.1]
    ratios = [r["speed_ratio"] for r in rows]
    if all(lo <= x <= hi for x in ratios):
        verdict = "about_equal"
    elif min(ratios) < lo:
        verdict = "clear_loss"
    else:
        verdict = "clear_gain"
    rounds = min(int(r.get("rounds") or 0) for r in rows)
    mem = [r["memory_ratio"] for r in rows if _num(r.get("memory_ratio")) is not None]
    pct = lambda x: f"{x * 100:.0f}%"
    values = {"ratio_min": pct(min(ratios)), "ratio_max": pct(max(ratios)), "n_settings": str(len(rows)), "rounds": str(rounds) if rounds else None,
              "mem_min": pct(min(mem)) if mem else None, "mem_max": pct(max(mem)) if mem else None}
    fit = next(iter(tables.get("fit_accuracy", [])), None)
    limit = _num(defn.get("fit_limit"))
    missed = fit is not None and fit.get("met") is False and _num(fit.get("median_rel_error")) is not None and limit is not None
    values.update({"fit_error": pct(fit["median_rel_error"]) if missed else None, "fit_limit": pct(limit) if missed else None})
    chart = rows[0]
    ref_rows = [r for r in all_rows if r.get("system") == reference and r.get("study") == chart.get("study") and r.get("preset") == chart.get("preset")]
    names = defn.get("system_labels") or {}
    bars = [_bar("tuned", names.get("system", str(system)), _num(chart.get("tokens_per_s")), "int", [chart]),
            _bar("prompt", names.get("reference", str(reference)), _num(ref_rows[0].get("tokens_per_s")), "int", ref_rows) if ref_rows else None]
    return _result(verdict, f"speed against {reference} is {min(ratios):.2f} to {max(ratios):.2f}; equal means {lo:g} to {hi:g}", values=values,
                   bars=[b for b in bars if b], rows=rows + ref_rows + ([fit] if missed else []), caption=f"{(defn.get('metric') or {}).get('label')}, {chart.get('model_label')}")


# ---------------------------------------------------------------------------------------------------------- build

def _generic_eval_defs(tables: Tables, known: List[str]) -> List[Row]:
    """A test for every ledger task that tests.yaml does not describe."""
    out: Dict[str, Row] = {}
    for r in tables.get("finetune_runs", []):
        task = r.get("task")
        if not task or task in known or task in out or r.get("quick") or r.get("protocol") != "v2":
            continue
        is_share = r.get("metric") in ("accuracy", "rouge_l", "macro_f1", "f1")
        out[task] = {"id": task, "kind": "eval", "group": "quality", "match": {"task": task}, "short": task, "name": task, "dataset": r.get("dataset"),
                     "question": None, "model": r.get("model_label"), "main_baseline": "base_fewshot",
                     "baseline_label": "Before training",
                     "metric": {"key": r.get("metric"), "label": r.get("metric_label") or r.get("metric") or "Score", "format": "percent" if r.get("metric") == "accuracy" else ("dec3" if is_share else "dec2"),
                                "higher_is_better": r.get("higher_is_better", True), "scale_max": 1 if is_share else None}}
    return list(out.values())


def build_tests(tables: Tables, registry: Row, strict: bool = False) -> List[Row]:
    """``bundle["tests"]``. ``strict`` (used by the unit tests) raises on a placeholder that nothing computes."""
    defs = [d for d in registry.get("tests") or [] if isinstance(d, dict) and d.get("id") and d.get("kind")]
    known = [(d.get("match") or {}).get("task") for d in defs if d.get("kind") == "eval"]
    defs = defs + _generic_eval_defs(tables, known)
    references, labels = registry.get("references") or {}, registry.get("verdicts") or {}
    out: List[Row] = []
    for d in defs:
        kind = d["kind"]
        if kind == "gate" and d.get("curve") and tables.get("curve_rules"):      # the later, larger study replaces the headline; earlier studies stay in the details
            d, kind = {**d, **d["curve"]}, "curve"
        if kind == "eval":
            res = build_eval(d, tables, references, registry.get("setting_labels") or {})
        elif kind == "gate":
            res = build_gate(d, tables)
        elif kind == "curve":
            res = build_curve(d, tables)
        elif kind == "repro":
            res = build_repro(d, tables)
        elif kind == "serving":
            res = build_serving(d, tables)
        elif kind == "stream":
            res = build_stream(d, tables)
        elif kind == "clean_stream":
            res = build_drift(d, tables)
        elif kind == "delivery":
            res = build_delivery(d, tables)
        elif kind == "speed":
            res = build_speed(d, tables)
        else:
            res = _result(why=f"unknown kind {kind!r}")

        verdict, values = res["verdict"], res["values"]
        if verdict == "not_measured" and d.get("hide_until_measured"):      # planned tests are listed on "Next tests" until a result is loaded
            continue
        generic = registry.get("generic_summary") or {}
        summary = None
        if verdict != "not_measured":
            template = (d.get("summary") or {}).get(verdict) or generic.get(verdict)
            summary = fill(template, values, strict) if template else None
        if summary is None:
            summary = generic.get(verdict if verdict == "not_measured" else "not_measured", "Not measured yet.")
            if verdict != "not_measured":      # the verdict stands, but its sentence has a hole: say less, never show the hole
                summary = d.get("question") or "This result is missing a number its summary needs."

        points = []
        for p in d.get("points") or []:
            if verdict == "not_measured" or (p.get("when") and verdict not in p["when"]) or (p.get("when_set") and not values.get(p["when_set"])):
                continue
            title, text = fill(p.get("title", ""), values, strict), fill(p.get("text", ""), values, strict)
            if title is not None and text is not None:
                points.append({"title": title, "text": text})

        overrides = d.get("verdict_labels") or {}
        label = overrides.get(verdict) or labels.get(verdict, verdict)
        one_run = bool(res["one_run"]) and verdict != "not_measured"
        if one_run:
            label = overrides.get(verdict + "_one_run") or f"{label}, one run"

        out.append({
            "id": d["id"], "group": d.get("group", "quality"), "kind": d["kind"], "short": d.get("short") or d.get("name"), "name": d.get("name"),
            "dataset": d.get("dataset"), "question": d.get("question"), "model": d.get("model"), "metric": d.get("metric") or {},
            "verdict": {"key": verdict, "label": label, "one_run": one_run, "why": res["why"]},
            "summary": summary, "points": points[:3], "bars": res["bars"], "caption": res.get("caption") or (d.get("metric") or {}).get("label"),
            "n_items": res.get("n_items"), "eval_sha": res.get("eval_sha"), "scorer_version": res.get("scorer_version"),
            "configs": res.get("configs") or [], "runs": res.get("runs") or {}, "limits": list(d.get("limits") or []),
            "text": d.get("text") or {}, "against_simple": res.get("against_simple") or [], "published": res.get("published"), "not_shown": list(d.get("not_shown") or []),
            "newest_result": res.get("newest_result"), "judged": bool(res.get("judged")), "src": _srcs(res["rows"]),
        })
    return out


__all__ = ["build_tests", "fill", "fmt", "fmt_diff"]


# ---------------------------------------------------------------------------------------------------------- next tests

NEXT_PATH = Path(__file__).resolve().parent / "next_tests.yaml"
NEXT_FIELDS = ("id", "status", "question", "why", "changes", "hardware", "time", "command", "depends", "test", "done_when", "covers")


def build_next(tables: Tables, registry: Row, select: Callable[..., List[Row]], warnings: List[str]) -> Row:
    """``bundle["next"]``: the planned experiments, those whose result has landed marked done, the registry's ``not_run`` items that no entry
    covers added as ideas, and what the project does not claim."""
    try:
        defs = yaml.safe_load(NEXT_PATH.read_text(encoding="utf-8")) or []
    except (OSError, yaml.YAMLError) as exc:
        warnings.append(f"next_tests.yaml could not be read: {exc}")
        defs = []
    entries: List[Row] = []
    covered: set = set()
    for d in defs:
        e = {k: d[k] for k in NEXT_FIELDS if k in d}
        covered.update(d.get("covers") or [])
        when = d.get("done_when") or {}
        if when.get("table") and select(tables.get(when["table"], []), when.get("where")):
            e["status"] = "done"
        entries.append(e)
    for item in registry.get("not_run") or []:
        if item.get("what") and item["what"] not in covered:
            entries.append({"id": "", "status": "idea", "question": item["what"], "why": item.get("note") or "", "changes": ""})
    return {"entries": entries, "not_claimed": [{k: c.get(k) for k in ("what", "why", "where")} for c in registry.get("not_claimable") or []]}

