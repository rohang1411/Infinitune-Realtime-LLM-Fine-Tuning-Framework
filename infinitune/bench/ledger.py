"""Append-only history of every benchmark result, so progress can be tracked and every claim traced to a file.

* ``reports/ledger/runs.jsonl``      one JSON line per ingested result (never edited, never deleted)
* ``reports/ledger/artifacts/<id>/`` the original ``result.json`` (and ``report.md``) the line was built from
* ``reports/ledger/corrections.jsonl`` numbers that a fixed scorer changed, computed from the saved outputs (``rescore``); shown instead of the recorded ones, which stay
* ``reports/RESULTS.md``             regenerated from the ledger: latest result per preset, then the full history with the change between runs

An entry is keyed by the SHA-256 of the result file, so ingesting the same file twice does nothing. The numbers in an entry are copied from the
result file, never recomputed or rounded; the original file is kept next to it. Failed runs are ingested too (status ``error``): a history that only
shows successes would hide what did not work.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from infinitune.bench.guards import MAX_OFF_FORMAT
from infinitune.fsio import atomic_write_text, read_json

LEDGER_VERSION = 1
CORRECTIONS = "corrections.jsonl"


def _flat(metrics: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in (metrics or {}).items():
        out[k] = {"value": v.get("value"), "ci95": v.get("ci95"), "status": v.get("status")} if isinstance(v, dict) else v
    return out


def _config_summary(res: Dict[str, Any]) -> Dict[str, Any]:
    c = res.get("config") or {}
    pr = c.get("preset") or {}
    return {k: v for k, v in {
        "lora_r": pr.get("lora_r"), "lora_alpha": pr.get("lora_alpha"), "lora_dropout": pr.get("lora_dropout"), "learning_rate": pr.get("learning_rate"),
        "batch_size": pr.get("batch_size"), "grad_accum": pr.get("grad_accum"), "max_steps": pr.get("max_steps"), "max_seq_length": pr.get("max_seq_length"),
        "label_masking": pr.get("label_masking"), "few_shot_k": pr.get("few_shot_k"), "gradient_checkpointing": pr.get("gradient_checkpointing"),
        "eval_rows": pr.get("eval_rows"), "max_new_tokens": pr.get("max_new_tokens"), "seed": c.get("seed"), "scorer_version": c.get("scorer_version"),
        "config_hash": (c.get("config_hash") or "")[:16] or None, "train_rows_sha": (res.get("steps", {}).get("data") or {}).get("train_rows_sha"),
        "eval_rows_sha": (res.get("steps", {}).get("data") or {}).get("eval_rows_sha"), "precision": (res.get("steps", {}).get("train") or {}).get("precision")}.items() if v is not None}


def _env_summary(res: Dict[str, Any]) -> Dict[str, Any]:
    env = res.get("environment") or {}
    if not env:
        return {}
    from infinitune.bench.env import short_environment
    return short_environment(env)


def entry_from_result(res: Dict[str, Any], raw: bytes, source: str, label: str = "", tags: Optional[List[str]] = None) -> Dict[str, Any]:
    st, ev = res.get("steps", {}), res.get("evaluation") or {}
    prov, hw = res.get("provenance") or {}, (res.get("provenance") or {}).get("hardware") or {}
    tr, fc = st.get("train") or {}, st.get("fit_check") or {}
    pc = ev.get("paired_comparison") or {}
    prim = ev.get("primary_metric")
    return {
        "ledger_version": LEDGER_VERSION, "entry_id": hashlib.sha256(raw).hexdigest()[:16], "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source, "label": label, "tags": tags or [],
        "preset": res.get("preset"), "task": res.get("task"), "model": res.get("model"), "quick": bool(res.get("quick")), "seed": res.get("seed"),
        "status": res.get("status"), "reason": res.get("reason"), "code_sha": prov.get("code_sha"),
        "hardware": {"device": res.get("device"), "gpu": hw.get("gpu"), "machine": hw.get("machine"), "torch": hw.get("torch"), "ram_gb": hw.get("ram_gb")},
        "wall_seconds": res.get("wall_seconds"),
        "train": {k: tr.get(k) for k in ("steps", "train_rows", "first_loss", "last_loss", "mean_last10_loss", "dev_loss", "train_seconds", "tokens_per_second",
                                         "peak_gpu_gb", "peak_rss_gb", "precision", "gradient_checkpointing", "trainable_params")},
        "fit_estimate": {k: fc.get(k) for k in ("verdict", "predicted_peak_gb", "usable_gb")},
        "n_eval_rows": ev.get("n_eval_rows"), "primary_metric": prim,
        "metrics_tuned": _flat(ev.get("tuned")), "metrics_base": _flat(ev.get("base")),
        "paired_comparison": {k: pc.get(k) for k in ("delta_tuned_minus_base", "ci95", "n", "higher_is_better", "mcnemar_exact_p_two_sided")} if pc else None,
        "metrics_base_fewshot": _flat(ev.get("base_fewshot")) if ev.get("base_fewshot") else None,
        "paired_vs_fewshot": ({k: pcf.get(k) for k in ("delta_tuned_minus_base", "ci95", "n", "mcnemar_exact_p_two_sided")} if (pcf := ev.get("paired_comparison_vs_fewshot")) else None),
        "variant": res.get("variant") or res.get("preset"), "overrides": res.get("overrides") or {},
        "config": _config_summary(res), "environment": _env_summary(res),
        "eval_seconds": ev.get("eval_seconds"), "artifact": f"reports/ledger/artifacts/{hashlib.sha256(raw).hexdigest()[:16]}/result.json",
    }


def _tele(result_file: Path) -> Dict[str, bytes]:
    d = result_file.with_name("telemetry")
    return {f.name: f.read_bytes() for f in sorted(d.glob("*")) if f.is_file()} if d.is_dir() else {}


def _iter_result_files(path: Path) -> Iterable[Tuple[str, bytes, Optional[bytes], Dict[str, bytes]]]:
    """(source name, result.json bytes, report.md bytes or None, {telemetry file name: bytes}) from a zip, a directory tree, or one result.json."""
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            for n in sorted(names):
                if n.endswith("result.json"):
                    rep = n[: -len("result.json")] + "report.md"
                    tdir = n[: -len("result.json")] + "telemetry/"
                    yield f"{path.name}:{n}", z.read(n), (z.read(rep) if rep in names else None), {t[len(tdir):]: z.read(t) for t in names if t.startswith(tdir) and not t.endswith("/")}
    elif path.is_dir():
        for f in sorted(path.rglob("result.json")):
            rep = f.with_name("report.md")
            yield str(f), f.read_bytes(), (rep.read_bytes() if rep.is_file() else None), _tele(f)
    elif path.is_file():
        rep = path.with_name("report.md")
        yield str(path), path.read_bytes(), (rep.read_bytes() if rep.is_file() else None), _tele(path)
    else:
        raise FileNotFoundError(path)


def ingest(path: Path, ledger_dir: Path, label: str = "", tags: Optional[List[str]] = None) -> Dict[str, Any]:
    ledger_dir = Path(ledger_dir)
    (ledger_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    jl = ledger_dir / "runs.jsonl"
    known = {json.loads(l)["entry_id"] for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()} if jl.is_file() else set()
    added, skipped = [], []
    for source, raw, rep, tele in _iter_result_files(Path(path)):
        res = json.loads(raw.decode("utf-8"))
        if "preset" not in res:                                     # not a bench result (some other result.json): leave it out
            continue
        e = entry_from_result(res, raw, source, label, tags)
        if e["entry_id"] in known:
            skipped.append(e["entry_id"]); continue
        art = ledger_dir / "artifacts" / e["entry_id"]
        art.mkdir(parents=True, exist_ok=True)
        (art / "result.json").write_bytes(raw)
        if rep is not None:
            (art / "report.md").write_bytes(rep)
        for name, data in tele.items():                             # per-step training telemetry, kept with the result it belongs to
            (art / "telemetry").mkdir(exist_ok=True)
            (art / "telemetry" / Path(name).name).write_bytes(data)
        with open(jl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(e, sort_keys=True) + "\n")
        known.add(e["entry_id"]); added.append(e["entry_id"])
    return {"added": added, "skipped_duplicates": skipped}


def _lines(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.is_file() else []


def corrected(entry: Dict[str, Any], corrections: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The entry with the fields of its correction in place of the recorded ones. ``runs.jsonl`` and the result files are never changed; ``corrected`` says what was done and why."""
    c = corrections.get(entry.get("entry_id") or "")
    return {**entry, **c["fields"], "corrected": {k: c.get(k) for k in ("scorer_version", "reason", "how")}} if c else entry


def load(ledger_dir: Path) -> List[Dict[str, Any]]:
    fixes = {c["entry_id"]: c for c in _lines(Path(ledger_dir) / CORRECTIONS)}
    return [corrected(e, fixes) for e in _lines(Path(ledger_dir) / "runs.jsonl")]


def rescore(ledger_dir: Path, task: str, reason: str) -> List[Dict[str, Any]]:
    """Score the saved raw outputs of every run of ``task`` with today's scorer and write what changed to ``corrections.jsonl`` (the recorded entries stay as they are).

    The untuned model decodes greedily, so its outputs on the same rows are the same in every run. A run that kept no raw outputs therefore gets the untuned score of another run, but only when
    every untuned sample it did keep equals that run's output for the same question. Its paired difference is dropped: it needs the tuned answer to each question."""
    from infinitune.bench import tasks as T
    from infinitune.bench.runner import _paired
    ledger_dir = Path(ledger_dir)
    entries = [e for e in _lines(ledger_dir / "runs.jsonl") if e.get("task") == task and e["status"] == "ok"]
    out: List[Dict[str, Any]] = []
    donors: List[Tuple[Dict[str, Any], Dict[str, str], Dict[str, Any]]] = []
    version = T.scorer_version(task)

    earlier = {c["entry_id"]: c for c in _lines(ledger_dir / CORRECTIONS) if c.get("task") == task}

    def note(e: Dict[str, Any], fields: Dict[str, Any], how: str) -> None:
        changed = {k: v for k, v in fields.items() if v != e.get(k)}
        if changed:
            # A correction that comes out the same as before keeps the reason it was first made for: a later call for new runs must not rewrite it.
            old = earlier.get(e["entry_id"])
            why = old["reason"] if old and (old["fields"], old["scorer_version"]) == (changed, version) else reason
            out.append({"entry_id": e["entry_id"], "task": task, "scorer_version": version, "reason": why, "how": how, "fields": changed})

    without = []
    for e in entries:
        rows = _lines(ledger_dir / "artifacts" / e["entry_id"] / "telemetry" / "predictions.jsonl")
        if not rows or "output_raw" not in (rows[0].get("base") or {}):
            without.append(e)
            continue
        refs, fields, per_row = [r["reference"] for r in rows], {}, {}
        for system, key in (("tuned", "metrics_tuned"), ("base", "metrics_base"), ("base_fewshot", "metrics_base_fewshot")):
            if system in rows[0]:
                _, per_row[system], metrics = T.SCORERS[task](refs, [T.clean_output(task, r[system]["output_raw"]) for r in rows])
                fields[key] = _flat(metrics)
        for system, key in (("base", "paired_comparison"), ("base_fewshot", "paired_vs_fewshot")):
            if system in per_row and e.get(key):
                fields[key] = {k: v for k, v in (_paired(per_row[system], per_row["tuned"]) or {}).items() if k in e[key]}
        note(e, fields, "scored again from the saved outputs of every question")
        donors.append((e, {r["reference"]["prompt"]: r["base"]["output_raw"] for r in rows}, fields["metrics_base"]))
    for e in without:
        samples = ((read_json(ledger_dir / "artifacts" / e["entry_id"] / "result.json") or {}).get("evaluation") or {}).get("samples") or []
        for d, base_out, metrics in donors:
            if samples and (d["model"], d["n_eval_rows"]) == (e["model"], e["n_eval_rows"]) and all(base_out.get(s["prompt"], "\0")[:600] == s["base_output"] for s in samples):
                note(e, {"metrics_base": metrics, "paired_comparison": None}, f"this run kept only {len(samples)} answers; all of its untuned ones equal those of run {d['entry_id']}, whose untuned score is used")
                break
    kept = [c for c in _lines(ledger_dir / CORRECTIONS) if c.get("task") != task]
    atomic_write_text(ledger_dir / CORRECTIONS, "".join(json.dumps(c, sort_keys=True) + "\n" for c in kept + out))
    return out


def _v(m: Dict[str, Any], name: Optional[str]) -> Optional[float]:
    x = (m or {}).get(name) if name else None
    return x.get("value") if isinstance(x, dict) else None


def primary_name(e: Dict[str, Any]) -> Optional[str]:
    """The metric to headline: the preset's primary metric if it was recorded as a value, else held-out loss (the Alpaca preset scores a loss, and its
    primary is stored as the negated loss for the paired test)."""
    pm = e.get("primary_metric")
    return pm if pm in (e.get("metrics_tuned") or {}) else ("heldout_loss" if "heldout_loss" in (e.get("metrics_tuned") or {}) else pm)


def _fmt(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.4f}"


def _ci(m: Dict[str, Any], name: Optional[str]) -> str:
    ci = ((m or {}).get(name) or {}).get("ci95") if name else None
    return f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else ""


_DIFF_KEYS = ("lora_r", "lora_alpha", "lora_dropout", "learning_rate", "batch_size", "grad_accum", "max_steps", "max_seq_length", "label_masking", "few_shot_k",
              "gradient_checkpointing", "precision", "seed", "scorer_version")


def config_diff(prev: Optional[Dict[str, Any]], cur: Dict[str, Any]) -> str:
    """What differed from the previous run of the same preset: settings, scorer version, code, GPU, library versions."""
    if prev is None:
        return "first run"
    out = []
    pc, cc = prev.get("config") or {}, cur.get("config") or {}
    if not pc and cc:
        out.append("the earlier entry did not record its settings, so only the code can be compared")
        pc = cc                                                      # nothing to compare, so no per-setting differences are claimed
    for k in _DIFF_KEYS:
        if pc.get(k) != cc.get(k) and (k in pc or k in cc):
            out.append(f"{k}: {pc.get(k)} -> {cc.get(k)}")
    if pc.get("train_rows_sha") and cc.get("train_rows_sha") and pc["train_rows_sha"] != cc["train_rows_sha"]:
        out.append("training rows differ")
    if pc.get("eval_rows_sha") and cc.get("eval_rows_sha") and pc["eval_rows_sha"] != cc["eval_rows_sha"]:
        out.append("EVALUATION rows differ")
    if prev.get("code_sha") != cur.get("code_sha"):
        out.append(f"code {(prev.get('code_sha') or '?')[:7]} -> {(cur.get('code_sha') or '?')[:7]}")
    pe, ce = prev.get("environment") or {}, cur.get("environment") or {}
    for k in ("gpu", "torch", "transformers", "peft", "datasets"):
        if pe.get(k) != ce.get(k) and (k in pe or k in ce):
            out.append(f"{k}: {pe.get(k)} -> {ce.get(k)}")
    return "; ".join(out) if out else "identical settings"


def _cfg_cell(e: Dict[str, Any]) -> str:
    c = e.get("config") or {}
    if not c:
        return "-"
    return (f"r={c.get('lora_r')} lr={c.get('learning_rate')} bs={c.get('batch_size')}x{c.get('grad_accum')} steps={c.get('max_steps')} "
            f"len={c.get('max_seq_length')} {c.get('precision') or ''}{'' if c.get('label_masking', True) else ' loss-on-prompt'}").strip()


def _hw(e: Dict[str, Any]) -> str:
    return (e.get("environment") or {}).get("gpu") or e["hardware"].get("gpu") or e["hardware"].get("device") or "?"


def _stats(vals: List[float]) -> Tuple[float, float, float, float]:
    n = len(vals)
    m = sum(vals) / n
    sd = (sum((v - m) ** 2 for v in vals) / (n - 1)) ** 0.5 if n > 1 else float("nan")
    return m, sd, min(vals), max(vals)


def render_results_md(entries: List[Dict[str, Any]]) -> str:
    L = ["# Benchmark results", "",
         "Generated from `reports/ledger/runs.jsonl` by `infinitune bench ledger`; do not edit by hand. Every history row links to the original result file kept in the ledger.",
         "Numbers come from the result files as recorded, except in runs listed under Corrections. One run per row; intervals are 95% over evaluation-sample noise only (not training variance) unless a row says otherwise.",
         "For loss metrics (Alpaca) the paired difference is on the negated loss, so a positive value means the tuned model is better. QUICK rows are 30-step smoke runs, not results.", ""]
    full = [e for e in entries if not e["quick"]]
    presets = list(dict.fromkeys(e["preset"] for e in entries))
    L += ["## Latest full-size result per preset (default settings, seed 42)", "",
          "| preset | hardware | n | primary metric | tuned | base (zero-shot) | base (k examples) | tuned - base [95% CI] | tuned - base+examples [95% CI] | wall min | peak GPU GB | label |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    withheld = False
    for pid in presets:
        ok = [e for e in full if e["preset"] == pid and e["status"] == "ok" and not e.get("overrides") and (e.get("config") or {}).get("seed", e.get("seed")) in (42, None)]
        if not ok:
            continue
        e = ok[-1]; pm = primary_name(e); pc = e["paired_comparison"] or {}; pf = e.get("paired_vs_fewshot") or {}
        fs = e.get("metrics_base_fewshot")
        no_base = (_v(e["metrics_base"], "off_format_rate") or 0.0) > MAX_OFF_FORMAT
        withheld = withheld or no_base
        d = "-" if no_base else f"{pc['delta_tuned_minus_base']:+.4f} [{pc['ci95'][0]:+.4f}, {pc['ci95'][1]:+.4f}]" if pc.get("ci95") else "-"
        df = f"{pf['delta_tuned_minus_base']:+.4f} [{pf['ci95'][0]:+.4f}, {pf['ci95'][1]:+.4f}]" if pf.get("ci95") else "-"
        L.append(f"| {pid} | {_hw(e)} | {e['n_eval_rows']} | {pm} | {_fmt(_v(e['metrics_tuned'], pm))}{_ci(e['metrics_tuned'], pm)} | {'not a result (1)' if no_base else _fmt(_v(e['metrics_base'], pm))} | "
                 f"{_fmt(_v(fs, pm)) if fs else '-'}{_ci(fs, pm) if fs else ''} | {d} | {df} | {(e['wall_seconds'] or 0) / 60:.1f} | "
                 f"{e['train'].get('peak_gpu_gb') if e['train'].get('peak_gpu_gb') is not None else '-'} | {e['label']} |")

    if withheld:
        L += ["", "(1) The untuned model without examples does not write a label word at all, so its accuracy of 0 counts formatting and not sentiment. No difference is computed from it. With 2 examples it does write labels, "
              "but it gives the same label to nearly every review in seeds 43 and 44, so that column is a weak baseline too. The fair baseline is TF-IDF with logistic regression on the same reviews, which is "
              "as good as the tuned model (docs/ImplementationPlan/07_Credibility_Tests.md, test 2a)."]

    # seed summary: several full, ok runs of the same preset, hardware and settings that differ only in the seed
    groups: Dict[Tuple, List[Dict[str, Any]]] = {}
    for e in full:
        if e["status"] == "ok" and not e.get("overrides") and e.get("config"):
            c = dict(e["config"]); c.pop("seed", None); c.pop("config_hash", None); c.pop("train_rows_sha", None)
            groups.setdefault((e["preset"], _hw(e), json.dumps(c, sort_keys=True)), []).append(e)
    seed_rows = []
    for (pid, hw, _), es in groups.items():
        by_seed = {(e["config"] or {}).get("seed"): e for e in es}          # the latest run per seed
        if len(by_seed) < 2:
            continue
        pm = primary_name(es[-1])
        vals = [_v(e["metrics_tuned"], pm) for e in by_seed.values() if _v(e["metrics_tuned"], pm) is not None]
        if len(vals) >= 2:
            m, sd, lo, hi = _stats(vals)
            seed_rows.append(f"| {pid} | {hw} | {pm} | {len(vals)} | {sorted(by_seed)} | {m:.4f} | {sd:.4f} | {lo:.4f} | {hi:.4f} |")
    L += ["", "## Seed summary (same settings, different training seed; the evaluation rows are identical in every run)", ""]
    if seed_rows:
        L += ["| preset | hardware | metric | seeds | which | mean | sd | min | max |", "|---|---|---|---|---|---|---|---|---|"] + seed_rows
    else:
        L += ["No preset has two or more full-size runs with different seeds yet."]

    # ablations: runs with overrides, against the default-settings run of the same preset on the same hardware (seed 42)
    abl = []
    for pid in presets:
        base = [e for e in full if e["preset"] == pid and e["status"] == "ok" and not e.get("overrides") and (e.get("config") or {}).get("seed", 42) == 42]
        for e in [x for x in full if x["preset"] == pid and x["status"] == "ok" and x.get("overrides")]:
            b = [x for x in base if _hw(x) == _hw(e)]
            if not b:
                continue
            pm = primary_name(e); tv, bv = _v(e["metrics_tuned"], pm), _v(b[-1]["metrics_tuned"], pm)
            if tv is not None and bv is not None:
                abl.append(f"| {pid} | {_hw(e)} | {', '.join(f'{k}={v}' for k, v in sorted(e['overrides'].items()))} | seed {(e.get('config') or {}).get('seed')} | {pm} | {tv:.4f} | {bv:.4f} | {tv - bv:+.4f} | {(e['wall_seconds'] or 0) / 60:.1f} | {e['train'].get('tokens_per_second') and round(e['train']['tokens_per_second'])} |")
    L += ["", "## Ablations (one setting changed from the default; compared with the default run on the same hardware)", ""]
    if abl:
        L += ["| preset | hardware | change | seed | metric | this run | default run | difference | wall min | tok/s |", "|---|---|---|---|---|---|---|---|---|---|"] + abl
    else:
        L += ["No ablation runs yet."]

    L += ["", "## History (oldest first; 'what differed' compares with the previous run of the same preset and variant on the same hardware)", ""]
    for pid in presets:
        rows = [e for e in entries if e["preset"] == pid]
        L += [f"### {pid}", "", "| entry | ingested | kind | status | hardware | variant | settings | tuned | base | base+examples | change in tuned | tok/s | wall min | code | what differed | label |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        prev: Dict[Tuple[bool, str, str], Dict[str, Any]] = {}
        for e in rows:
            pm = primary_name(e); t = _v(e["metrics_tuned"], pm); hw = _hw(e)
            key = (e["quick"], hw, e.get("variant") or e["preset"]); ch, diff = "-", "first run"
            if key in prev:
                diff = config_diff(prev[key], e)
            if e["status"] == "ok" and t is not None:
                pt = _v(prev[key]["metrics_tuned"], pm) if key in prev else None
                if pt is not None:
                    ch = f"{t - pt:+.4f}"
                prev[key] = e
            kind = "QUICK (smoke, not a result)" if e["quick"] else "full"
            tps = e["train"].get("tokens_per_second"); fs = e.get("metrics_base_fewshot")
            L.append(f"| [{e['entry_id']}](ledger/artifacts/{e['entry_id']}/result.json) | {e['ingested_at'][:10]} | {kind} | {e['status']}{'' if e['status'] == 'ok' else ': ' + str(e.get('reason'))[:60]} | {hw} | "
                     f"{e.get('variant') or e['preset']} | {_cfg_cell(e)} | {_fmt(t)} | {_fmt(_v(e['metrics_base'], pm))} | {_fmt(_v(fs, pm)) if fs else '-'} | {ch} | {f'{tps:.0f}' if tps else '-'} | "
                     f"{(e['wall_seconds'] or 0) / 60:.1f} | `{(e['code_sha'] or '')[:7]}` | {diff} | {e['label']} {' '.join('#' + x for x in e['tags'])} |")
        L.append("")
    fixed = [e for e in entries if e.get("corrected")]
    if fixed:
        L += ["## Corrections (the recorded files are unchanged; see `ledger/corrections.jsonl`)", ""]
        for why in dict.fromkeys(e["corrected"]["reason"] for e in fixed):
            L += [why, ""] + [f"- `{e['entry_id']}` ({e.get('variant') or e['preset']}): {e['corrected']['how']}." for e in fixed if e["corrected"]["reason"] == why] + [""]
    return "\n".join(L) + "\n"


def regenerate(ledger_dir: Path, results_md: Path) -> int:
    entries = load(ledger_dir)
    results_md.write_text(render_results_md(entries), encoding="utf-8")
    return len(entries)


def archive_raw(source: Path, raw_dir: Path, label: str, tags: List[str], ingest_result: Dict[str, Any]) -> Optional[Path]:
    """Keep the file exactly as it arrived (a results zip), under a name that says when and what, and list it in raw/MANIFEST.jsonl with its SHA-256.
    The ledger holds the parsed numbers; this is the untouched original, so nothing derived from it is ever the only copy."""
    source = Path(source)
    if not (source.is_file() and source.suffix == ".zip"):
        return None
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    data = source.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    manifest = raw_dir / "MANIFEST.jsonl"
    if manifest.is_file() and any(json.loads(l).get("sha256") == sha for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()):
        return None                                                 # this exact file is already archived
    slug = "".join(c if c.isalnum() else "-" for c in (label or "results").lower()).strip("-")[:50] or "results"
    dest = raw_dir / f"{time.strftime('%Y-%m-%d', time.gmtime())}_{slug}_{sha[:8]}.zip"
    dest.write_bytes(data)
    with open(manifest, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"file": dest.name, "sha256": sha, "bytes": len(data), "label": label, "tags": tags, "original_name": source.name,
                             "archived_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "entries_added": ingest_result.get("added", [])}, sort_keys=True) + "\n")
    return dest
