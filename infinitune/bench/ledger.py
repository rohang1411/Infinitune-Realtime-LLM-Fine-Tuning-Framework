"""Append-only history of every benchmark result, so progress can be tracked and every claim traced to a file.

* ``reports/ledger/runs.jsonl``      one JSON line per ingested result (never edited, never deleted)
* ``reports/ledger/artifacts/<id>/`` the original ``result.json`` (and ``report.md``) the line was built from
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

LEDGER_VERSION = 1


def _flat(metrics: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in (metrics or {}).items():
        out[k] = {"value": v.get("value"), "ci95": v.get("ci95"), "status": v.get("status")} if isinstance(v, dict) else v
    return out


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


def load(ledger_dir: Path) -> List[Dict[str, Any]]:
    jl = Path(ledger_dir) / "runs.jsonl"
    return [json.loads(l) for l in jl.read_text(encoding="utf-8").splitlines() if l.strip()] if jl.is_file() else []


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


def render_results_md(entries: List[Dict[str, Any]]) -> str:
    L = ["# Benchmark results", "",
         "Generated from `reports/ledger/runs.jsonl` by `infinitune bench ledger`; do not edit by hand. Every row links to the original result file kept in the ledger.",
         "Numbers come from the result files as recorded. One run per row; intervals are 95% over evaluation-sample noise only (not training variance) unless a row says otherwise.",
         "For loss metrics (Alpaca) the paired difference is on the negated loss, so a positive value means the tuned model is better. QUICK rows are 30-step smoke runs, not results.", ""]
    full = [e for e in entries if not e["quick"]]
    presets = list(dict.fromkeys(e["preset"] for e in entries))
    L += ["## Latest full-size result per preset", "", "| preset | hardware | n | primary metric | tuned | base | paired diff [95% CI] | wall min | peak GPU GB | code | label |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for pid in presets:
        ok = [e for e in full if e["preset"] == pid and e["status"] == "ok"]
        if not ok:
            continue
        e = ok[-1]; pm = primary_name(e); pc = e["paired_comparison"] or {}
        hw = e["hardware"].get("gpu") or e["hardware"].get("device")
        d = f"{pc['delta_tuned_minus_base']:+.4f} [{pc['ci95'][0]:+.4f}, {pc['ci95'][1]:+.4f}]" if pc.get("ci95") else "-"
        L.append(f"| {pid} | {hw} | {e['n_eval_rows']} | {pm} | {_fmt(_v(e['metrics_tuned'], pm))}{_ci(e['metrics_tuned'], pm)} | {_fmt(_v(e['metrics_base'], pm))} | {d} | "
                 f"{(e['wall_seconds'] or 0) / 60:.1f} | {e['train'].get('peak_gpu_gb') if e['train'].get('peak_gpu_gb') is not None else '-'} | `{(e['code_sha'] or '')[:7]}` | {e['label']} |")
    L += ["", "## History (oldest first; 'change' is the tuned primary metric versus the previous run of the same preset on the same hardware)", ""]
    for pid in presets:
        rows = [e for e in entries if e["preset"] == pid]
        L += [f"### {pid}", "", "| entry | when ingested | kind | status | hardware | seed | tuned | base | change | tok/s | wall min | code | label / tags |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        prev: Dict[Tuple[bool, str], float] = {}
        for e in rows:
            pm = primary_name(e); t = _v(e["metrics_tuned"], pm); hw = e["hardware"].get("gpu") or e["hardware"].get("device") or "?"
            key = (e["quick"], hw); ch = "-"
            if e["status"] == "ok" and t is not None:
                if key in prev:
                    ch = f"{t - prev[key]:+.4f}"
                prev[key] = t
            kind = "QUICK (smoke, not a result)" if e["quick"] else "full"
            tps = e["train"].get("tokens_per_second")
            L.append(f"| [{e['entry_id']}](ledger/artifacts/{e['entry_id']}/result.json) | {e['ingested_at'][:10]} | {kind} | {e['status']}{'' if e['status'] == 'ok' else ': ' + str(e.get('reason'))[:60]} | {hw} | {e['seed']} | "
                     f"{_fmt(t)} | {_fmt(_v(e['metrics_base'], pm))} | {ch} | {f'{tps:.0f}' if tps else '-'} | {(e['wall_seconds'] or 0) / 60:.1f} | `{(e['code_sha'] or '')[:7]}` | {e['label']} {' '.join('#' + x for x in e['tags'])} |")
        L.append("")
    return "\n".join(L) + "\n"


def regenerate(ledger_dir: Path, results_md: Path) -> int:
    entries = load(ledger_dir)
    results_md.write_text(render_results_md(entries), encoding="utf-8")
    return len(entries)
