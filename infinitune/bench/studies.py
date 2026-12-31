"""Keeping the results of the studies that are not single benchmark runs (gate cycles, training-speed comparisons) next to the benchmark ledger.

``reports/studies/index.jsonl`` is append-only; an entry id is the SHA-256 (first 16 hex) of the result file, so adding the same file twice does nothing.
Each entry's original files are copied to ``reports/studies/<id>/`` and ``reports/STUDIES.md`` is regenerated from the index.
"""
from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from infinitune.bench.env import gpu_name

KINDS = {"gate_cycles": "gate_result.json", "throughput": "throughput_result.json", "serving": "serving_result.json", "loadtest": "loadtest_result.json",
         # credibility tests (infinitune/credibility): each result carries a ``summary_table`` {columns, rows} that the generic section below prints
         "baselines": "baselines_result.json", "gsm8k_calibration": "gsm8k_calibration_result.json", "gate_curve": "gate_curve_result.json", "propagation": "propagation_result.json",
         "clean_stream": "clean_stream_result.json", "e2e_repro": "e2e_repro_result.json", "fit_accuracy": "fit_accuracy_result.json", "alpaca_judge": "alpaca_judge_result.json", "anchor_check": "anchor_check_result.json",
         "baseline_race": "baseline_race_result.json", "local_arms": "local_arms_result.json", "gate_rule": "gate_rule_result.json"}
CREDIBILITY_TITLES = {"baselines": "Classical baselines (TF-IDF + logistic regression) against the tuned runs", "gsm8k_calibration": "GSM8K scorer calibration against lm-eval-harness",
                      "gate_curve": "Gate operating curve on unseen rows", "propagation": "Adapter propagation latency over many promotions",
                      "clean_stream": "Continual learning on a clean stream: frozen, yearly, continual, gated", "e2e_repro": "E2E reproduction of the LoRA paper",
                      "fit_accuracy": "Fit checker memory estimate against measured peaks (held-out configs)",
                      "alpaca_judge": "Alpaca tuned vs base, pairwise judge with position swap",
                      "anchor_check": "Test 8 check: can HuffPost support anchor-only damage",
                      "baseline_race": "Cheap alternatives against the continual LoRA on the same test rows",
                      "local_arms": "LoRA arms retrained on the laptop: frozen, corrected, yearly, continual, replay",
                      "gate_rule": "The gate's burden of proof, re-judged on recorded candidates (post hoc)"}
_NAMES = set(KINDS.values())
_EXTRAS = ("report.md", "cycles.jsonl")


def _iter_files(path: Path) -> Iterable[Tuple[str, bytes, Dict[str, bytes]]]:
    """(source, result bytes, {extra file name: bytes}) for every study result in a zip, a folder, or one result file."""
    path = Path(path)
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            for n in sorted(names):
                leaf = n.rsplit("/", 1)[-1]
                if leaf in _NAMES:
                    base = n[: len(n) - len(leaf)]
                    yield f"{path.name}:{n}", z.read(n), {x: z.read(base + x) for x in _EXTRAS if base + x in names}
    elif path.is_dir():
        for f in sorted(p for p in path.rglob("*") if p.is_file() and p.name in _NAMES):
            yield str(f), f.read_bytes(), {x: f.with_name(x).read_bytes() for x in _EXTRAS if f.with_name(x).is_file()}
    elif path.is_file() and path.name in _NAMES:
        yield str(path), path.read_bytes(), {x: path.with_name(x).read_bytes() for x in _EXTRAS if path.with_name(x).is_file()}


def _compact(res: Dict[str, Any]) -> Dict[str, Any]:
    """What goes into the index line (the full file is kept beside it)."""
    if res["kind"] in CREDIBILITY_TITLES:
        hyp = res.get("hypotheses") or {}
        verdict = res.get("verdict") if isinstance(res.get("verdict"), str) else (("PASS" if res["passed"] else "FAIL") if "passed" in res else (None if "primary_holds" not in hyp else
                                                                                         ("K1 HOLDS" if hyp["primary_holds"] else "K1 DOES NOT HOLD") if hyp["primary_holds"] is not None else "NOT RUN"))
        return {"config": res.get("config"), "summary_table": res.get("summary_table"), "verdict": verdict}
    if res["kind"] == "gate_cycles":
        return {"config": res.get("config"), "summary": res.get("summary"), "margin_sweep": res.get("margin_sweep"), "v1": {k: (res.get("v1") or {}).get(k) for k in ("promoted", "candidate_score", "incumbent_score")}}
    if res["kind"] == "loadtest":
        from infinitune.bench.load_study import summary_rows
        return {"config": res.get("config"), "adapters": {"base_model": (res.get("adapters") or {}).get("base_model")}, "rows": summary_rows(res),
                "capacity": [{"engine": e["engine"], **{k: (e.get("capacity") or {}).get(k) for k in ("status", "reason", "check")}} for e in res.get("engines", []) if e.get("capacity")],
                "swap": [{"engine": e["engine"], "status": (e.get("swap") or {}).get("status"), "reason": (e.get("swap") or {}).get("reason"),
                          "analysis": {k: ((e.get("swap") or {}).get("analysis") or {}).get(k) for k in ("latency_p95_ms", "failed_requests", "load_ms", "rules", "passed")}}
                         for e in res.get("engines", []) if e.get("swap")]}
    if res["kind"] == "serving":
        return {"config": res.get("config"), "adapters": {"base_model": (res.get("adapters") or {}).get("base_model")},
                "engines": [{k: e.get(k) for k in ("engine", "status", "reason", "device", "precision", "version", "first_adapter_load_seconds", "swap", "agreement_with_peft", "note")} |
                            {"throughput": [{k: t.get(k) for k in ("concurrency", "tokens_per_second", "requests_per_second", "errors")} for t in e.get("throughput", [])]} for e in res.get("engines", [])]}
    return {"config": res.get("config"), "cases": [{"preset": c["preset"], "model": c.get("model"), "batch_size": c.get("batch_size"), "grad_accum": c.get("grad_accum"),
                                                    "precision": c.get("precision"), "summary": c.get("summary"), "error": c.get("error")} for c in res.get("cases", [])]}


def ingest_studies(path: Path, studies_dir: Path, label: str = "", tags: Optional[List[str]] = None) -> Dict[str, Any]:
    studies_dir = Path(studies_dir)
    idx = studies_dir / "index.jsonl"
    known = {json.loads(l)["entry_id"] for l in idx.read_text(encoding="utf-8").splitlines() if l.strip()} if idx.is_file() else set()
    added, skipped = [], []
    for source, raw, extras in _iter_files(Path(path)):
        res = json.loads(raw.decode("utf-8"))
        kind = res.get("kind")
        if kind not in KINDS:
            continue
        eid = hashlib.sha256(raw).hexdigest()[:16]
        if eid in known:
            skipped.append(eid)
            continue
        d = studies_dir / eid
        d.mkdir(parents=True, exist_ok=True)
        (d / KINDS[kind]).write_bytes(raw)
        for name, data in extras.items():
            (d / name).write_bytes(data)
        env = res.get("environment") or {}
        entry = {"entry_id": eid, "kind": kind, "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "source": source, "label": label, "tags": list(tags or []),
                 "status": res.get("status"), "quick": bool(res.get("quick")), "hardware": gpu_name(env) or "CPU", "code": (res.get("provenance") or {}).get("code_sha"),
                 "wall_seconds": res.get("wall_seconds"), "file": f"studies/{eid}/{KINDS[kind]}", **_compact(res)}
        with open(idx, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        known.add(eid)
        added.append(eid)
    return {"added": added, "skipped_duplicates": skipped}


def load(studies_dir: Path) -> List[Dict[str, Any]]:
    idx = Path(studies_dir) / "index.jsonl"
    return [json.loads(l) for l in idx.read_text(encoding="utf-8").splitlines() if l.strip()] if idx.is_file() else []


def _f(x: Optional[float], d: int = 2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def _gate_section(e: Dict[str, Any]) -> List[str]:
    cfg = e.get("config") or {}
    from infinitune.bench.gate_cycles import DATASET_SHORT
    L = [f"{cfg.get('model')} + LoRA on {DATASET_SHORT.get(cfg.get('preset'), 'IMDb')}; {cfg.get('rows_per_cycle')} fresh rows per cycle, {cfg.get('n_eval')} trusted test reviews; first model promoted over base: "
         f"{(e.get('v1') or {}).get('promoted')}.", "",
         "| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta |", "|---|---|---|---|---|---|---|---|"]
    for s in e.get("summary") or []:
        ci = s.get("promote_rate_ci95")
        L.append(f"| {s['damage']} | {s['cycles']} | {s['promoted']} | {s['refused']} | {_f(s['promote_rate'])} [{_f(ci[0]) if ci else '-'}, {_f(ci[1]) if ci else '-'}] | "
                 f"{_f(s['mean_candidate_accuracy'], 3)} | {_f(s['mean_incumbent_accuracy'], 3)} | {_f(s['mean_delta'], 3)} |")
    sw = e.get("margin_sweep")
    if sw:
        L += ["", f"Same trained candidates, other non-inferiority margins (offline re-decisions on the recorded per-example scores; the run used {(e.get('config') or {}).get('gate', {}).get('noninferiority_margin')}):", "",
              "| damage | cycles | " + " | ".join(f"margin {m}" for m in sw["margins"]) + " |", "|---|---|" + "---|" * len(sw["margins"])]
        for r in sw["levels"]:
            L.append(f"| {r['damage']} | {r['cycles']} | " + " | ".join(f"{r['promoted_by_margin'][str(m)]} promoted" for m in sw["margins"]) + " |")
    return L


def _throughput_section(e: Dict[str, Any]) -> List[str]:
    L = [f"{(e.get('config') or {}).get('steps')} optimiser steps, {(e.get('config') or {}).get('rounds')} alternating round(s); same weights, rows and adapter, only the training loop differs.", "",
         "| preset | model | batch x accum | system | tokens/s (median) | peak GPU GB | speed ratio | memory ratio |", "|---|---|---|---|---|---|---|---|"]
    for c in e.get("cases") or []:
        if c.get("error"):
            L.append(f"| {c['preset']} | {c.get('model')} | | FAILED | {str(c['error'])[:70]} | | | |")
            continue
        sm = c.get("summary") or {}
        for name, s in (sm.get("systems") or {}).items():
            key = {"infinitune": "infinitune", "infinitune_autocast": "autocast"}.get(name)          # the ratios are against the HF Trainer
            L.append(f"| {c['preset']} | {c.get('model')} | {c.get('batch_size')} x {c.get('grad_accum')} | {name} | {_f(s['tokens_per_second'], 0)} | {_f(s['peak_gpu_gb'])} | "
                     f"{_f(sm.get(f'speed_ratio_{key}_over_hf')) if key else ''} | {_f(sm.get(f'peak_gpu_ratio_{key}_over_hf')) if key else ''} |")
    return L


def _serving_section(e: Dict[str, Any]) -> List[str]:
    cs = (e.get("config") or {}).get("concurrency") or []
    L = [f"{(e.get('adapters') or {}).get('base_model')} with two LoRA adapters, greedy decoding, {(e.get('config') or {}).get('n_requests')} requests per concurrency level. "
         "llama.cpp is built for CPU, so its numbers are not comparable with the GPU engines.", "",
         "| engine | status | device | adapter load s | second adapter s | first request after swap s | " + " | ".join(f"tok/s @{c}" for c in cs) + " | greedy equals PEFT |", "|" + "---|" * (7 + len(cs))]
    for g in e.get("engines") or []:
        if g.get("status") != "ok":
            L.append(f"| {g['engine']} | {g['status']}: {str(g.get('reason'))[:80]} | | | | | " + "| " * len(cs) + "| |")
            continue
        sw, tp, ag = g.get("swap") or {}, {t["concurrency"]: t for t in g.get("throughput") or []}, g.get("agreement_with_peft")
        L.append(f"| {g['engine']} | ok | {g.get('device')} | {_f(g.get('first_adapter_load_seconds'))} | {_f(sw.get('second_adapter_load_seconds'))} | {_f(sw.get('first_request_after_swap_seconds'), 3)} | "
                 + " | ".join(_f(tp.get(c, {}).get("tokens_per_second"), 0) for c in cs) + f" | {_f(ag['exact_match']) if ag else '(reference)' if g['engine'] == 'peft' else '-'} |")
    return L


def _loadtest_section(e: Dict[str, Any]) -> List[str]:
    cfg = e.get("config") or {}
    L = [f"{(e.get('adapters') or {}).get('base_model')} + one LoRA adapter; open-loop Poisson load, {cfg.get('duration_s')} s per level, {cfg.get('max_tokens')} output tokens, "
         f"SLO p95 <= {cfg.get('slo_p95_ms')} ms and errors <= {cfg.get('max_error_rate')}.", "",
         "| engine | path | status | max req/s at SLO | per GPU | p95 ms there | TTFT p95 ms there | tok/s there | saturated |", "|---|---|---|---|---|---|---|---|---|"]
    for r in e.get("rows") or []:
        if r.get("status") != "ok":
            L.append(f"| {r['engine']} | - | {r.get('status')}: {str(r.get('reason'))[:80]} | | | | | | |")
            continue
        L.append(f"| {r['engine']}{' (SIMULATED, not a measurement)' if r.get('simulated') else ''} | {r['path']} | ok | {_f(r.get('max_qps_at_slo'))} | {_f(r.get('max_qps_per_gpu_at_slo'))} | "
                 f"{_f(r.get('p95_ms_at_max'), 0)} | {_f(r.get('ttft_p95_ms_at_max'), 0)} | {_f(r.get('tokens_per_second_at_max'), 0)} | {'yes' if r.get('saturated') else 'no (lower bound)'} |")
    for c in e.get("capacity") or []:
        ck = c.get("check") or {}
        if c.get("status") == "ok":
            L.append(f"\nEstimator ({c['engine']}): calibrated prediction {_f(ck.get('predicted_qps_at_slo'))} req/s vs measured {_f(ck.get('measured_max_qps_at_slo'))} "
                     f"(error {_f((ck.get('relative_error') or 0) * 100, 0)}%, {'out of sample' if ck.get('independent') else 'not independent'}).")
    for sw in e.get("swap") or []:
        a = sw.get("analysis") or {}
        if sw.get("status") != "ok" or not a.get("rules"):
            L.append(f"\nAdapter swaps under load ({sw['engine']}): {sw.get('status')}: {sw.get('reason')}")
            continue
        p95, lm = a.get("latency_p95_ms") or {}, a.get("load_ms") or {}
        L.append(f"\nAdapter swaps under load ({sw['engine']}): **{'PASS' if a.get('passed') else 'FAIL'}**; p95 steady {_f(p95.get('steady'), 0)} ms vs during swaps "
                 f"{_f(p95.get('during_swaps'), 0)} ms; failed requests {a.get('failed_requests')}; {lm.get('n')} loads, p50 {_f(lm.get('p50'), 0)} ms; rules "
                 + ", ".join(f"{k} {'met' if v.get('met') else 'NOT met'}" for k, v in a["rules"].items()) + ".")
    return L


def _credibility_section(e: Dict[str, Any]) -> List[str]:
    t = e.get("summary_table") or {}
    if not t.get("rows"):
        return ["NO TABLE in this result (see the linked file)."]
    L = [f"Verdict: **{e['verdict']}**." if e.get("verdict") else "No automatic verdict; read the table with the report.", "",
         "| " + " | ".join(t["columns"]) + " |", "|" + "---|" * len(t["columns"])]
    L += ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in t["rows"]]
    return L + ["", "Full report: `report.md` next to the result file."]


def render_studies_md(studies_dir: Path) -> str:
    entries = load(studies_dir)
    L = ["# Studies: promotion gate on real fine-tunes, training speed and memory, serving and load tests", "",
         "Generated from `reports/studies/index.jsonl` by `infinitune bench ingest`; do not edit by hand. Each section links to the original result file "
         "(per-cycle decisions, per-round measurements, the full config and environment).", ""]
    if not entries:
        return "\n".join(L + ["No study results yet."])
    titles = {"gate_cycles": "Promotion-gate cycles", "throughput": "Training speed and memory vs plain HF Trainer", "serving": "Serving: PEFT, vLLM, llama.cpp", "loadtest": "Fixed-QPS load test and capacity at a latency SLO", **CREDIBILITY_TITLES}
    for e in entries:
        L += [f"## {titles[e['kind']]}: {e['ingested_at'][:10]} {'QUICK (smoke, not a result) ' if e.get('quick') else ''}{e.get('label') or ''} [{e['entry_id']}]({e['file']})", "",
              f"Hardware {e.get('hardware')}; code `{e.get('code')}`; status {e.get('status')}; wall {_f(e.get('wall_seconds'), 0)} s.", ""]
        L += {"gate_cycles": _gate_section, "throughput": _throughput_section, "serving": _serving_section, "loadtest": _loadtest_section,
               **{k: _credibility_section for k in CREDIBILITY_TITLES}}[e["kind"]](e)
        L.append("")
    return "\n".join(L)
