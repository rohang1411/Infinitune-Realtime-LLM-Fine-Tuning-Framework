"""Gate cycles on real fine-tunes: how often does the promotion gate block a bad update, and how often does it let a good one through?

What it does (real IMDb reviews, real DistilGPT-2 + LoRA training, the same ``run_cycle`` the service uses):

  1. Train the first model (v1) on clean rows. It must beat the untuned base model to be promoted, and it becomes the incumbent.
  2. For every "level" below, repeat ``reps`` times: train a candidate on its OWN disjoint rows, with the damage of that level applied, then run the normal
     cycle (score candidate and incumbent on the same trusted rows, paired test, promote or refuse). Each cycle starts from a copy of the registry that has
     v1 promoted, so cycles do not influence each other.

     * ``clean``         no damage (the gate should not refuse good updates too often)
     * ``flip10/25/50``  that fraction of the training labels swapped (the label-poisoning case)
     * ``undertrained``  clean rows but only a few steps (a candidate that is simply worse)

  3. Write what happened, row by row, and the counts per level. The trusted evaluation rows are from IMDb's test split and never train.

Nothing is assumed about the outcome: the counts come from the recorded decisions. With few reps the rates are wide (Wilson intervals are given), and a
single dataset, model and gate setting is covered. A mild damage level may well be promoted; the result says so if it is.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import shutil
import sys
import time
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from infinitune.bench import tasks as T
from infinitune.bench.presets import build_config, get_preset
from infinitune.eval.stats import wilson_interval
from infinitune.provenance import Provenance

GATE_RESULT_VERSION = 1
PRESET = "imdb-distilgpt2"
CYCLE_STEPS = 180                       # 180 steps x batch 8 = 1,440 rows per cycle; 16 disjoint chunks fit in IMDb's 25,000 training reviews
CYCLE_BATCH = 8
N_EVAL = 500                            # trusted, balanced, from the test split


@dataclass(frozen=True)
class Level:
    id: str
    kind: str                           # clean | flip | undertrained
    value: float = 0.0                  # fraction of labels flipped, or the (small) number of training steps

    def describe(self) -> str:
        return {"clean": "no damage", "flip": f"{self.value:.0%} of labels flipped", "undertrained": f"only {int(self.value)} training steps"}[self.kind]


LEVELS: Tuple[Level, ...] = (Level("clean", "clean"), Level("flip10", "flip", 0.10), Level("flip25", "flip", 0.25), Level("flip50", "flip", 0.50),
                             Level("undertrained", "undertrained", 15))


def _say(msg: str) -> None:
    print(f"[gate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def flip_labels(rows: Sequence[Dict[str, Any]], fraction: float, seed: int) -> List[Dict[str, Any]]:
    """Swap positive/negative on exactly round(fraction * n) randomly chosen rows (the same rows for the same seed)."""
    out = [dict(r) for r in rows]
    k = int(round(fraction * len(out)))
    for i in random.Random(seed).sample(range(len(out)), k):
        out[i]["label"] = "negative" if out[i]["label"] == "positive" else "positive"
        if "label_raw" in out[i]:
            out[i]["label_raw"] = out[i]["label"]
    return out


def _fingerprint(rows: Sequence[Dict[str, Any]]) -> str:
    return T.rows_fingerprint(list(rows))


def summarise(cycles: List[Dict[str, Any]], levels: Sequence[Level]) -> List[Dict[str, Any]]:
    """Counts per level from the recorded decisions only."""
    out = []
    for lv in levels:
        cs = [c for c in cycles if c["level"] == lv.id and c.get("status") == "ok"]
        n, k = len(cs), sum(1 for c in cs if c["promoted"])
        ci = wilson_interval(k, n)
        deltas = [c["delta"] for c in cs if c.get("delta") is not None]
        out.append({"level": lv.id, "damage": lv.describe(), "cycles": n, "promoted": k, "refused": n - k, "promote_rate": (k / n) if n else None,
                    "promote_rate_ci95": list(ci) if ci else None, "mean_candidate_accuracy": (sum(c["candidate_score"] for c in cs) / n) if n else None,
                    "mean_incumbent_accuracy": (sum(c["incumbent_score"] for c in cs) / n) if n else None,
                    "mean_delta": (sum(deltas) / len(deltas)) if deltas else None, "min_delta": min(deltas) if deltas else None, "max_delta": max(deltas) if deltas else None,
                    "failed_cycles": sum(1 for c in cycles if c["level"] == lv.id and c.get("status") != "ok")})
    return out


def render_report(res: Dict[str, Any]) -> str:
    cfg = res["config"]
    L = [f"# Gate cycles on real fine-tunes ({res['status']})", "",
         f"{cfg['model']} + LoRA, {cfg['dataset']}; each cycle trains on {cfg['rows_per_cycle']} fresh rows, scored on {cfg['n_eval']} trusted test reviews that never train. "
         f"Gate: non-inferiority margin {cfg['gate']['noninferiority_margin']}, alpha {cfg['gate']['alpha']}, {cfg['reps']} repetitions per level. "
         f"Hardware: {(res.get('environment') or {}).get('gpu_name') or 'CPU'}.", ""]
    v1 = res.get("v1") or {}
    L += [f"First model (v1): promoted={v1.get('promoted')}, accuracy {v1.get('candidate_score')} vs base {v1.get('incumbent_score')} ({v1.get('reason')})", "",
          "| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta (min..max) |", "|---|---|---|---|---|---|---|---|"]
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"          # noqa: E731
    for s in res["summary"]:
        ci = s["promote_rate_ci95"]
        L.append(f"| {s['damage']} | {s['cycles']} | {s['promoted']} | {s['refused']} | {f(s['promote_rate'], 2)} [{f(ci[0], 2) if ci else '-'}, {f(ci[1], 2) if ci else '-'}] | "
                 f"{f(s['mean_candidate_accuracy'])} | {f(s['mean_incumbent_accuracy'])} | {f(s['mean_delta'], 3)} ({f(s['min_delta'], 3)}..{f(s['max_delta'], 3)}) |")
    L += ["", "Each row of `cycles` in `gate_result.json` has the decision, the paired delta with its interval, the p-value and the reasons the gate gave.", ""]
    return "\n".join(L)


def run_gate_cycles(root: Path, *, device: Optional[str] = None, precision: Optional[str] = None, seed: int = T.SEED, reps: int = 3, levels: Sequence[Level] = LEVELS,
                    steps: int = CYCLE_STEPS, n_eval: int = N_EVAL, quick: bool = False, budget_minutes: Optional[float] = None, loaders: Optional[Dict[str, Callable]] = None,
                    tokenizer=None, model=None, name: Optional[str] = None) -> Dict[str, Any]:
    """Run the plan above; resumable (a finished cycle is read back from ``cycles.jsonl``). Returns the dict written to ``gate_result.json``."""
    from infinitune.bench.env import capture_environment
    from infinitune.config import resolve
    from infinitune.eval.gate import GateConfig, ModelRegistry
    from infinitune.store import RunStore
    from infinitune.train.cycle import run_cycle
    from infinitune.train.executor import _device

    if quick:
        steps, n_eval, reps = min(steps, 12), min(n_eval, 40), min(reps, 1)
    base_p = get_preset(PRESET)
    n_chunks = 1 + len(levels) * reps
    rows_per_cycle = steps * CYCLE_BATCH
    p = replace(base_p, max_steps=steps, batch_size=CYCLE_BATCH, grad_accum=1, eval_rows=n_eval, train_rows=min(rows_per_cycle * n_chunks, 24000), few_shot_k=0)
    name = name or f"gate_{PRESET}" + ("_quick" if quick else "")
    out_dir = Path(root) / "bench" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    store_dir = Path(root) / "gate_store" / name                  # outside bench/, so the big per-run folders are not in the results zip
    cycles_path, res_path = out_dir / "cycles.jsonl", out_dir / "gate_result.json"
    dev = _device(device)
    gate = GateConfig(primary="auto", min_n=min(200, n_eval), alpha=0.05, draws=1000, seed=0)
    t0 = time.time()
    pool, trusted = T.load_task(p, seed, loaders)
    pool_reused = len(pool) < rows_per_cycle * n_chunks
    chunk = lambda i: [pool[(i * rows_per_cycle + j) % len(pool)] for j in range(rows_per_cycle)]            # noqa: E731
    eval_sha = _fingerprint(trusted)
    cfg_of = lambda s, sd=seed: resolve(raw=build_config(replace(p, max_steps=s), device=dev if device else None, precision=precision, seed=sd)).data       # noqa: E731
    base_cfg = cfg_of(steps)
    config_hash = hashlib.sha256(json.dumps({"preset": asdict(p), "cfg": base_cfg, "gate": asdict(gate), "levels": [asdict(lv) for lv in levels], "reps": reps, "seed": seed},
                                            sort_keys=True, default=str).encode()).hexdigest()
    res: Dict[str, Any] = {"status": "incomplete", "kind": "gate_cycles", "gate_result_version": GATE_RESULT_VERSION, "name": name, "quick": quick, "seed": seed, "device": dev,
                           "environment": capture_environment(), "provenance": Provenance.capture(seed=seed, config_hash=config_hash, n=len(trusted)).to_dict(),
                           "config": {"preset": PRESET, "model": p.model, "dataset": "stanfordnlp/imdb (train split for training rows, test split for the trusted rows)",
                                      "steps_per_cycle": steps, "undertrained_steps": next((int(lv.value) for lv in levels if lv.kind == "undertrained"), None),
                                      "rows_per_cycle": rows_per_cycle, "n_eval": len(trusted), "reps": reps, "levels": [asdict(lv) for lv in levels], "gate": asdict(gate),
                                      "resolved": base_cfg, "config_hash": config_hash, "eval_rows_sha": eval_sha, "pool_reused": pool_reused, "pool_rows": len(pool)},
                           "cycles": []}

    done = {json.loads(l)["cycle"]: json.loads(l) for l in cycles_path.read_text(encoding="utf-8").splitlines() if l.strip()} if cycles_path.is_file() else {}
    store = RunStore(store_dir)
    reg_path = store_dir / "registry_v1.json"

    def record(c: Dict[str, Any]) -> None:
        done[c["cycle"]] = c
        with open(cycles_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(c, sort_keys=True, default=str) + "\n")

    def cycle_row(cid: str, level: str, rep: Optional[int], r, rows: Sequence[Dict[str, Any]], seconds: float, **extra) -> Dict[str, Any]:
        d = r.decision
        return {"cycle": cid, "level": level, "rep": rep, "status": "ok" if r.ok else "error", "reason": r.reason, "run_id": r.run_id, "version": r.version, "incumbent": r.incumbent,
                "promoted": bool(r.promoted), "gate_promote": bool(d.promote) if d else None, "candidate_score": r.candidate_score, "incumbent_score": r.incumbent_score,
                "delta": d.delta if d else None, "ci95": d.ci95 if d else None, "p_value": d.p_value if d else None, "n": d.n if d else None,
                "gate_reasons": list(d.reasons) if d else [], "train_rows_sha": _fingerprint(rows), "seconds": round(seconds, 1), **extra}

    def save(status: str) -> Dict[str, Any]:
        res["cycles"] = [done[k] for k in sorted(done, key=lambda k: (done[k].get("order", 0)))]
        res["summary"] = summarise(list(done.values()), levels)
        res["status"] = status
        res["wall_seconds"] = round(time.time() - t0, 1)
        res_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        (out_dir / "report.md").write_text(render_report(res), encoding="utf-8")
        return res

    try:
        # 1. the first model has to beat the untuned base model
        if "v1" in done and reg_path.is_file() and done["v1"].get("status") == "ok":
            registry = ModelRegistry.load(reg_path)
            _say("v1 already trained; reading it back")
        else:
            _say(f"v1: training on {rows_per_cycle} clean rows ({steps} steps on {dev})")
            registry = ModelRegistry()
            t1 = time.time()
            r = run_cycle(store, registry, copy.deepcopy(base_cfg), records=chunk(0), gate=gate, eval_records=trusted, max_eval_rows=None, tokenizer=tokenizer, model=model, registry_path=reg_path)
            record(cycle_row("v1", "v1", None, r, chunk(0), time.time() - t1, order=0))
            if not r.promoted:
                res["v1"] = done["v1"]
                res["reason"] = f"the first model was not promoted ({r.reason}); the later cycles need an incumbent, so none was run"
                return save("error")
        res["v1"] = done["v1"]
        snapshot = registry.to_dict()
        order = 0
        for lv in levels:
            for rep in range(reps):
                order += 1
                cid = f"{lv.id}_rep{rep + 1}"
                if cid in done and done[cid].get("status") == "ok":
                    continue
                if budget_minutes is not None and (time.time() - t0) / 60 > budget_minutes:
                    _say(f"budget of {budget_minutes} min used; not starting {cid}")
                    return save("incomplete")
                cseed = seed * 1000 + order
                rows = chunk(order)
                use_steps = int(lv.value) if lv.kind == "undertrained" else steps
                if lv.kind == "flip":
                    rows = flip_labels(rows, lv.value, cseed)
                _say(f"{cid}: {lv.describe()} ({len(rows)} rows, {use_steps} steps)")
                t1 = time.time()
                reg = ModelRegistry.from_dict(copy.deepcopy(snapshot))
                try:
                    r = run_cycle(store, reg, cfg_of(use_steps, cseed), records=rows, gate=gate, eval_records=trusted, max_eval_rows=None, tokenizer=tokenizer, model=model)
                    row = cycle_row(cid, lv.id, rep + 1, r, rows, time.time() - t1, order=order, steps=use_steps, damage=lv.describe())
                    if r.run_id:                                    # the checkpoints and the exported adapter are not needed once the decision is recorded
                        for sub in ("checkpoints", "bundle"):
                            shutil.rmtree(store.path(r.run_id) / sub, ignore_errors=True)
                except Exception as exc:                            # noqa: BLE001 - a failed cycle is recorded with its error, and the others still run
                    import traceback
                    row = {"cycle": cid, "level": lv.id, "rep": rep + 1, "status": "error", "reason": f"{type(exc).__name__}: {exc}", "order": order,
                           "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:], "promoted": False, "seconds": round(time.time() - t1, 1)}
                    print(row["traceback"], file=sys.stderr, flush=True)
                record(row)
                save("incomplete")
                _say(f"{cid}: promoted={row['promoted']} delta={row.get('delta')} ({row['seconds']}s)")
        return save("ok" if all(c.get("status") == "ok" for c in done.values()) else "error")
    finally:
        store.close()


# ----- ledger side: keep every gate result next to the benchmark ledger ------------------------------------------------------------------------------------

def _iter_gate_files(path: Path) -> Iterable[Tuple[str, bytes, Optional[bytes], Optional[bytes]]]:
    """(source, gate_result.json bytes, report.md bytes or None, cycles.jsonl bytes or None) from a zip, a folder, or one gate_result.json."""
    path = Path(path)
    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            for n in sorted(names):
                if n.endswith("gate_result.json"):
                    base = n[: -len("gate_result.json")]
                    yield f"{path.name}:{n}", z.read(n), (z.read(base + "report.md") if base + "report.md" in names else None), (z.read(base + "cycles.jsonl") if base + "cycles.jsonl" in names else None)
    elif path.is_dir():
        for f in sorted(path.rglob("gate_result.json")):
            rep, cyc = f.with_name("report.md"), f.with_name("cycles.jsonl")
            yield str(f), f.read_bytes(), (rep.read_bytes() if rep.is_file() else None), (cyc.read_bytes() if cyc.is_file() else None)
    elif path.is_file() and path.name == "gate_result.json":
        rep, cyc = path.with_name("report.md"), path.with_name("cycles.jsonl")
        yield str(path), path.read_bytes(), (rep.read_bytes() if rep.is_file() else None), (cyc.read_bytes() if cyc.is_file() else None)


def ingest_gates(path: Path, gates_dir: Path, label: str = "", tags: Optional[List[str]] = None) -> Dict[str, Any]:
    """Append gate results to ``gates_dir/index.jsonl`` (id = SHA-256[:16] of the file, so re-adding the same file does nothing) and keep the original files."""
    gates_dir = Path(gates_dir)
    idx = gates_dir / "index.jsonl"
    known = {json.loads(l)["entry_id"] for l in idx.read_text(encoding="utf-8").splitlines() if l.strip()} if idx.is_file() else set()
    added, skipped = [], []
    for source, raw, rep, cyc in _iter_gate_files(Path(path)):
        res = json.loads(raw.decode("utf-8"))
        if res.get("kind") != "gate_cycles":
            continue
        eid = hashlib.sha256(raw).hexdigest()[:16]
        if eid in known:
            skipped.append(eid)
            continue
        d = gates_dir / eid
        d.mkdir(parents=True, exist_ok=True)
        (d / "gate_result.json").write_bytes(raw)
        if rep is not None:
            (d / "report.md").write_bytes(rep)
        if cyc is not None:
            (d / "cycles.jsonl").write_bytes(cyc)
        env = res.get("environment") or {}
        entry = {"entry_id": eid, "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "source": source, "label": label, "tags": list(tags or []), "status": res.get("status"),
                 "quick": bool(res.get("quick")), "hardware": env.get("gpu_name") or "CPU", "code": (res.get("provenance") or {}).get("code_sha"), "config": res.get("config"),
                 "summary": res.get("summary"), "v1": {k: (res.get("v1") or {}).get(k) for k in ("promoted", "candidate_score", "incumbent_score")}, "wall_seconds": res.get("wall_seconds")}
        with open(idx, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        known.add(eid)
        added.append(eid)
    return {"added": added, "skipped_duplicates": skipped}


def render_gates_md(gates_dir: Path) -> str:
    idx = Path(gates_dir) / "index.jsonl"
    entries = [json.loads(l) for l in idx.read_text(encoding="utf-8").splitlines() if l.strip()] if idx.is_file() else []
    L = ["# Promotion-gate results on real fine-tunes", "",
         "Generated from `reports/gates/index.jsonl` by `infinitune bench ingest`; do not edit by hand. Each section links to the original `gate_result.json`, which has one row per cycle "
         "(decision, paired difference with its interval, p-value, gate reasons, fingerprint of the exact training rows).", ""]
    if not entries:
        return "\n".join(L + ["No gate runs yet."])
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"          # noqa: E731
    for e in entries:
        cfg = e.get("config") or {}
        L += [f"## {e['ingested_at'][:10]} {'QUICK (smoke, not a result) ' if e.get('quick') else ''}{e.get('label') or ''} [{e['entry_id']}](gates/{e['entry_id']}/gate_result.json)", "",
              f"{cfg.get('model')} + LoRA on IMDb; {cfg.get('rows_per_cycle')} fresh rows per cycle, {cfg.get('n_eval')} trusted test reviews; hardware {e.get('hardware')}; status {e.get('status')}; "
              f"first model promoted over base: {(e.get('v1') or {}).get('promoted')}.", "",
              "| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta |", "|---|---|---|---|---|---|---|---|"]
        for s in e.get("summary") or []:
            ci = s.get("promote_rate_ci95")
            L.append(f"| {s['damage']} | {s['cycles']} | {s['promoted']} | {s['refused']} | {f(s['promote_rate'])} [{f(ci[0]) if ci else '-'}, {f(ci[1]) if ci else '-'}] | "
                     f"{f(s['mean_candidate_accuracy'], 3)} | {f(s['mean_incumbent_accuracy'], 3)} | {f(s['mean_delta'], 3)} |")
        L.append("")
    return "\n".join(L)
