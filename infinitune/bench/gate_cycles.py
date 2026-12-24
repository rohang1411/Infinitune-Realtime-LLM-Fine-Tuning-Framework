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
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from infinitune.bench import tasks as T
from infinitune.bench.env import gpu_name
from infinitune.bench.guards import Alarm, stop_on
from infinitune.bench.presets import build_config, get_preset
from infinitune.eval.stats import wilson_interval
from infinitune.fsio import append_jsonl, atomic_write_text, load_jsonl
from infinitune.provenance import Provenance

GATE_RESULT_VERSION = 2                # 2: per-example scores are kept, the gate margin is a setting, and the result carries an offline margin sweep
PRESET = "imdb-distilgpt2"
DATASETS = {"imdb-distilgpt2": "stanfordnlp/imdb (train split for training rows, test split for the trusted rows)",
            "yelp-distilgpt2": "fancyzhx/yelp_polarity (train split for training rows, test split for the trusted rows)"}
DATASET_SHORT = {"imdb-distilgpt2": "IMDb", "yelp-distilgpt2": "Yelp polarity"}
CYCLE_STEPS = 180                       # 180 steps x batch 8 = 1,440 rows per cycle; 16 disjoint chunks fit in IMDb's 25,000 training reviews
CYCLE_BATCH = 8
N_EVAL = 500                            # trusted, balanced, from the test split
SWEEP_MARGINS = (0.0, 0.01, 0.02, 0.03, 0.05)
# The confirmation run: the margin picked after looking at the seed-42 sweep, tested on fresh training data (a new seed) with more cycles per level.
CONFIRM = {"margin": 0.03, "seed": 43, "reps": 5}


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


def _bits(scores: Sequence[float]) -> str:
    """0/1 per-example correctness as a string of digits (compact); anything else is kept as a list."""
    return "".join("1" if x == 1.0 else "0" for x in scores) if all(x in (0.0, 1.0) for x in scores) else ""


def _unbits(row_scores: Dict[str, Any], key: str) -> List[float]:
    v = row_scores[key]
    return [float(c) for c in v] if isinstance(v, str) else [float(x) for x in v]


def regate_sweep(cycles: List[Dict[str, Any]], levels: Sequence[Level], gate: Dict[str, Any], margins: Sequence[float] = SWEEP_MARGINS) -> Dict[str, Any]:
    """Re-make every cycle's decision offline under other non-inferiority margins, from the recorded per-example scores (same alpha, bootstrap and rows).
    This is a re-analysis of the same trained candidates, not new training; the margin that was actually used is the one in ``cycles``."""
    from infinitune.eval.gate import GateConfig, evaluate_gate
    out = []
    for lv in levels:
        cs = [c for c in cycles if c["level"] == lv.id and c.get("status") == "ok" and c.get("scores")]
        row: Dict[str, Any] = {"level": lv.id, "damage": lv.describe(), "cycles": len(cs), "promoted_by_margin": {}}
        for m in margins:
            k = 0
            for c in cs:
                cfg = GateConfig(**{**gate, "noninferiority_margin": float(m)})
                d = evaluate_gate(_unbits(c["scores"], "candidate"), _unbits(c["scores"], "incumbent"), cfg, candidate_eval_sha=c["scores"]["eval_sha"], incumbent_eval_sha=c["scores"]["eval_sha"])
                k += bool(d.promote)
            row["promoted_by_margin"][str(m)] = k
        out.append(row)
    return {"margins": [float(m) for m in margins], "levels": out, "note": "offline re-decisions on the recorded per-example scores; the same trained candidates, other margins"}


def render_report(res: Dict[str, Any]) -> str:
    cfg = res["config"]
    L = [f"# Gate cycles on real fine-tunes ({res['status']})", "",
         f"{cfg['model']} + LoRA, {cfg['dataset']}; each cycle trains on {cfg['rows_per_cycle']} fresh rows, scored on {cfg['n_eval']} trusted test reviews that never train. "
         f"Gate: non-inferiority margin {cfg['gate']['noninferiority_margin']}, alpha {cfg['gate']['alpha']}, {cfg['reps']} repetitions per level. "
         f"Hardware: {gpu_name(res.get('environment')) or 'CPU'}.", ""]
    v1 = res.get("v1") or {}
    L += [f"First model (v1): promoted={v1.get('promoted')}, accuracy {v1.get('candidate_score')} vs base {v1.get('incumbent_score')} ({v1.get('reason')})", "",
          "| damage | cycles | promoted | refused | promote rate [95% CI] | mean candidate acc | incumbent acc | mean delta (min..max) |", "|---|---|---|---|---|---|---|---|"]
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"          # noqa: E731
    for s in res["summary"]:
        ci = s["promote_rate_ci95"]
        L.append(f"| {s['damage']} | {s['cycles']} | {s['promoted']} | {s['refused']} | {f(s['promote_rate'], 2)} [{f(ci[0], 2) if ci else '-'}, {f(ci[1], 2) if ci else '-'}] | "
                 f"{f(s['mean_candidate_accuracy'])} | {f(s['mean_incumbent_accuracy'])} | {f(s['mean_delta'], 3)} ({f(s['min_delta'], 3)}..{f(s['max_delta'], 3)}) |")
    sw = res.get("margin_sweep")
    if sw:
        L += ["", f"Same candidates, other non-inferiority margins (accuracy points the new model may lose; offline re-decisions on the recorded scores). Used in the run: {cfg['gate']['noninferiority_margin']}.", "",
              "| damage | cycles | " + " | ".join(f"margin {m}" for m in sw["margins"]) + " |", "|---|---|" + "---|" * len(sw["margins"])]
        for r in sw["levels"]:
            L.append(f"| {r['damage']} | {r['cycles']} | " + " | ".join(f"{r['promoted_by_margin'][str(m)]} promoted" for m in sw["margins"]) + " |")
    L += ["", "Each row of `cycles` in `gate_result.json` has the decision, the paired delta with its interval, the p-value and the reasons the gate gave.", ""]
    return "\n".join(L)


def _first_model(reg_path: Path):
    """The registry with the promoted first model, or None unless its adapter files are really there and pass their digest check."""
    from infinitune.eval.gate import ModelRegistry
    from infinitune.export.adapter import verify_adapter
    try:
        reg = ModelRegistry.load(reg_path)
        path = reg.versions[reg.promoted]["adapter_path"]
        return reg if Path(path).is_dir() and not verify_adapter(Path(path)) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_gate_cycles(root: Path, *, device: Optional[str] = None, precision: Optional[str] = None, seed: int = T.SEED, reps: int = 3, levels: Sequence[Level] = LEVELS,
                    steps: int = CYCLE_STEPS, n_eval: int = N_EVAL, margin: float = 0.0, quick: bool = False, budget_minutes: Optional[float] = None, loaders: Optional[Dict[str, Callable]] = None,
                    tokenizer=None, model=None, name: Optional[str] = None, preset_id: str = PRESET, eval_seed: int = T.SEED, exclude_eval_rows: Optional[Sequence[Dict[str, Any]]] = None,
                    max_pool_rows: int = 24000, min_first_score: Optional[float] = None) -> Dict[str, Any]:
    """Run the plan above; resumable (a finished cycle is read back from ``cycles.jsonl``). Returns the dict written to ``gate_result.json``.
    ``preset_id`` picks the dataset and model (imdb-distilgpt2 or yelp-distilgpt2). ``eval_seed`` and ``exclude_eval_rows`` choose trusted rows that were not used before (the operating-curve
    study draws 1,000 rows with another seed and removes any review that was ever in an earlier trusted set); ``max_pool_rows`` caps how many training rows are loaded (cycles reuse a chunk
    of the pool only after it is used up; the result records ``pool_reused``). ``min_first_score``: stop unless the first model is surely better than this (lower end of its 95% interval).
    Beating the untuned model proves nothing here, because the untuned model never writes a label word and scores 0."""
    from infinitune.bench.env import capture_environment
    from infinitune.config import resolve
    from infinitune.eval.gate import GateConfig, ModelRegistry
    from infinitune.store import RunStore
    from infinitune.train.cycle import run_cycle
    from infinitune.train.executor import _device

    if quick:
        steps, n_eval, reps = min(steps, 12), min(n_eval, 40), min(reps, 1)
    base_p = get_preset(preset_id)
    n_chunks = 1 + len(levels) * reps
    rows_per_cycle = steps * CYCLE_BATCH
    n_ask = n_eval + (max(60, n_eval // 10) if exclude_eval_rows else 0)            # extra rows, so removing earlier ones still leaves n_eval (2,000 of 25,000 reviews meet about 40 of 500 earlier ones)
    p = replace(base_p, max_steps=steps, batch_size=CYCLE_BATCH, grad_accum=1, eval_rows=n_ask, train_rows=min(rows_per_cycle * n_chunks, max_pool_rows), few_shot_k=0)
    name = name or f"gate_{preset_id}" + (f"__margin{margin}" if margin else "") + (f"__seed{seed}" if seed != 42 else "") + ("_quick" if quick else "")      # another seed must not resume from these cycles
    out_dir = Path(root) / "bench" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    store_dir = Path(root) / "gate_store" / name                  # outside bench/, so the big per-run folders are not in the results zip
    cycles_path, res_path = out_dir / "cycles.jsonl", out_dir / "gate_result.json"
    dev = _device(device)
    gate = GateConfig(primary="auto", min_n=min(200, n_eval), alpha=0.05, noninferiority_margin=margin, draws=1000, seed=0)
    t0 = time.time()
    pool, trusted = T.load_task(p, seed, loaders, eval_seed=eval_seed)
    removed = 0
    if exclude_eval_rows:
        seen = {r["input"] for r in exclude_eval_rows}
        kept = [r for r in trusted if r["input"] not in seen]
        removed = len(trusted) - len(kept)
        trusted = kept[:n_eval]
        if len(trusted) < n_eval:
            raise RuntimeError(f"only {len(trusted)} trusted rows remain after removing earlier evaluation rows (wanted {n_eval})")
    else:
        trusted = trusted[:n_eval]
    pool_reused = len(pool) < rows_per_cycle * n_chunks
    chunk = lambda i: [pool[(i * rows_per_cycle + j) % len(pool)] for j in range(rows_per_cycle)]            # noqa: E731
    eval_sha = _fingerprint(trusted)
    cfg_of = lambda s, sd=seed: resolve(raw=build_config(replace(p, max_steps=s), device=dev if device else None, precision=precision, seed=sd)).data       # noqa: E731
    base_cfg = cfg_of(steps)
    config_hash = hashlib.sha256(json.dumps({"preset": asdict(p), "cfg": base_cfg, "gate": asdict(gate), "levels": [asdict(lv) for lv in levels], "reps": reps, "seed": seed},
                                            sort_keys=True, default=str).encode()).hexdigest()
    res: Dict[str, Any] = {"status": "incomplete", "kind": "gate_cycles", "gate_result_version": GATE_RESULT_VERSION, "name": name, "quick": quick, "seed": seed, "device": dev,
                           "environment": capture_environment(), "provenance": Provenance.capture(seed=seed, config_hash=config_hash, n=len(trusted)).to_dict(),
                           "config": {"preset": preset_id, "model": p.model, "dataset": DATASETS.get(preset_id, preset_id), "eval_seed": eval_seed, "eval_rows_removed_as_seen_before": removed,
                                      "steps_per_cycle": steps, "undertrained_steps": next((int(lv.value) for lv in levels if lv.kind == "undertrained"), None),
                                      "rows_per_cycle": rows_per_cycle, "n_eval": len(trusted), "reps": reps, "levels": [asdict(lv) for lv in levels], "gate": asdict(gate),
                                      "resolved": base_cfg, "config_hash": config_hash, "eval_rows_sha": eval_sha, "pool_reused": pool_reused, "pool_rows": len(pool)},
                           "cycles": []}

    done = {c["cycle"]: c for c in load_jsonl(cycles_path) if c.get("scores")}                  # a line cut off by a kill is dropped; its cycle runs again
    store = RunStore(store_dir)
    reg_path = store_dir / "registry_v1.json"

    def record(c: Dict[str, Any]) -> None:
        done[c["cycle"]] = c
        append_jsonl(cycles_path, c)

    def cycle_row(cid: str, level: str, rep: Optional[int], r, rows: Sequence[Dict[str, Any]], seconds: float, **extra) -> Dict[str, Any]:
        d = r.decision
        return {"cycle": cid, "level": level, "rep": rep, "status": "ok" if r.ok else "error", "reason": r.reason, "run_id": r.run_id, "version": r.version, "incumbent": r.incumbent,
                "promoted": bool(r.promoted), "gate_promote": bool(d.promote) if d else None, "candidate_score": r.candidate_score, "incumbent_score": r.incumbent_score,
                "delta": d.delta if d else None, "ci95": d.ci95 if d else None, "p_value": d.p_value if d else None, "n": d.n if d else None,
                "gate_reasons": list(d.reasons) if d else [], "train_rows_sha": _fingerprint(rows), "seconds": round(seconds, 1), **extra,
                "scores": ({"eval_sha": r.eval_sha, "candidate": _bits(r.candidate_scores) or r.candidate_scores, "incumbent": _bits(r.incumbent_scores) or r.incumbent_scores}
                           if r.candidate_scores is not None else None)}

    def save(status: str) -> Dict[str, Any]:
        res["cycles"] = [done[k] for k in sorted(done, key=lambda k: (done[k].get("order", 0)))]
        res["summary"] = summarise(list(done.values()), levels)
        res["margin_sweep"] = regate_sweep(list(done.values()), levels, asdict(gate))
        res["status"] = status
        res["wall_seconds"] = round(time.time() - t0, 1)
        atomic_write_text(out_dir / "report.md", render_report(res))
        atomic_write_text(res_path, json.dumps(res, indent=2, default=str))
        return res

    try:
        # 1. the first model has to beat the untuned base model
        registry = _first_model(reg_path) if done.get("v1", {}).get("status") == "ok" else None
        if registry is None and any(k != "v1" for k in done):
            # every later cycle was compared with that exact first model; a retrained one is a different incumbent, so old and new cycles must not be mixed
            _say(f"the first model of the {len(done)} recorded cycles is gone; keeping them in cycles.superseded.jsonl and starting this study again")
            os.replace(cycles_path, out_dir / "cycles.superseded.jsonl")
            done.clear()
        if registry is not None:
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
        if min_first_score is not None:
            v, n = done["v1"]["candidate_score"], done["v1"]["n"] or len(trusted)
            low = wilson_interval(int(round(v * n)), n)[0]
            if low < min_first_score:
                stop_on([Alarm("gate/first_model", f"the first model scores {v:.3f} on {n} trusted rows (lower end of the 95% interval {low:.3f}); a working sentiment model must be above {min_first_score:.2f}. "
                                                   "Every later decision would compare with a broken incumbent")], res.setdefault("guards", {}))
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
