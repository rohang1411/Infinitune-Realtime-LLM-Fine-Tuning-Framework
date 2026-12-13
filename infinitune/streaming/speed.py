"""Speed: measure, on the hardware the run is on, which speed-only settings make the real trainer faster, and keep the experiment honest while doing so.

Two kinds of setting are kept apart:

* EXPERIMENT settings define what is being measured (model, precision, batch shape, learning rate, LoRA shape, gate sets and margins, seeds, ...). They are frozen in the
  pre-registration. ``require_same_experiment`` refuses to continue a registered run if any of them differs now.
* SPEED settings change only how fast the same computation runs: ``gradient_checkpointing`` (recompute instead of store activations; same numbers), ``cleanup_every_steps`` (how
  often Python's garbage collector runs and the GPU allocator cache is emptied; no numbers involved) and ``gate_batch_size`` (how many rows are scored per forward pass). They may be
  chosen per machine.

The probe runs the REAL trainer for a few dozen steps per variant, reports seconds per step, peak memory and how far the trained adapter is from the as-run variant, and adopts a variant
only when it is clearly faster, fits in memory and gives the same adapter within the stated tolerance. A variant that changes the maths (a different micro-batch split) is measured and
reported but never adopted here: it would need a new pre-registration.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SPEED_FIELDS: Tuple[str, ...] = ("gradient_checkpointing", "cleanup_every_steps", "gate_batch_size")
# not part of the experiment's definition: hardware, budget, probe sizing, and which seeds this invocation runs (membership is checked separately)
NOT_FROZEN: Tuple[str, ...] = SPEED_FIELDS + ("device", "max_gpu_hours", "seeds", "probe_max_rows", "probe_eval_rows", "speed", "exploratory_arms", "inherit_prereg")

MIN_SPEEDUP = 0.05                 # a variant must be at least 5% faster than the as-run one to be adopted (below that it is noise)
MIN_GATE_SPEEDUP = 0.10
ADAPTER_REL_TOL = 0.05             # relative distance between the adapters trained by two variants (same data, same seed) that still counts as "the same computation"
GATE_AGREEMENT = 0.99              # share of identical predictions between two gate batch sizes
GATE_LOGP_TOL = 0.25               # largest allowed difference of a summed label log-probability (fp16 logits at magnitude 20 have a resolution of 0.016)
MEMORY_HEADROOM = 0.85             # a variant may use at most this share of the GPU's memory


class SettingsChanged(SystemExit):
    """Raised (as a clean exit message) when a registered run is asked to continue with different experiment settings."""


def _norm(v: Any) -> Any:
    return json.loads(json.dumps(v, default=list))


def require_same_experiment(s: Any, prereg: Dict[str, Any], *, seed: Optional[int] = None) -> None:
    """Refuse to run a stage of a pre-registered experiment if an experiment setting differs from the frozen one. Speed settings, hardware and budget may differ."""
    import dataclasses
    now = _norm(dataclasses.asdict(s))
    frozen = _norm(prereg.get("settings", {}))
    diffs = [f"{k}: registered {frozen[k]!r}, now {now.get(k)!r}" for k in sorted(frozen) if k not in NOT_FROZEN and k in now and frozen[k] != now[k]]
    if seed is not None and seed not in prereg.get("seeds", []):
        diffs.append(f"seed {seed} is not one of the registered seeds {prereg.get('seeds')}")
    if diffs:
        raise SettingsChanged("the settings differ from the pre-registration " + str(prereg.get("sha256", ""))[:12] + " in an experiment setting, so this stage was NOT run:\n  - "
                              + "\n  - ".join(diffs) + "\nChange the notebook settings back (only speed settings, hardware and the budget may differ), or start a new work folder for a new experiment.")


def apply_profile(s: Any, profile: Dict[str, Any]) -> Dict[str, Any]:
    """Set the adopted speed settings on ``s``. Returns what was changed. Only SPEED_FIELDS can be set from a profile."""
    changed = {}
    names = {f.name for f in dc_fields(s)}
    for k, v in (profile.get("chosen") or {}).items():
        if k in SPEED_FIELDS and k in names and getattr(s, k) != v:
            changed[k] = [getattr(s, k), v]
            setattr(s, k, v)
    return changed


def load_profile(work: Path) -> Optional[Dict[str, Any]]:
    p = Path(work) / "speed" / "speed_profile.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


# ------------------------------------------------------------------------------------------------ pure helpers
def median_step_time(step_times: Sequence[float], skip: int = 6) -> Optional[float]:
    """Median seconds per optimizer step, ignoring the first ``skip`` steps (kernel selection, allocator and tokenizer warm-up)."""
    xs = [float(x) for x in list(step_times)[skip:] if x is not None and math.isfinite(float(x)) and float(x) > 0]
    return statistics.median(xs) if len(xs) >= 3 else None


def adapter_rel_distance(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """||a - b|| / ||b|| over all adapter tensors (float64). Infinite when the two adapters do not have the same keys or shapes."""
    if set(a) != set(b):
        return float("inf")
    num = den = 0.0
    for k in a:
        x, y = a[k].detach().double().cpu().numpy(), b[k].detach().double().cpu().numpy()
        if x.shape != y.shape:
            return float("inf")
        num += float(((x - y) ** 2).sum())
        den += float((y ** 2).sum())
    return math.sqrt(num) / math.sqrt(den) if den > 0 else (0.0 if num == 0 else float("inf"))


# The variants, in the order they are tried. ``same_math`` variants may be adopted; the others are only measured.
VARIANTS: List[Dict[str, Any]] = [
    {"name": "as_run", "overrides": {}, "same_math": True,
     "what": "the settings of the pre-registered runs: garbage collection and cache emptying after EVERY step, activations recomputed (gradient checkpointing)"},
    {"name": "cleanup_every_50", "overrides": {"cleanup_every_steps": 50}, "same_math": True,
     "what": "as above, but the allocator cache is emptied every 50 steps instead of every step (the numbers are untouched; the GPU stops re-allocating its memory every step)"},
    {"name": "cleanup_every_50_no_checkpointing", "overrides": {"cleanup_every_steps": 50, "gradient_checkpointing": False}, "same_math": True,
     "what": "as above, and activations are stored instead of recomputed (about a third less compute per step, more memory)"},
    {"name": "micro_batch_16_not_adopted", "overrides": {"cleanup_every_steps": 50, "gradient_checkpointing": False, "batch_size": 16, "accum": 1}, "same_math": False,
     "what": "ONE micro-batch of 16 records instead of two of 8 (fewer, larger kernels). Splits the 16 records differently, so the dropout masks and the averaging differ: measured only, it would need a new pre-registration"},
]


def choose(results: Dict[str, Dict[str, Any]], *, gpu_total_gb: Optional[float], reserve_gb: float = 0.0) -> Tuple[Dict[str, Any], List[str], str]:
    """From the measured variants pick the speed settings to use. Returns (chosen overrides, plain-language notes, name of the chosen variant).
    ``reserve_gb`` is the memory the gate's scoring needs on top of training (it runs inside the same process, at every check)."""
    notes: List[str] = []
    base = results.get("as_run")
    if not base or base.get("s_per_step") is None:
        return {}, ["the as-run variant produced no timing, so nothing was changed"], "as_run"
    best_name, best = "as_run", base
    for v in VARIANTS:
        r = results.get(v["name"])
        if v["name"] == "as_run" or not v["same_math"] or r is None:
            continue
        if r.get("failed"):
            notes.append(f"{v['name']}: not usable ({r['failed']})")
            continue
        if r["s_per_step"] is None:
            notes.append(f"{v['name']}: no timing")
            continue
        if gpu_total_gb and r.get("peak_gb") is not None and r["peak_gb"] + reserve_gb > MEMORY_HEADROOM * gpu_total_gb:
            notes.append(f"{v['name']}: peak memory {r['peak_gb']:.1f} GB (+ {reserve_gb:.1f} GB for the gate's scoring) is above {MEMORY_HEADROOM:.0%} of the {gpu_total_gb:.1f} GB GPU; rejected")
            continue
        if r.get("adapter_rel_distance") is None or r["adapter_rel_distance"] > ADAPTER_REL_TOL:
            notes.append(f"{v['name']}: the trained adapter differs from the as-run one by {r.get('adapter_rel_distance')} (tolerance {ADAPTER_REL_TOL}); rejected")
            continue
        gain = 1 - r["s_per_step"] / best["s_per_step"]
        if gain >= MIN_SPEEDUP:
            best_name, best = v["name"], r
            notes.append(f"{v['name']}: {r['s_per_step']:.3f} s/step ({gain:.0%} faster than the previous best), adapter distance {r['adapter_rel_distance']:.4f}, adopted so far")
        else:
            notes.append(f"{v['name']}: {r['s_per_step']:.3f} s/step, less than {MIN_SPEEDUP:.0%} faster than {best_name}; not adopted")
    chosen = {k: v for k, v in next(x for x in VARIANTS if x["name"] == best_name)["overrides"].items() if k in SPEED_FIELDS}
    return chosen, notes, best_name


def choose_gate_batch(results: Dict[int, Dict[str, Any]], current: int, *, train_peak_gb: float = 0.0, gpu_total_gb: Optional[float] = None) -> Tuple[int, List[str]]:
    notes: List[str] = []
    ref = results.get(current)
    if not ref or ref.get("wall_s") is None:
        return current, ["the current gate batch size produced no timing; unchanged"]
    best, best_wall = current, ref["wall_s"]
    for bs in sorted(results):
        r = results[bs]
        if bs == current:
            continue
        if r.get("failed"):
            notes.append(f"gate batch {bs}: not usable ({r['failed']})")
            continue
        if gpu_total_gb and r.get("peak_gb") is not None and train_peak_gb + r["peak_gb"] > MEMORY_HEADROOM * gpu_total_gb:
            notes.append(f"gate batch {bs}: peak {r['peak_gb']:.1f} GB on top of training's {train_peak_gb:.1f} GB is above {MEMORY_HEADROOM:.0%} of the {gpu_total_gb:.1f} GB GPU; rejected")
            continue
        if r["agreement"] < GATE_AGREEMENT or r["max_abs_logp_diff"] > GATE_LOGP_TOL:
            notes.append(f"gate batch {bs}: predictions agree {r['agreement']:.1%}, largest log-probability difference {r['max_abs_logp_diff']:.3f}; outside the tolerance, rejected")
            continue
        gain = 1 - r["wall_s"] / best_wall
        if gain >= MIN_GATE_SPEEDUP:
            best, best_wall = bs, r["wall_s"]
            notes.append(f"gate batch {bs}: {r['wall_s']:.1f} s for the probe rows ({gain:.0%} faster), agreement {r['agreement']:.1%}, adopted so far")
        else:
            notes.append(f"gate batch {bs}: {r['wall_s']:.1f} s, less than {MIN_GATE_SPEEDUP:.0%} faster; not adopted")
    return best, notes


# ------------------------------------------------------------------------------------------------ the probe
def run_probe(work: Path, s: Any, *, train_variant: Callable[[Dict[str, Any], str], Dict[str, Any]], gate_variant: Callable[[int], Dict[str, Any]], data_ms_per_record: Optional[float],
              hardware: Dict[str, Any], gate_batches: Sequence[int] = (64, 128), log: Callable[[str], None] = print) -> Dict[str, Any]:
    """``train_variant(overrides, tag)`` trains the real trainer for a few dozen steps and returns {step_times, peak_gb, state}; ``gate_variant(batch_size)`` scores a fixed set of rows and
    returns {wall_s, logp}. Both are supplied by the experiment (and by tests). Nothing is adopted unless it passes ``choose``/``choose_gate_batch``."""
    out_dir = Path(work) / "speed"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not hardware.get("cuda"):
        prof = {"hardware": hardware, "skipped": "no GPU: the speed probe measures GPU settings. Nothing was changed. The real model on a CPU is far too slow for these runs; the budget check will say so.", "chosen": {}}
        (out_dir / "speed_profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
        log("[speed] " + prof["skipped"])
        return prof
    results: Dict[str, Dict[str, Any]] = {}
    base_state = None
    for v in VARIANTS:
        log(f"[speed] variant {v['name']}: {v['what']}")
        try:
            r = train_variant(v["overrides"], v["name"])
        except Exception as exc:                                # a variant that cannot run (typically out of memory) is recorded, never fatal
            results[v["name"]] = {"failed": f"{type(exc).__name__}: {str(exc)[:200]}", "s_per_step": None}
            log(f"[speed]   failed: {results[v['name']]['failed']}")
            continue
        st = r.pop("state", None)
        entry = {"s_per_step": median_step_time(r["step_times"]), "peak_gb": r.get("peak_gb"), "n_steps_timed": len(r["step_times"]), "same_math": v["same_math"], "overrides": v["overrides"]}
        if r.get("failed"):
            entry["failed"] = r["failed"]
        if v["name"] == "as_run":
            base_state = st
            entry["adapter_rel_distance"] = 0.0
        elif st is not None and base_state is not None and v["same_math"]:
            entry["adapter_rel_distance"] = adapter_rel_distance(st, base_state)
        results[v["name"]] = entry
        log(f"[speed]   {entry['s_per_step'] if entry['s_per_step'] is None else round(entry['s_per_step'], 3)} s/step, peak {entry['peak_gb']} GB"
            + (f", adapter distance from as-run {entry['adapter_rel_distance']:.4f}" if entry.get("adapter_rel_distance") is not None else "") + (f", FAILED: {entry['failed']}" if entry.get("failed") else ""))
    gate_results: Dict[int, Dict[str, Any]] = {}
    cur = int(s.gate_batch_size)
    ref_logp = None
    for bs in [cur] + [b for b in gate_batches if b != cur]:
        try:
            g = gate_variant(bs)
        except Exception as exc:
            gate_results[bs] = {"failed": f"{type(exc).__name__}: {str(exc)[:200]}", "wall_s": None}
            log(f"[speed] gate batch {bs}: failed: {gate_results[bs]['failed']}")
            continue
        lp = np.asarray(g["logp"], dtype=np.float64)
        if bs == cur:
            ref_logp = lp
            gate_results[bs] = {"wall_s": g["wall_s"], "agreement": 1.0, "max_abs_logp_diff": 0.0, "peak_gb": g.get("peak_gb")}
        elif ref_logp is not None and lp.shape == ref_logp.shape:
            gate_results[bs] = {"wall_s": g["wall_s"], "agreement": float((lp.argmax(1) == ref_logp.argmax(1)).mean()), "max_abs_logp_diff": float(np.abs(lp - ref_logp).max()), "peak_gb": g.get("peak_gb")}
        else:
            gate_results[bs] = {"failed": "no reference scores to compare with", "wall_s": g["wall_s"]}
        log(f"[speed] gate batch {bs}: {gate_results[bs].get('wall_s')} s for the probe rows" + (f", agreement {gate_results[bs]['agreement']:.1%}" if "agreement" in gate_results[bs] else ""))
    total = hardware.get("gpu_memory_gb")
    chosen, notes, chosen_name = choose(results, gpu_total_gb=total, reserve_gb=float((gate_results.get(cur) or {}).get("peak_gb") or 0.0))
    gbs, gnotes = choose_gate_batch(gate_results, cur, train_peak_gb=float((results.get(chosen_name) or {}).get("peak_gb") or 0.0), gpu_total_gb=total)
    if gbs != cur:
        chosen["gate_batch_size"] = gbs
    base_t = (results.get("as_run") or {}).get("s_per_step")
    new_t = (results.get(chosen_name) or {}).get("s_per_step")
    prof = {"hardware": hardware, "variants": results, "gate_batch": {str(k): v for k, v in gate_results.items()}, "chosen": chosen, "chosen_variant": chosen_name, "notes": notes + gnotes,
            "data_ms_per_record": data_ms_per_record, "predicted_train_speedup": (base_t / new_t) if base_t and new_t else None,
            "micro_batch_16": results.get("micro_batch_16_not_adopted"),
            "rules": {"min_speedup": MIN_SPEEDUP, "adapter_rel_tol": ADAPTER_REL_TOL, "gate_agreement": GATE_AGREEMENT, "memory_headroom": MEMORY_HEADROOM}}
    (out_dir / "speed_profile.json").write_text(json.dumps(prof, indent=2, default=str), encoding="utf-8")
    (out_dir / "SPEED_REPORT.md").write_text(render_report(prof), encoding="utf-8")
    log("[speed] chosen: " + (json.dumps(chosen) if chosen else "nothing (the pre-registered settings are already the fastest safe ones on this machine)"))
    return prof


def render_report(p: Dict[str, Any]) -> str:
    L = ["# Speed probe", "", f"Hardware: `{json.dumps(p['hardware'])}`", "", "| variant | s/step (median) | peak GPU GB | adapter distance from as-run | same maths |", "|---|---|---|---|---|"]
    for name, r in (p.get("variants") or {}).items():
        sps = "-" if r.get("s_per_step") is None else f"{r['s_per_step']:.3f}"
        L.append(f"| {name} | {sps} | {r.get('peak_gb', '-')} | {'-' if r.get('adapter_rel_distance') is None else format(r['adapter_rel_distance'], '.4f')} | {'yes' if r.get('same_math') else 'NO (measured only)'}"
                 + (f" **failed: {r['failed']}**" if r.get("failed") else "") + " |")
    L += ["", "| gate batch size | seconds for the probe rows | identical predictions | largest log-probability difference | peak GPU GB |", "|---|---|---|---|---|"]
    for bs, r in (p.get("gate_batch") or {}).items():
        L.append(f"| {bs} | {r.get('wall_s')} | {'-' if 'agreement' not in r else format(r['agreement'], '.1%')} | {'-' if 'max_abs_logp_diff' not in r else format(r['max_abs_logp_diff'], '.3f')} | {r.get('peak_gb', '-')} |")
    L += ["", "Decision notes:", ""] + [f"- {n}" for n in p.get("notes", [])]
    L += ["", f"**Chosen speed settings:** `{json.dumps(p.get('chosen'))}`" + (f" (predicted training speed-up {p['predicted_train_speedup']:.2f}x)" if p.get("predicted_train_speedup") else ""), "",
          "Only speed settings are ever changed (they do not change what is computed). Experiment settings stay as pre-registered."]
    return "\n".join(L)
