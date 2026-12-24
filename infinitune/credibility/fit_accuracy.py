"""Test 7: how accurate is the fit checker's peak-memory estimate, on the machine it runs on (Apple silicon, a CPU laptop, a Colab GPU)?

The only earlier evidence: 6 CPU fp32 cases on one machine (also used to fix the estimator) and the T4 benchmark runs, where the estimate was 1.5 to
2.9 times the measured peak. A per-machine calibration exists (``infinitune fit probe``) but was never checked on configs it was not fitted on.

Design, fixed here before any run:
  * a CALIBRATION set (4 configs) and a HELD-OUT set (6 configs) per device class; the held-out set changes sequence length, micro-batch, LoRA rank and
    gradient checkpointing, and includes a model the calibration set never saw. The calibration (median ratio, ``Calibration.fit``) is fitted on the
    calibration set only and applied, unchanged, to the held-out set;
  * every config is a real probe: a few training steps in a fresh child process, peak memory of the training device (CUDA max allocated, Apple GPU
    sampled driver allocation, CPU peak resident memory);
  * optional (``--include-oom``): one config built to exceed this machine's memory, to check the verdict. Off by default on Apple silicon and CPUs,
    where running out of memory means swapping (a frozen laptop), not an error.

Rules (reported as met or not, never adjusted):
  F1 median relative error of the CALIBRATED estimate on the held-out set is at most 15%;
  F2 no config whose verdict was "runs" failed with out-of-memory (and, when run, the over-memory config is not judged "runs");
  F3 at least 5 of the 6 held-out probes finished (otherwise the result is inconclusive, not a pass).

    python -m infinitune.credibility.fit_accuracy --out reports/credibility/fit_accuracy            # picks the device class from this machine
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from infinitune.credibility.common import fmt, md_table, new_result, write_result
from infinitune.fsio import read_json
from infinitune.fit.estimator import Calibration

KIND = "fit_accuracy"
FILENAME = "fit_accuracy_result.json"
RULES = {"F1": "median relative error of the calibrated estimate on held-out configs <= 15%",
         "F2": "no config judged 'runs' failed with out-of-memory (and the over-memory config is not judged 'runs')",
         "F3": "at least 5 of 6 held-out probes finished"}
F1_LIMIT = 0.15
OOM_MARKERS = ("out of memory", "mps backend out of memory", "cannot allocate memory", "defaultcpuallocator")

# (model, precision, max_seq_length, micro_batch, lora_r, gradient_checkpointing)
GRIDS: Dict[str, Dict[str, List[tuple]]] = {
    "cuda": {
        "calibration": [("gpt2-medium", "fp16", 256, 4, 8, False), ("Qwen/Qwen2.5-0.5B", "bf16", 256, 4, 8, False),
                        ("Qwen/Qwen2.5-0.5B", "bf16", 512, 2, 16, False), ("gpt2-medium", "fp16", 512, 8, 16, False)],
        "held_out": [("Qwen/Qwen2.5-0.5B", "bf16", 1024, 4, 16, False), ("Qwen/Qwen2.5-0.5B", "bf16", 1024, 8, 32, True),
                     ("gpt2-medium", "fp16", 768, 4, 64, False), ("Qwen/Qwen2.5-1.5B", "bf16", 512, 2, 16, False),
                     ("Qwen/Qwen2.5-1.5B", "bf16", 1024, 4, 16, True), ("distilgpt2", "fp16", 512, 16, 8, False)],
        "oom": [("Qwen/Qwen2.5-3B", "fp32", 2048, 16, 64, False)],
    },
    "mps": {
        "calibration": [("distilgpt2", "fp32", 256, 8, 8, False), ("gpt2-medium", "fp16", 256, 4, 8, False),
                        ("Qwen/Qwen2.5-0.5B", "fp16", 256, 4, 8, False), ("Qwen/Qwen2.5-0.5B", "fp16", 512, 2, 16, False)],
        "held_out": [("Qwen/Qwen2.5-0.5B", "fp16", 1024, 4, 16, False), ("Qwen/Qwen2.5-0.5B", "fp16", 1024, 4, 32, True),
                     ("gpt2-medium", "fp16", 512, 8, 64, False), ("Qwen/Qwen2.5-1.5B", "fp16", 512, 2, 16, False),
                     ("Qwen/Qwen2.5-1.5B", "fp16", 512, 4, 16, True), ("distilgpt2", "fp32", 512, 16, 8, False)],
        "oom": [("Qwen/Qwen2.5-3B", "fp32", 2048, 16, 64, False)],
    },
    "cpu": {
        "calibration": [("distilgpt2", "fp32", 128, 4, 8, False), ("distilgpt2", "fp32", 256, 8, 8, False),
                        ("gpt2", "fp32", 256, 4, 8, False), ("gpt2", "fp32", 128, 8, 16, False)],
        "held_out": [("distilgpt2", "fp32", 512, 8, 16, False), ("gpt2", "fp32", 512, 4, 32, True), ("gpt2", "fp32", 384, 8, 64, False),
                     ("Qwen/Qwen2.5-0.5B", "fp32", 256, 2, 8, False), ("Qwen/Qwen2.5-0.5B", "fp32", 256, 4, 16, True),
                     ("distilgpt2", "fp32", 1024, 4, 8, True)],
        "oom": [("Qwen/Qwen2.5-3B", "fp32", 2048, 16, 64, False)],
    },
}


def write_data(path: Path, n: int = 64) -> Path:
    """Long prompt/response rows, so every config fills its sequence length (memory depends on it)."""
    words = "the model reads a long review about a film and a book and a song and writes a careful answer that is long enough".split()
    rows = [{"prompt": " ".join(words[(i + j) % len(words)] for j in range(700)), "response": " ".join(words[(i * 3 + j) % len(words)] for j in range(120))}
            for i in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def config_for(item: tuple, data: Path) -> Dict[str, Any]:
    model, precision, seq, mb, r, ckpt = item
    return {"model": {"name": model, "precision": precision, "max_seq_length": seq}, "dataset": {"name": str(data)},
            "preprocessing": {"prompt_template": "{{ prompt }}\nAnswer:", "response_template": " {{ response }}"},
            "objective": {"type": "sft"}, "lora": {"r": r, "alpha": 2 * r},
            "training": {"batch_size": mb, "gradient_accumulation_steps": 1, "gradient_checkpointing": ckpt, "learning_rate": 1e-4}}


def label(item: tuple) -> str:
    model, precision, seq, mb, r, ckpt = item
    return f"{model.split('/')[-1]} {precision} seq{seq} mb{mb} r{r}" + (" ckpt" if ckpt else "")


def is_oom(reason: Optional[str]) -> bool:
    return bool(reason) and any(m in reason.lower() for m in OOM_MARKERS)


def analyse(cal_rows: List[Dict[str, Any]], held_rows: List[Dict[str, Any]], oom_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok_cal = [r for r in cal_rows if r["status"] == "ok"]
    cal = Calibration.fit([(r["predicted_gb"], r["measured_gb"]) for r in ok_cal])
    ok_held = [r for r in held_rows if r["status"] == "ok"]
    for r in ok_held:
        r["calibrated_gb"] = cal.apply(r["predicted_gb"] * 1e9) / 1e9
        r["raw_rel_error"] = abs(r["predicted_gb"] - r["measured_gb"]) / r["measured_gb"]
        r["cal_rel_error"] = abs(r["calibrated_gb"] - r["measured_gb"]) / r["measured_gb"]
    med_raw = statistics.median([r["raw_rel_error"] for r in ok_held]) if ok_held else None
    med_cal = statistics.median([r["cal_rel_error"] for r in ok_held]) if ok_held else None
    runs_but_oom = [r["config"] for r in cal_rows + held_rows + oom_rows if r.get("verdict") == "RUNS" and r["status"] != "ok" and is_oom(r.get("reason"))]
    oom_judged_runs = [r["config"] for r in oom_rows if r.get("verdict") == "RUNS"]
    rules = {
        "F1": {"met": med_cal is not None and med_cal <= F1_LIMIT, "value": None if med_cal is None else round(med_cal, 4)},
        "F2": {"met": not runs_but_oom and not oom_judged_runs, "value": len(runs_but_oom) + len(oom_judged_runs), "detail": (runs_but_oom + oom_judged_runs)[:3]},
        "F3": {"met": len(ok_held) >= 5, "value": len(ok_held)},
    }
    return {"calibration": cal.__dict__, "held_out_median_rel_error_raw": None if med_raw is None else round(med_raw, 4),
            "held_out_median_rel_error_calibrated": None if med_cal is None else round(med_cal, 4), "rules": rules,
            "verdict": "inconclusive" if not rules["F3"]["met"] else ("pass" if all(v["met"] for v in rules.values()) else "fail")}


def run(out: Path, *, device_class: Optional[str] = None, steps: int = 3, include_oom: bool = False, quick: bool = False,
        probe_fn: Optional[Callable[..., Dict[str, Any]]] = None, grids: Optional[Dict[str, Dict[str, List[tuple]]]] = None,
        log: Callable[[str], None] = print) -> Dict[str, Any]:
    from infinitune.fit.doctor import doctor
    from infinitune.fit.probe import probe
    t0 = time.time()
    machine = doctor(probe=False)
    dc = device_class or machine.device.kind
    grid = (grids or GRIDS).get(dc) or GRIDS["cpu"]
    if quick:
        grid = {"calibration": grid["calibration"][:2], "held_out": grid["held_out"][:2], "oom": []}
    res = new_result(KIND, "fit_accuracy" + ("_quick" if quick else ""), config={"device_class": dc, "steps": steps, "include_oom": include_oom, "quick": quick,
                     "grid": {k: [list(x) for x in v] for k, v in grid.items()}}, device=dc)
    res["machine"] = machine.to_dict()
    rows: Dict[str, List[Dict[str, Any]]] = {"calibration": [], "held_out": [], "oom": []}
    pf = probe_fn or probe
    # a killed run continues: probes that finished on the same device with the same settings are kept (the file is rewritten after every probe)
    prev = read_json(Path(out) / FILENAME) or {}
    same = (prev.get("status") != "ok" and prev.get("config") == json.loads(json.dumps(res["config"], default=str)) and ((prev.get("machine") or {}).get("device") or {}).get("name") == (res["machine"].get("device") or {}).get("name"))
    kept = {(part, r.get("config")): r for part, rs in (prev.get("rows") or {}).items() for r in rs if r.get("status") == "ok" or is_oom(r.get("reason"))} if same else {}
    with tempfile.TemporaryDirectory() as tmp:
        data = write_data(Path(tmp) / "fit_rows.jsonl")
        for part in ("calibration", "held_out", "oom"):
            if part == "oom" and not include_oom:
                continue
            for item in grid.get(part, []):
                if (part, label(item)) in kept:
                    rows[part].append(kept[(part, label(item))])
                    log(f"[fit-accuracy] {part}: {label(item)} (kept from the interrupted run)")
                    continue
                log(f"[fit-accuracy] {part}: {label(item)}")
                try:
                    r = pf(config_for(item, data), steps=steps, log=None, machine=machine)
                except Exception as exc:                          # noqa: BLE001 - recorded, never a number
                    r = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:400]}
                row = {"config": label(item), "status": r.get("status"), "predicted_gb": r.get("predicted_gb"), "measured_gb": r.get("measured_gb"),
                       "measure": r.get("measure"), "verdict": r.get("verdict"), "reason": r.get("reason"), "tokens_per_second": r.get("tokens_per_second"),
                       "step_seconds_median": r.get("step_seconds_median")}
                rows[part].append(row)
                log(f"[fit-accuracy]   -> {row['status']} predicted {fmt(row['predicted_gb'], 2)} GB, measured {fmt(row['measured_gb'], 2)} GB {row.get('reason') or ''}"[:300])
                res["rows"] = rows
                write_result(out, FILENAME, res, "running\n")
    res["rows"] = rows
    res["analysis"] = analyse(rows["calibration"], rows["held_out"], rows["oom"])
    a = res["analysis"]
    res["verdict"] = a["verdict"].upper()
    res["summary_table"] = {"columns": ["set", "config", "status", "predicted GB", "calibrated GB", "measured GB", "error raw", "error calibrated"],
                            "rows": [[part, r["config"], r["status"], fmt(r.get("predicted_gb"), 2), fmt(r.get("calibrated_gb"), 2), fmt(r.get("measured_gb"), 2),
                                      fmt(r.get("raw_rel_error"), 3), fmt(r.get("cal_rel_error"), 3)] for part in ("calibration", "held_out", "oom") for r in rows[part]]}
    status = "ok" if any(r["status"] == "ok" for r in rows["held_out"]) else "error"
    write_result(out, FILENAME, res, render(res), status=status, t0=t0)
    log(f"[fit-accuracy] {a['verdict']}: held-out median error raw {fmt(a['held_out_median_rel_error_raw'])}, calibrated {fmt(a['held_out_median_rel_error_calibrated'])}")
    return res


def render(res: Dict[str, Any]) -> str:
    a = res["analysis"]
    t = res["summary_table"]
    L = [f"# Fit checker accuracy on {res['config']['device_class']} ({a['verdict']}{', QUICK: not a result' if res['config'].get('quick') else ''})", "",
         f"Machine: {res['machine'].get('device', {}).get('name')} ({res['machine'].get('os')}). Calibration (fitted on the calibration set only): "
         f"scale {a['calibration']['scale']:.3f} from n={a['calibration']['n']}.", "",
         f"Held-out median relative error: raw {fmt(a['held_out_median_rel_error_raw'])}, calibrated {fmt(a['held_out_median_rel_error_calibrated'])}.", "",
         md_table(t["columns"], t["rows"]), "", "| Rule | Met | Value |", "|---|---|---|"]
    L += [f"| {k} {RULES[k]} | {'yes' if v['met'] else 'NO'} | {v['value']} |" for k, v in a["rules"].items()]
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device-class", choices=sorted(GRIDS), help="default: this machine's training device")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--include-oom", action="store_true", help="also run the over-memory config (Colab GPUs; NOT on a laptop or Mac)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    res = run(Path(a.out), device_class=a.device_class, steps=a.steps, include_oom=a.include_oom, quick=a.quick)
    return 0 if res["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
