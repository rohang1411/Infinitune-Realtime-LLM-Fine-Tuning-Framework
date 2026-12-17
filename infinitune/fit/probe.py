"""Probe run + calibration (WP-3.3): run a few REAL steps in a child process, read the peak memory the OS reports, compare it with
the static estimate for the same settings, append the pair to a calibration log, and fit the per-machine correction.

Honest limits: the peak is the whole process's peak working set (model, tokenizer and interpreter included), which is what an
out-of-memory kill depends on, but it is not a CUDA ``max_memory_allocated``. A calibration fitted from a handful of runs on
one model family says little about another; ``Calibration.n`` and ``median_abs_error`` are reported, not hidden.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from infinitune.fit.estimator import Calibration
from infinitune.provenance import stable_hash

GB = 1e9


def default_log() -> Path:
    return Path(os.environ.get("INFINITUNE_CALIBRATION_LOG") or (Path.home() / ".infinitune" / "calibration.jsonl"))


def machine_key(machine) -> str:
    """Stable id of 'this kind of machine' so a calibration fitted here is not applied to a what-if machine."""
    d = machine.device
    return stable_hash({"kind": d.kind, "name": d.name, "cores": machine.cores, "ram_gb": round(machine.ram_total / GB), "device_gb": round(d.total_bytes / GB)})[:12]


def append_log(log: Path, record: Dict[str, Any]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, default=str) + "\n")


def read_log(log: Path, key: Optional[str] = None) -> List[Dict[str, Any]]:
    if not log.is_file():
        return []
    rows = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if key is None or r.get("machine_key") == key:
            rows.append(r)
    return rows


def load_calibration(log: Path, key: Optional[str] = None) -> Calibration:
    return Calibration.fit([(r["predicted_gb"], r["measured_gb"]) for r in read_log(log, key) if r.get("status") == "ok"])


def probe(raw_config: Dict[str, Any], *, steps: int = 3, max_rows: int = 200, log: Optional[Path] = None, machine=None, timeout: float = 900.0,
          allow_network: bool = True) -> Dict[str, Any]:
    """Returns {status, predicted_gb, measured_gb, ratio, calibration, ...} or {status: 'error', reason}. Nothing is estimated on failure."""
    from infinitune.fit.check import run_check
    from infinitune.fit.doctor import doctor
    machine = machine or doctor(probe=False)
    profile, profile_note = None, None
    try:
        from transformers import AutoTokenizer
        from infinitune.data.pipeline import profile_source
        mdl = raw_config["model"]
        pr = profile_source(raw_config["dataset"]["name"], limit=max_rows, tokenizer=AutoTokenizer.from_pretrained(mdl["name"]), max_seq_length=mdl.get("max_seq_length", 512))
        profile = pr.get("profile") if pr.get("status") == "ok" else None
        profile_note = None if profile else f"data not profiled ({pr.get('status')}): estimate ignores response lengths"
    except Exception as exc:                                    # noqa: BLE001 - the estimate then runs without a data profile, and the result says so
        profile_note = f"data not profiled ({type(exc).__name__}): estimate ignores response lengths"
    chk = run_check(raw_config, profile=profile, machine=machine, allow_network=allow_network, calibration_log=Path(os.devnull) if log is None else None)
    predicted = chk["advice"]["peak_bytes"] / GB
    with tempfile.TemporaryDirectory() as tmp:
        spec, out = Path(tmp) / "spec.json", Path(tmp) / "out.json"
        spec.write_text(json.dumps({"config": raw_config, "steps": steps, "max_rows": max_rows}), encoding="utf-8")
        t0 = time.time()
        try:
            cp = subprocess.run([sys.executable, "-m", "infinitune.fit.probe_worker", str(spec), str(out)], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "error", "reason": f"probe exceeded {timeout:.0f}s", "predicted_gb": predicted}
        if not out.is_file():
            return {"status": "error", "reason": f"probe process exited {cp.returncode} without a result: {cp.stderr[-300:]}", "predicted_gb": predicted}
        res = json.loads(out.read_text(encoding="utf-8"))
    if res.get("status") != "ok":
        return {"status": "error", "reason": res.get("reason", "probe failed"), "predicted_gb": predicted}
    rec = {"status": "ok", "ts": time.time(), "machine_key": machine_key(machine), "model": raw_config["model"]["name"], "config_hash": chk["config_hash"],
           "predicted_gb": round(predicted, 4), "measured_gb": round(res["peak_gb"], 4), "ratio": round(res["peak_gb"] / predicted, 4) if predicted else None,
           "step_seconds_median": res["step_seconds_median"], "tokens_per_second": res["tokens_per_second"], "steps": steps, "probe_seconds": time.time() - t0,
           "loss_path": res["loss_path"], "device": res["device"], "precision": res["precision"], "profile_note": profile_note,
           "measure": res.get("measure"), "peak_rss_gb": res.get("peak_rss_gb"), "verdict": chk["advice"].get("verdict")}
    if log is not None:
        append_log(log, rec)
        rec["calibration"] = load_calibration(log, rec["machine_key"]).__dict__
    return rec
