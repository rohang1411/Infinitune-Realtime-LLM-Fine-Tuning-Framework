"""Runs in a fresh process so the OS-reported peak is this training run's, not a parent's. ``python -m infinitune.fit.probe_worker SPEC.json OUT.json``."""
from __future__ import annotations

import json
import sys
import tempfile
import time


def _peak_gb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        if hasattr(mi, "peak_wset"):
            return mi.peak_wset / 1e9
    except ImportError:
        pass
    import resource
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (kb if sys.platform == "darwin" else kb * 1024) / 1e9


class _MpsPeak:
    """Apple GPU memory has no peak counter: sample ``torch.mps.driver_allocated_memory()`` every 50 ms and keep the maximum."""

    def __init__(self) -> None:
        import threading
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import torch
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, int(torch.mps.driver_allocated_memory()))
            except Exception:                                 # noqa: BLE001 - no MPS: the sampler records nothing
                return
            self._stop.wait(0.05)

    def __enter__(self) -> "_MpsPeak":
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join(timeout=1)


def device_peak(device: str, summary: dict, mps_peak: int) -> tuple:
    """(measured peak in GB, what was measured). The estimate is for the device that trains, so measure that device:
    CUDA ``max_memory_allocated``, Apple GPU sampled driver allocation, CPU the process's peak resident memory."""
    if device == "cuda" and summary.get("peak_gpu_gb") is not None:
        return float(summary["peak_gpu_gb"]), "cuda_max_memory_allocated"
    if device == "mps" and mps_peak > 0:
        return mps_peak / 1e9, "mps_driver_allocated_sampled"
    return _peak_gb(), "process_peak_rss"


def main(spec_path: str, out_path: str) -> None:
    spec = json.loads(open(spec_path, encoding="utf-8").read())
    from infinitune.config import resolve
    from infinitune.store import RunStore
    from infinitune.train.executor import execute_run, load_records
    raw = spec["config"]
    raw.setdefault("training", {}).update(max_steps=spec["steps"], save_checkpoints={"enabled": False, "save_final": False}, logging_steps=1)
    raw.setdefault("evaluation", {})["eval_interval"] = 10 ** 6
    cfg = resolve(raw=raw).data
    out = {"status": "error", "reason": "probe did not finish"}
    try:
        records = load_records(cfg)[0][: spec.get("max_rows", 200)]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = RunStore(tmp)
            try:
                rid = store.create_run(cfg)
                for st in ("validating", "fit_check", "queued"):
                    store.transition(rid, st)
                t0 = time.perf_counter()
                import contextlib
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                use_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
                with (_MpsPeak() if use_mps else contextlib.nullcontext()) as mp:
                    s = execute_run(store, rid, records=records, max_dev_gen=0)
            finally:
                store.close()
        if s.get("status") == "ok":
            peak, measure = device_peak(s.get("device", "cpu"), s, mp.peak if mp is not None else 0)
            out = {"status": "ok", "peak_gb": peak, "measure": measure, "peak_rss_gb": _peak_gb(), "peak_gpu_gb": s.get("peak_gpu_gb"), "step_seconds_median": s["step_seconds_median"], "tokens_per_second": s["tokens_per_second"],
                   "loss_path": s["loss_path"], "wall_seconds": time.perf_counter() - t0, "device": s["device"], "precision": s["precision"]}
        else:
            out = {"status": "error", "reason": s.get("reason", "run failed")}
    except Exception as exc:                                    # noqa: BLE001 - reported to the parent as status=error, never as a number
        out = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:500]}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
