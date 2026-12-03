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
                s = execute_run(store, rid, records=records, max_dev_gen=0)
            finally:
                store.close()
        if s.get("status") == "ok":
            out = {"status": "ok", "peak_gb": _peak_gb(), "step_seconds_median": s["step_seconds_median"], "tokens_per_second": s["tokens_per_second"],
                   "loss_path": s["loss_path"], "wall_seconds": time.perf_counter() - t0, "device": s["device"], "precision": s["precision"]}
        else:
            out = {"status": "error", "reason": s.get("reason", "run failed")}
    except Exception as exc:                                    # noqa: BLE001 - reported to the parent as status=error, never as a number
        out = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"[:500]}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
