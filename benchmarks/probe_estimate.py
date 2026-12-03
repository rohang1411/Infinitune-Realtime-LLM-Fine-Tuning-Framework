"""Static memory estimate vs measured peak working set, on this machine, for several models.

For each model and each loss path (response-only head on/off) it runs `infinitune.fit.probe.probe` with NO calibration, so the
estimate is the raw static model, and records estimate, measurement and ratio. A model that cannot be downloaded is recorded as an
error row, never skipped silently. The data are generated sentences: they set the token counts, not any quality claim.
Writes reports/measured/probe_estimate.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.measure_executor import records  # noqa: E402
from infinitune.fit.probe import probe  # noqa: E402
from infinitune.provenance import Provenance  # noqa: E402

MODELS = ["distilgpt2", "HuggingFaceTB/SmolLM2-360M-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", default="reports/measured/probe_estimate.json")
    a = ap.parse_args()
    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        data = Path(tmp) / "d.jsonl"
        data.write_text("\n".join(json.dumps({"text": r["input"], "label": r["label"]}) for r in records(400)), encoding="utf-8")
        for model in a.models:
            for ro in (True, False):
                cfg = {"model": {"name": model, "precision": "fp32", "max_seq_length": 128}, "dataset": {"name": str(data)},
                       "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
                       "lora": {"r": 8, "alpha": 16}, "objective": {"type": "classification", "response_only_logits": "on" if ro else "off"},
                       "training": {"batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 3e-3, "max_steps": a.steps, "logging_steps": 1,
                                    "lr_scheduler": {"warmup_steps": 1}, "save_checkpoints": {"enabled": False, "save_final": False}},
                       "evaluation": {"eval_interval": 1000}, "splits": {"dev_frac": 0.1, "test_frac": 0.05, "min_eval": 20}}
                r = probe(cfg, steps=a.steps, max_rows=200, log=None, timeout=1500)
                row = {"model": model, "response_only_head": ro, **{k: r.get(k) for k in ("status", "reason", "predicted_gb", "measured_gb", "ratio", "step_seconds_median", "tokens_per_second")}}
                rows.append(row)
                print(row, flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    out = {"status": "ok" if ok else "error", "suite": "probe_estimate", "device": "cpu", "precision": "fp32", "batch_size": 8, "max_seq_length": 128, "steps": a.steps,
           "rows": rows, "n_ok": len(ok),
           "median_abs_error": statistics.median(abs(r["ratio"] - 1) for r in ok) if ok else None,
           "worst_optimistic_ratio": max((r["ratio"] for r in ok), default=None),
           "provenance": Provenance.capture(run_id="probe_estimate", n=len(rows)).to_dict()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
