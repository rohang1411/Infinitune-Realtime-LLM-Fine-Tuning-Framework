"""Measure one real executor run (distilgpt2 + LoRA, invented sentiment rows) and write a summary with provenance.

Compares the response-only vocabulary head (on) with the full-logits path (off) when run twice, each in its own process so the
peak working set is not polluted by the other run. Peak working set is read from the OS (psutil ``peak_wset`` on Windows;
elsewhere the sampled RSS). The data are generated text, so accuracy here says only that the loop learns, not how good a model is.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infinitune.config import resolve  # noqa: E402
from infinitune.store import RunStore  # noqa: E402
from infinitune.train.executor import execute_run  # noqa: E402


def records(n: int, seed: int = 0):
    rng = random.Random(seed)
    pos, neg = ["great", "love", "wonderful", "superb", "brilliant"], ["awful", "hate", "terrible", "poor", "dull"]
    out = []
    for _ in range(n):
        lab = rng.choice(["positive", "negative"])
        words = rng.sample(pos if lab == "positive" else neg, 3) + [rng.choice(["film", "movie", "show"])]
        out.append({"input": "I thought this was a " + " ".join(words) + " overall, " + " ".join(rng.choice(["really", "quite", "so", "very"]) for _ in range(rng.randint(5, 40))), "label": lab, "label_raw": lab})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--response-only", choices=["on", "off"], required=True)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", default="reports/measured")
    a = ap.parse_args()
    cfg = resolve(raw={"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 128}, "dataset": {"name": "inline"},
                       "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
                       "lora": {"r": 8, "alpha": 16}, "objective": {"type": "classification", "response_only_logits": a.response_only},
                       "training": {"batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 3e-3, "max_steps": a.steps, "logging_steps": 10,
                                    "lr_scheduler": {"warmup_steps": 3}, "save_checkpoints": {"enabled": False, "save_final": False}},
                       "evaluation": {"eval_interval": 1000}, "splits": {"dev_frac": 0.1, "test_frac": 0.05, "min_eval": 40}}).data
    with tempfile.TemporaryDirectory() as tmp:
        store = RunStore(tmp)
        rid = store.create_run(cfg)
        for st in ("validating", "fit_check", "queued"):
            store.transition(rid, st)
        s = execute_run(store, rid, records=records(600))
        store.close()
    if s.get("status") == "ok":
        try:
            import psutil
            mi = psutil.Process().memory_info()
            s["peak_working_set_gb"] = round(getattr(mi, "peak_wset", mi.rss) / 1e9, 3)
        except Exception as exc:                          # noqa: BLE001 - recorded, not hidden
            s["peak_working_set_gb"] = None
            s["peak_working_set_note"] = f"unavailable: {exc}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"executor_response_only_{a.response_only}.json").write_text(json.dumps(s, indent=2, sort_keys=True, default=str), encoding="utf-8")
    keys = ("status", "reason", "steps", "loss_path", "first_loss", "last_loss", "dev_accuracy", "dev_other_rate", "step_seconds_median", "tokens_per_second", "peak_rss_gb", "peak_working_set_gb")
    print({k: s.get(k) for k in keys})


if __name__ == "__main__":
    main()
