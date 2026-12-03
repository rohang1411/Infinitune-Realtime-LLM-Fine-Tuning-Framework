"""Gate-safety scenario on invented sentiment data (distilgpt2 + LoRA, CPU): does the promotion gate refuse a candidate trained on
label-flipped feedback while a good incumbent is in place?

Cycle 1 trains on clean rows and must beat the BASE model. Cycle 2 trains the same recipe on label-flipped rows and is scored on
trusted rows that never trained. Cycle 3 trains on fresh clean rows under a superiority gate: not significantly better, so refused.
The data are generated text: this shows the gate's behaviour, not a model's quality on real data. Writes reports/measured/gate_safety.json.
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
from infinitune.eval.gate import GateConfig, ModelRegistry  # noqa: E402
from infinitune.provenance import Provenance  # noqa: E402
from infinitune.store import RunStore  # noqa: E402
from infinitune.train.cycle import run_cycle  # noqa: E402

POS = ["great", "love", "wonderful", "superb", "brilliant", "delightful", "fantastic", "charming", "terrific", "lovely", "stellar", "joyful"]
NEG = ["awful", "hate", "terrible", "poor", "dreadful", "boring", "horrible", "annoying", "dismal", "tedious", "lousy", "bleak"]
FILL = ["film", "movie", "show", "story", "play", "novel"]


def rows(n, seed, flip=False, exclude=()):
    rng = random.Random(seed)
    out, seen = [], set(exclude)
    while len(out) < n:
        lab = rng.choice(["positive", "negative"])
        text = "This was a " + " ".join(rng.sample(POS if lab == "positive" else NEG, 2) + [rng.choice(FILL)])
        if text in seen:
            continue
        seen.add(text)
        shown = ("negative" if lab == "positive" else "positive") if flip else lab
        out.append({"input": text, "label": shown, "label_raw": shown})
    return out


def cfg(steps):
    raw = {"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 64}, "dataset": {"name": "inline"},
           "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
           "lora": {"r": 8, "alpha": 16}, "objective": {"type": "classification"},
           "training": {"batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 3e-3, "max_steps": steps, "logging_steps": 10,
                        "lr_scheduler": {"warmup_steps": 3}, "save_checkpoints": {"save_every_steps": 1000}},
           "evaluation": {"eval_interval": 1000}, "splits": {"dev_frac": 0.1, "test_frac": 0.05, "min_eval": 20}}
    return resolve(raw=raw).data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--out", default="reports/measured/gate_safety.json")
    a = ap.parse_args()
    clean = rows(320, 10)
    trusted = rows(100, 99, exclude=[r["input"] for r in clean])
    gate = GateConfig(primary="auto", min_n=40, draws=500)
    cycles = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        store = RunStore(tmp)
        reg = ModelRegistry()
        plan = [("clean_vs_base", clean, gate), ("label_flipped_vs_v1", rows(320, 11, flip=True, exclude=[r["input"] for r in trusted]), gate),
                ("fresh_clean_superiority_vs_v1", rows(320, 12, exclude=[r["input"] for r in trusted]), GateConfig(primary="auto", min_n=40, require_improvement=True, draws=500))]
        for name, recs, g in plan:
            r = run_cycle(store, reg, cfg(a.steps), records=recs, gate=g, eval_records=trusted)
            cycles.append({"cycle": name, "version": r.version, "incumbent": r.incumbent, "candidate_accuracy": r.candidate_score, "incumbent_accuracy": r.incumbent_score,
                           "promoted": r.promoted, "reason": r.reason, "delta": r.decision.delta if r.decision else None, "ci95": r.decision.ci95 if r.decision else None,
                           "p_one_sided": r.decision.p_value if r.decision else None})
        final = reg.promoted
        store.close()
    out = {"status": "ok", "suite": "gate_safety", "data": "invented sentiment sentences, 320 train rows per cycle, 100 trusted eval rows", "model": "distilgpt2 + LoRA r=8",
           "steps": a.steps, "cycles": cycles, "promoted_after_all_cycles": final, "label_flip_refused": not cycles[1]["promoted"] and final == "v1",
           "provenance": Provenance.capture(run_id="gate_safety", seed=10, n=100).to_dict()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("cycles", "promoted_after_all_cycles", "label_flip_refused")}, indent=2, default=str))


if __name__ == "__main__":
    main()
