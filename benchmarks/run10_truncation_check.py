"""Tests one explanation of the run10 re-score gap (90.55% here vs 82.65% in v1's CSV): the v1 online evaluator truncated the PROMPT
from the right at max_seq_length (tokenizer default), which drops the trailing "Sentiment:" cue of long reviews; the re-score keeps the cue
by truncating from the left.

Method: re-generate with RIGHT truncation only for the pool rows whose prompt exceeds max_seq_length (shorter rows are identical under
both policies), keep the saved left-truncation predictions for the rest, and report the overall accuracy. Writes
reports/measured/run10_truncation_check.json. Needs the run10 'final' adapter and the cached IMDb test split.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import torch
    from datasets import load_dataset
    from transformers import GenerationConfig

    from benchmarks.repro_eval import LABELS, _label_from_generation, load_model

    adapter = ROOT / "output/imdb/checkpoints/distilgpt2__imdb/final"
    saved = [json.loads(l) for l in (ROOT / "reports/rescore/predictions/final.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ds = load_dataset("imdb", split="test").shuffle(seed=42)
    rows = [ds[i] for i in range(len(saved))]
    assert all(s["label"] == r["label"] for s, r in zip(saved, rows)), "pool does not match the saved predictions"
    model, tok, device = load_model("distilgpt2", adapter, train=False)
    tok.truncation_side = "right"                                    # the policy under test
    maxlen = 512
    long_idx = [i for i, r in enumerate(rows) if len(tok(f"Review: {r['text']}\nSentiment:")["input_ids"]) > maxlen]
    right = {}
    for i in long_idx:
        inputs = tok(f"Review: {rows[i]['text']}\nSentiment:", return_tensors="pt", truncation=True, max_length=maxlen).to(device)
        with torch.inference_mode():
            g = model.generate(**inputs, generation_config=GenerationConfig(max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id))
        right[i] = _label_from_generation(tok.decode(g[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
    import csv                                                     # the v1 figure is read from its CSV, never typed in
    with (ROOT / "output/imdb/outputs/run10/offline_metrics.csv").open(encoding="utf-8") as fh:
        v1_csv = float(list(csv.DictReader(fh))[-1]["accuracy"])
    gold = [LABELS[r["label"]] for r in rows]
    left_ok = np.array([s["prediction"] == g for s, g in zip(saved, gold)])
    mixed_ok = left_ok.copy()
    for i, p in right.items():
        mixed_ok[i] = p == gold[i]
    li = np.array(long_idx)
    out = {"status": "ok", "suite": "run10_truncation_check", "n": len(rows), "n_long_rows": len(long_idx), "max_seq_length": maxlen,
           "accuracy_left_truncation_all": float(left_ok.mean()), "accuracy_right_truncation_long_rows": float(mixed_ok[li].mean()),
           "accuracy_left_truncation_long_rows": float(left_ok[li].mean()), "accuracy_if_v1_truncation": float(mixed_ok.mean()),
           "off_format_long_rows_right": int(sum(p not in LABELS for p in right.values())), "v1_csv_accuracy": v1_csv}
    (ROOT / "reports/measured/run10_truncation_check.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
