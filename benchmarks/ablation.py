"""
InfiniTune: Ablation suite, trained for real (WP-2.6, rewritten for WP-0.1).

Each arm trains an actual LoRA adapter and is scored by generating labels on held-out rows:
  A  all on             (response-only loss, gradient clipping, left prompt truncation)
  B  no label masking   (loss also on prompt tokens)
  C  no gradient clip   (grad norm measured, never clipped)
  D  right truncation   (the response can be cut off in long examples)

Everything reported is measured: per-step gradient norms, accuracy and MCC on the same held-out rows
for every arm, the share of training responses that were truncated, and prompt regurgitation in
generated text. Arms share the data order and LoRA initialisation for a given seed, so differences
are paired. Conclusions need a confidence interval that excludes zero across seeds; with fewer than
two seeds the suite reports the deltas as ``inconclusive`` instead of declaring a winner.

If the model or data cannot be loaded the suite returns ``status: error`` or ``not_run``.
"""

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score, matthews_corrcoef

from infinitune.eval import stats
from infinitune.provenance import (
    STATUS_ERROR, STATUS_NOT_RUN, STATUS_OK, Provenance, stable_hash, write_summary,
)

ARMS = [
    {"name": "arm_a_all_on", "label_masking": True, "max_grad_norm": 1.0, "truncation_side": "left_prompt"},
    {"name": "arm_b_no_masking", "label_masking": False, "max_grad_norm": 1.0, "truncation_side": "left_prompt"},
    {"name": "arm_c_no_clipping", "label_masking": True, "max_grad_norm": None, "truncation_side": "left_prompt"},
    {"name": "arm_d_right_truncation", "label_masking": True, "max_grad_norm": 1.0, "truncation_side": "right"},
]
LABELS = ("negative", "positive")
METRIC_VERSION = "ablation/2"


def detect_gradient_spikes(
    norms: List[float],
    multiplier: float = 5.0,
    window: int = 50,
) -> Tuple[int, List[int]]:
    """Detect gradient norm spikes where norm > multiplier * rolling_median(window).

    Returns (spike_count, list_of_spike_indices).
    """
    if not norms or len(norms) < 2:
        return 0, []

    spikes = []
    for i in range(1, len(norms)):
        history = norms[max(0, i - window):i]
        if not history:
            continue
        med = float(np.median(history))
        # Protect against near-zero median
        threshold = max(multiplier * med, 1e-4)
        if norms[i] > threshold:
            spikes.append(i)

    return len(spikes), spikes


def compute_prompt_regurgitation_rate(
    prompts: List[str],
    generations: List[str],
    min_tokens: int = 20,
) -> float:
    """Fraction of generations that verbatim copy >= min_tokens consecutive tokens from the prompt.

    Operationalizes 'prompt memorization'.
    """
    if not prompts or not generations or len(prompts) != len(generations):
        return 0.0

    count = 0
    for p, g in zip(prompts, generations):
        p_tokens = p.split()
        g_tokens = g.split()
        if len(p_tokens) < min_tokens or len(g_tokens) < min_tokens:
            continue

        # Build n-grams of min_tokens from prompt
        p_ngrams = set(
            " ".join(p_tokens[i:i + min_tokens])
            for i in range(len(p_tokens) - min_tokens + 1)
        )
        
        regurgitated = False
        for j in range(len(g_tokens) - min_tokens + 1):
            g_ngram = " ".join(g_tokens[j:j + min_tokens])
            if g_ngram in p_ngrams:
                regurgitated = True
                break
        if regurgitated:
            count += 1

    return count / float(len(prompts))




def _label_of(text: str) -> str:
    import re
    words = re.findall(r"[a-z]+", text.lower())
    return words[0] if words and words[0] in LABELS else "other"


def _predict_labels(model, tokenizer, device, rows, max_seq_length, max_new_tokens=6):
    """Greedy generated labels. Evaluation prompts are identical for every arm (left truncation)."""
    model.eval()
    side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    preds, raws = [], []
    try:
        for row in rows:
            prompt = f"Review: {row['text']}\nSentiment:"
            enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_seq_length).to(device)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)
            text = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            raws.append(text)
            preds.append(_label_of(text))
    finally:
        tokenizer.truncation_side = side
    return preds, raws


def _regurgitation(model, tokenizer, device, rows, max_seq_length, sample=8, min_tokens=8) -> Optional[float]:
    """Share of free-running generations that copy >= ``min_tokens`` consecutive prompt words."""
    if not rows:
        return None
    prompts, gens = [], []
    side = getattr(tokenizer, "truncation_side", "right")
    tokenizer.truncation_side = "left"
    try:
        for row in rows[:sample]:
            prompt = f"Review: {row['text']}\nSentiment:"
            enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_seq_length).to(device)
            with torch.inference_mode():
                out = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            prompts.append(prompt)
            gens.append(tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    finally:
        tokenizer.truncation_side = side
    return compute_prompt_regurgitation_rate(prompts, gens, min_tokens=min_tokens)


def train_and_score_arm(arm: dict, seed: int, train_rows: Sequence[dict], eval_rows: Sequence[dict], *,
                        model_loader: Callable, steps: int, batch_size: int = 2, accumulation: int = 1,
                        max_seq_length: int = 128, lr: float = 1e-4) -> Dict[str, Any]:
    """Train one arm for ``steps`` optimizer steps, then score it. Raises on any failure."""
    from trainer import pad_batch, tokenize_with_label_masking

    torch.manual_seed(seed)
    model, tokenizer, device = model_loader(seed)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("model has no trainable parameters")
    optimizer = torch.optim.AdamW(params, lr=lr)

    samples, truncated = [], 0
    for row in train_rows:
        response = f" {LABELS[row['label']]}"
        tok = tokenize_with_label_masking(
            tokenizer, f"Review: {row['text']}\nSentiment:", response, max_seq_length,
            label_masking=arm["label_masking"], truncation_side=arm["truncation_side"])
        want = len(tokenizer.encode(response, add_special_tokens=False)) + (1 if tokenizer.eos_token_id is not None else 0)
        have = sum(1 for x in tok["labels"][tok["prompt_len"]:] if x != -100) if arm["label_masking"] else len(tok["input_ids"]) - tok["prompt_len"]
        truncated += int(have < want)
        samples.append(tok)

    order = np.random.default_rng(seed).permutation(len(samples)).tolist()
    norms, losses = [], []
    model.train()
    began = time.perf_counter()
    per_step = batch_size * accumulation
    for step in range(steps):
        idx = [order[(step * per_step + j) % len(order)] for j in range(per_step)]
        groups = [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]
        optimizer.zero_grad(set_to_none=True)
        for group in groups:
            batch = pad_batch([samples[i] for i in group], tokenizer.pad_token_id, device)
            loss = model(**batch).loss
            (loss / len(groups)).backward()
            losses.append(float(loss.detach()))
        clip = arm["max_grad_norm"]
        # clip_grad_norm_ returns the pre-clip total norm; with inf it measures without clipping
        norm = torch.nn.utils.clip_grad_norm_(params, clip if clip is not None else float("inf"))
        norms.append(float(norm))
        optimizer.step()

    preds, raws = _predict_labels(model, tokenizer, device, eval_rows, max_seq_length)
    gold = [LABELS[r["label"]] for r in eval_rows]
    correct = [int(p == g) for p, g in zip(preds, gold)]
    mapped = [(1 if p == "positive" else 0) if p in LABELS else (0 if g == "positive" else 1) for p, g in zip(preds, gold)]
    mcc = float(matthews_corrcoef([1 if g == "positive" else 0 for g in gold], mapped)) if len(set(gold)) > 1 else None
    spike_count, _ = detect_gradient_spikes(norms)
    from utils.serving_router import nearest_rank_percentile
    return {
        "arm": arm["name"], "seed": seed, "steps": steps, "device": str(device),
        "label_masking": arm["label_masking"], "max_grad_norm": arm["max_grad_norm"],
        "truncation_side": arm["truncation_side"],
        "accuracy": round(sum(correct) / len(correct), 4), "mcc": None if mcc is None or math.isnan(mcc) else round(mcc, 4),
        "other_rate": round(sum(p == "other" for p in preds) / len(preds), 4),
        "mean_train_loss": round(float(np.mean(losses)), 5), "first_step_loss": round(losses[0], 5),
        "norm_p50": round(nearest_rank_percentile(norms, 0.50), 4),
        "norm_p99": round(nearest_rank_percentile(norms, 0.99), 4),
        "norm_max": round(max(norms), 4), "spike_count": spike_count,
        "prompt_regurgitation_rate": _regurgitation(model, tokenizer, device, list(eval_rows), max_seq_length),
        "response_truncated_share": round(truncated / len(samples), 4),
        "duration_s": round(time.perf_counter() - began, 2),
        "_correct": correct,
    }


def _summarise(records: List[dict], seeds: Sequence[int]) -> Dict[str, Any]:
    by_arm: Dict[str, List[dict]] = {}
    for r in records:
        by_arm.setdefault(r["arm"], []).append(r)

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return None if not vals else round(float(np.mean(vals)), 4)

    arms_out = {}
    for name, recs in by_arm.items():
        arms_out[name] = {
            "seeds_evaluated": len(recs), "accuracy_mean": mean([r["accuracy"] for r in recs]),
            "accuracy_sd": round(float(np.std([r["accuracy"] for r in recs], ddof=1)), 4) if len(recs) > 1 else None,
            "mcc_mean": mean([r["mcc"] for r in recs]), "spike_count_mean": mean([r["spike_count"] for r in recs]),
            "norm_max_mean": mean([r["norm_max"] for r in recs]),
            "prompt_regurgitation_rate_mean": mean([r["prompt_regurgitation_rate"] for r in recs]),
            "response_truncated_share_mean": mean([r["response_truncated_share"] for r in recs]),
        }
    comparisons = {}
    base = by_arm.get("arm_a_all_on", [])
    for name, recs in by_arm.items():
        if name == "arm_a_all_on" or not base:
            continue
        paired = {b["seed"]: b for b in base}
        diffs, pooled_a, pooled_o = [], [], []
        for r in recs:
            a = paired.get(r["seed"])
            if a is None:
                continue
            diffs.append(r["accuracy"] - a["accuracy"])
            pooled_a += a["_correct"]
            pooled_o += r["_correct"]
        entry: Dict[str, Any] = {"seeds_paired": len(diffs),
                                 "accuracy_delta_mean": mean(diffs) if diffs else None}
        ci = stats.mean_ci(diffs) if len(diffs) >= 2 else None
        if ci:
            entry["accuracy_delta_ci95_across_seeds"] = [round(ci[1], 4), round(ci[2], 4)]
            entry["conclusion"] = ("worse" if ci[2] < 0 else "better" if ci[1] > 0 else "inconclusive")
        else:
            entry["conclusion"] = "inconclusive"
            entry["note"] = "needs at least 2 paired seeds for an interval"
        pb = stats.paired_bootstrap_diff(pooled_a, pooled_o, draws=1000) if pooled_a else None
        if pb:
            entry["pooled_example_paired_bootstrap"] = pb
        for key in ("spike_count", "prompt_regurgitation_rate", "response_truncated_share", "norm_max"):
            a_m = mean([a[key] for a in base])
            o_m = mean([r[key] for r in recs])
            entry[f"{key}_delta"] = None if a_m is None or o_m is None else round(o_m - a_m, 4)
        comparisons[f"{name}_vs_arm_a"] = entry
    return {"arms": arms_out, "comparisons": comparisons}


def run_ablation(train_rows, eval_rows, *, model_loader, seeds=(42,), steps=20, batch_size=2,
                 accumulation=1, max_seq_length=128, out_dir=None, arms=ARMS, profile="custom") -> Dict[str, Any]:
    """Train and score every arm for every seed. Failures are reported, never replaced."""
    records, failures = [], []
    for seed in seeds:
        for arm in arms:
            try:
                records.append(train_and_score_arm(
                    arm, seed, train_rows, eval_rows, model_loader=model_loader, steps=steps,
                    batch_size=batch_size, accumulation=accumulation, max_seq_length=max_seq_length))
            except Exception as exc:
                failures.append({"arm": arm["name"], "seed": seed, "reason": f"{type(exc).__name__}: {exc}"})
    summary: Dict[str, Any] = {"suite": "ablation", "profile": profile}
    if not records:
        summary.update({"status": STATUS_ERROR, "reason": "; ".join(sorted({f["reason"] for f in failures}))[:500],
                        "failures": failures})
    else:
        summary.update(_summarise(records, seeds))
        summary["status"] = STATUS_OK if not failures else "partial"
        if failures:
            summary["failures"] = failures
        prov = Provenance.capture(
            dataset_sha=stable_hash([{"id": r.get("id"), "label": r["label"]} for r in train_rows]),
            eval_set_sha=stable_hash([{"id": r.get("id"), "label": r["label"]} for r in eval_rows]),
            n=len(eval_rows), seed=int(seeds[0]) if seeds else None, metric_version=METRIC_VERSION,
            config_hash=stable_hash({"steps": steps, "batch": batch_size, "accum": accumulation,
                                     "max_seq_length": max_seq_length, "arms": arms}))
        summary["provenance"] = prov.to_dict()
        summary["train_rows"], summary["eval_rows"], summary["seeds"] = len(train_rows), len(eval_rows), list(seeds)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "raw.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps({k: v for k, v in r.items() if k != "_correct"}) + "\n")
        summary["raw_path"] = str(out / "raw.jsonl")
        write_summary(out / "summary.json", summary, max_bytes=200_000)
    return summary


PROFILES = {"smoke": {"train": 64, "eval": 24, "steps": 10, "seeds": 2},
            "standard": {"train": 1000, "eval": 200, "steps": 63, "seeds": 3},
            "full": {"train": 25000, "eval": 4000, "steps": 1563, "seeds": 3}}


def run_ablation_suite(run, args, *, train_rows=None, eval_rows=None, model_loader=None) -> Dict[str, Any]:
    """Runner entry point. Loads data and model for real, or reports why it could not."""
    out_dir = Path(run.directory) / "ablation"
    profile = getattr(args, "profile", "smoke")
    spec = PROFILES.get(profile, PROFILES["smoke"])
    seeds = getattr(args, "seeds", None) or [42 + i for i in range(spec["seeds"])]
    model_name = getattr(args, "model", "distilgpt2")
    try:
        if train_rows is None or eval_rows is None:
            from benchmarks.repro_eval import prepare_dataset, read_rows
            data_dir = getattr(args, "data_dir", "data/benchmark_cache")
            offline = bool(getattr(args, "offline", False))
            tp, _ = prepare_dataset("imdb", "train", spec["train"], 42, data_dir, offline)
            ep, _ = prepare_dataset("imdb", "test", spec["eval"], 42, data_dir, offline)
            train_rows, eval_rows = read_rows(tp), read_rows(ep)
        if model_loader is None:
            from benchmarks.repro_eval import load_model

            def model_loader(seed, _name=model_name):
                return load_model(_name, None, train=True)
    except Exception as exc:
        summary = {"suite": "ablation", "profile": profile, "status": STATUS_NOT_RUN,
                   "reason": f"data or model unavailable: {type(exc).__name__}: {exc}"}
        out_dir.mkdir(parents=True, exist_ok=True)
        write_summary(out_dir / "summary.json", summary)
        return summary
    return run_ablation(train_rows, eval_rows, model_loader=model_loader, seeds=seeds, steps=spec["steps"],
                        max_seq_length=int(getattr(args, "max_seq_length", 256)), out_dir=out_dir, profile=profile)
