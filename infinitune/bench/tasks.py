"""Dataset loading and scoring for each benchmark task. Everything is deterministic given the seed."""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from infinitune.bench.presets import Preset
from infinitune.eval.metrics import compute_metric

SEED = 42


# ------------------------------------------------------------------ parsing helpers (unit-tested)

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gsm8k_gold(answer: str) -> str:
    """The reference final answer: the text after '####', commas removed."""
    tail = answer.split("####")[-1].strip() if "####" in answer else ""
    return tail.replace(",", "")


def gsm8k_extract(text: str) -> str:
    """The model's final answer: the number after '####' if present, else the last number in the text; '' when there is none.
    An untuned base model does not stop after answering: it goes on to invent the next 'Question: ...' and its answer, which would otherwise be
    scored as this question's answer. So the text is cut at the first sign of a new question (this only ever affects models that run on)."""
    text = text.split("\nQuestion:")[0].split("\n\n\n")[0]
    seg = text.split("####")[-1] if "####" in text else text
    nums = _NUM.findall(seg if "####" in text else text)
    if not nums:
        return ""
    return (nums[0] if "####" in text else nums[-1]).replace(",", "")


def parse_mr(mr: str) -> List[Tuple[str, str]]:
    """'name[The Eagle], food[Japanese]' -> [('name', 'The Eagle'), ('food', 'Japanese')]. Values may contain commas inside the brackets."""
    return [(k.strip(), v.strip()) for k, v in re.findall(r"([^\[\],]+?)\[(.*?)\]", mr)]


def slot_value_rate(mr: str, text: str) -> Tuple[int, int]:
    """(slot values found in the text, total slots). A deliberately simple case-insensitive substring check: it can miss paraphrases such as
    'cheap' for 'less than 20' and it cannot detect contradictions."""
    slots = parse_mr(mr)
    low = text.lower()
    return sum(v.lower() in low for _, v in slots), len(slots)


# ------------------------------------------------------------------ data loading

IMDB_IDS = ("stanfordnlp/imdb", "imdb")            # namespaced id first: current Hub clients reject bare ids
GSM8K_IDS = ("openai/gsm8k", "gsm8k")
ALPACA_IDS = ("tatsu-lab/alpaca",)

def _hf(names, split: str, config: Optional[str] = None):
    """Load a Hub dataset split. ``names`` is one id or several candidates tried in order: newer ``datasets``/``huggingface_hub`` releases (the Colab
    default) reject the old bare ids such as ``imdb`` ("Repository id must be namespace/name"), while an offline cache may only hold the bare id.
    Every failed candidate is kept so the final error says what was tried."""
    from datasets import load_dataset
    tried: List[str] = []
    for name in ([names] if isinstance(names, str) else list(names)):
        try:
            ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
            print(f"[bench] dataset {name!r} split {split!r}: {len(ds)} rows", flush=True)
            return ds
        except Exception as exc:                                    # noqa: BLE001 - try the next id, report all at the end
            tried.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
    raise RuntimeError("could not load dataset split %r; tried -> %s" % (split, " | ".join(tried)))


def _e2e(split: str) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("GEM/e2e_nlg", f"default/{split}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    return pq.read_table(f).to_pylist()


def _take(rows: Sequence[Any], n: int, seed: int) -> List[Any]:
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    return [rows[i] for i in idx[:n]]


def load_task(p: Preset, seed: int = SEED, loaders: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(train records, eval rows). Eval rows never appear in training: imdb/gsm8k/e2e use the upstream test/validation splits, alpaca holds out
    by index. ``loaders`` lets tests inject small synthetic data instead of downloading."""
    n_train, n_eval = p.rows_needed, p.eval_rows
    if loaders and p.task in loaders:
        return loaders[p.task](p, n_train, n_eval, seed)
    if p.task == "imdb":
        tr, te = _hf(IMDB_IDS, "train"), _hf(IMDB_IDS, "test")
        names = {0: "negative", 1: "positive"}
        train = [{"input": r["text"], "label": names[r["label"]]} for r in _take(list(tr), n_train, seed)]
        pos = [r for r in te if r["label"] == 1]
        neg = [r for r in te if r["label"] == 0]
        half = n_eval // 2
        ev = _take(pos, half, seed) + _take(neg, n_eval - half, seed)
        random.Random(seed).shuffle(ev)
        return train, [{"input": r["text"], "label": names[r["label"]]} for r in ev]
    if p.task == "gsm8k":
        tr, te = list(_hf(GSM8K_IDS, "train", "main")), list(_hf(GSM8K_IDS, "test", "main"))
        train = [{"prompt": f"Question: {r['question']}\nAnswer:", "completion": " " + r["answer"]} for r in _take(tr, n_train, seed)]
        ev = [{"prompt": f"Question: {r['question']}\nAnswer:", "gold": gsm8k_gold(r["answer"])} for r in _take(te, n_eval, seed)]
        return train, ev
    if p.task == "e2e":
        tr, va = _e2e("train"), _e2e("validation")
        train = [{"prompt": f"Meaning representation: {r['meaning_representation']}\nDescription:", "completion": " " + r["target"]} for r in _take(tr, n_train, seed)]
        ev = []
        for r in _take(va, n_eval, seed):
            refs = [x for x in (r.get("references") or []) if x] or [r["target"]]
            ev.append({"prompt": f"Meaning representation: {r['meaning_representation']}\nDescription:", "mr": r["meaning_representation"], "refs": list(refs)})
        return train, ev
    if p.task == "alpaca":
        rows = list(_hf(ALPACA_IDS, "train"))
        idx = list(range(len(rows)))
        random.Random(seed).shuffle(idx)
        held, rest = [rows[i] for i in idx[:n_eval]], [rows[i] for i in idx[n_eval:n_eval + n_train]]

        def prompt(r):
            return f"Instruction: {r['instruction']}\n" + (f"Input: {r['input']}\n" if r["input"] else "") + "Response:"
        return ([{"prompt": prompt(r), "completion": " " + r["output"]} for r in rest], [{"prompt": prompt(r), "completion": " " + r["output"]} for r in held])
    raise KeyError(f"unknown task {p.task!r}")


# ------------------------------------------------------------------ scoring

def _ci(r) -> Optional[List[float]]:
    return (r.detail or {}).get("ci")


def _m(mid: str, rows, **kw) -> Dict[str, Any]:
    r = compute_metric(mid, rows, **kw)
    return {"status": r.status, "value": r.value, "ci95": _ci(r), "reason": r.reason}


def classification_label(text: str, words: Sequence[str]) -> str:
    low = text.strip().lower()
    return next((w for w in words if low.startswith(w.lower())), "")


def score_imdb(rows, outputs):
    words = ["negative", "positive"]
    preds = [classification_label(o, words) for o in outputs]
    r = [{"label": x["label"], "prediction": p} for x, p in zip(rows, preds)]
    per_row = [float(p == x["label"]) for p, x in zip(preds, rows)]
    metrics = {"accuracy": _m("accuracy", r, classes=words), "macro_f1": _m("macro_f1", r, classes=words, bootstrap_draws=300), "mcc": _m("mcc", r, classes=words, bootstrap_draws=300),
               "off_format_rate": {"status": "ok", "value": sum(p == "" for p in preds) / len(preds), "ci95": None, "reason": None}}
    return "accuracy", per_row, metrics


def score_gsm8k(rows, outputs):
    preds = [gsm8k_extract(o) for o in outputs]
    r = [{"label": x["gold"], "prediction": p} for x, p in zip(rows, preds)]
    per_row = []
    for x, p in zip(rows, preds):
        try:
            per_row.append(float(p != "" and abs(float(p) - float(x["gold"])) < 1e-6))
        except ValueError:
            per_row.append(0.0)
    return "numeric_answer_accuracy", per_row, {"numeric_answer_accuracy": _m("numeric_answer_accuracy", r),
                                                 "no_answer_rate": {"status": "ok", "value": sum(p == "" for p in preds) / len(preds), "ci95": None, "reason": None}}


def score_e2e(rows, outputs):
    first = [{"label": x["refs"][0], "prediction": o} for x, o in zip(rows, outputs)]
    metrics = {"bleu_single_ref": _m("bleu", first, bootstrap_draws=200), "rouge_l": _m("rouge_l", first, bootstrap_draws=200), "chrf": _m("chrf", first, bootstrap_draws=200)}
    found = tot = 0
    for x, o in zip(rows, outputs):
        a, b = slot_value_rate(x["mr"], o)
        found, tot = found + a, tot + b
    metrics["slot_value_present_rate"] = {"status": "ok" if tot else "not_run", "value": found / tot if tot else None, "ci95": None,
                                          "reason": None if tot else "no slots parsed", "note": "simple case-insensitive substring match; misses paraphrases, cannot detect contradictions"}
    try:                                                              # multi-reference BLEU, the way the E2E task is usually reported, when sacrebleu is installed
        import sacrebleu
        k = max(len(x["refs"]) for x in rows)
        refs = [[x["refs"][j] if j < len(x["refs"]) else x["refs"][0] for x in rows] for j in range(k)]
        metrics["bleu_multi_ref_sacrebleu"] = {"status": "ok", "value": sacrebleu.corpus_bleu(list(outputs), refs).score, "ci95": None, "reason": None}
    except Exception as exc:                                          # noqa: BLE001
        metrics["bleu_multi_ref_sacrebleu"] = {"status": "not_run", "value": None, "ci95": None, "reason": f"sacrebleu unavailable: {type(exc).__name__}"}
    per_row = []
    for r in first:
        res = compute_metric("rouge_l", [r])
        per_row.append(float(res.value) if res.status == "ok" else 0.0)
    return "rouge_l", per_row, metrics


def score_alpaca(losses: Sequence[float]):
    r = [{"loss": float(l)} for l in losses]
    return "neg_loss", [-float(l) for l in losses], {"heldout_loss": _m("heldout_loss", r), "perplexity": _m("perplexity", r)}


SCORERS = {"imdb": score_imdb, "gsm8k": score_gsm8k, "e2e": score_e2e}
