"""Dataset loading and scoring for each benchmark task. Everything is deterministic given the seed."""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from infinitune.bench.guards import check_rows
from infinitune.bench.presets import Preset
from infinitune.eval.metrics import compute_metric

SCORER_VERSION = 2          # 2: outputs are cut at a run-on next-example marker before scoring (see clean_output); 1: no cutting
TASK_SCORER_VERSION = {"gsm8k": 3}          # 3: an answer that is stated counts before later numbers, and '[Question]' ends the text (see gsm8k_extract)


def scorer_version(task: str) -> int:
    return TASK_SCORER_VERSION.get(task, SCORER_VERSION)
SEED = 42


# ------------------------------------------------------------------ parsing helpers (unit-tested)

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def gsm8k_gold(answer: str) -> str:
    """The reference final answer: the text after '####', commas removed."""
    tail = answer.split("####")[-1].strip() if "####" in answer else ""
    return tail.replace(",", "")


_NEXT_QUESTION = re.compile(r"\n\s*(?:\[\s*Question\s*\]|Question\s*:)", re.I)
_STATED_ANSWER = re.compile(r"\banswer\s*(?:is|:|=)\s*[^\d\n.-]{0,20}(-?\d[\d,]*(?:\.\d+)?)", re.I)


def gsm8k_extract(text: str) -> str:
    """The model's final answer: the number after '####' if present, else the first number the text states as the answer ("The answer is 52"), else the last number; '' when there is none.
    An untuned base model does not stop after answering: it goes on to invent the next question, as 'Question: ...' or '[Question]...', and its numbers would otherwise be scored as this
    question's answer. So the text is cut at the first sign of a new question, and an answer that is stated counts before any later number. Until version 3 only 'Question:' was cut and the last
    number was taken, which scored correct answers of untuned Qwen2.5 models as wrong (5-9% instead of 36-67%)."""
    text = _NEXT_QUESTION.split(text)[0].split("\n\n\n")[0]
    if "####" in text:
        nums = _NUM.findall(text.split("####")[-1])
        return nums[0].replace(",", "") if nums else ""
    stated = _STATED_ANSWER.search(text)
    if stated:
        return stated.group(1).replace(",", "")
    nums = _NUM.findall(text)
    return nums[-1].replace(",", "") if nums else ""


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
YELP_IDS = ("fancyzhx/yelp_polarity", "yelp_polarity")      # the Hub moved the old bare id there; the second binary-sentiment dataset of the gate operating curve (restaurant reviews, 560k train / 38k test)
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
        except Exception as exc:                                    # noqa: BLE001 - try the next id, report all at the end
            tried.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        print(f"[bench] dataset {name!r} split {split!r}: {len(ds)} rows", flush=True)
        check_rows(name, split, len(ds))                            # another version of the data stops the run here; the next id is not tried
        return ds
    raise RuntimeError("could not load dataset split %r; tried -> %s" % (split, " | ".join(tried)))


# The original E2E challenge files (the ones the LoRA paper and most published numbers use), at a fixed commit. GEM/e2e_nlg is the CLEANED corpus (Dusek et al. 2019, arXiv 1911.03905): other
# inputs, 33,525 training pairs instead of 42,061 and far fewer references per test input, so a BLEU measured on it cannot be compared with those numbers.
E2E_ORIGINAL_URL = "https://raw.githubusercontent.com/tuetschek/e2e-dataset/ab0d967dd5729ce455ef14ba9ffafc456a335264/"
E2E_ORIGINAL = {"train": ("trainset.csv", "f27d48df45815288ab15619d47a79028c300fbb7f42e373668aba0b98c1d57c6"),                  # 42,061 pairs
                "validation": ("devset.csv", "fc26b78cdb849c80545f513b223d1e051138b43882eeb79e3eb153e689c864f9"),              # 4,672 pairs, 547 inputs
                "test": ("testset_w_refs.csv", "edc8db685e39bb9824d5bd70c18b1c9b0412d14b527aa960e2d1c8251ee15ccd")}            # 4,693 pairs, 630 inputs


def _e2e_original(split: str, tries: int = 4) -> List[Dict[str, Any]]:
    """One row per (input, reference) pair of the original challenge files; refused when a file is not byte for byte the expected one."""
    import csv
    import http.client
    import io
    import time
    import urllib.request
    name, want = E2E_ORIGINAL[split]
    for n in range(1, tries + 1):
        try:
            with urllib.request.urlopen(E2E_ORIGINAL_URL + name, timeout=60) as r:                   # noqa: S310 - a constant https address
                data = r.read()
            break
        except (OSError, http.client.HTTPException) as exc:
            if n == tries:
                raise ConnectionError(f"could not download {E2E_ORIGINAL_URL + name}: {type(exc).__name__}: {exc}") from exc
            time.sleep(5 * n)
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise RuntimeError(f"{name} is not the expected file (sha256 {got[:12]}, expected {want[:12]})")
    rows = [{"meaning_representation": r["mr"], "target": r["ref"], "references": [r["ref"]]} for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))]
    print(f"[bench] original E2E challenge data, split {split!r}: {len(rows)} pairs, {len({r['meaning_representation'] for r in rows})} distinct inputs", flush=True)
    check_rows("E2E original", split, len(rows))
    return rows


def _e2e(split: str) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("GEM/e2e_nlg", f"default/{split}/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
    rows = pq.read_table(f).to_pylist()
    print(f"[bench] cleaned E2E corpus (GEM/e2e_nlg), split {split!r}: {len(rows)} rows", flush=True)
    check_rows("GEM/e2e_nlg (cleaned)", split, len(rows))
    return rows


def _take(rows: Sequence[Any], n: int, seed: int) -> List[Any]:
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    return [rows[i] for i in idx[:n]]


def load_task(p: Preset, seed: int = SEED, loaders: Optional[Dict[str, Any]] = None, eval_seed: int = SEED) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(train records, eval rows). Eval rows never appear in training: imdb/gsm8k/e2e use the upstream test/validation splits, alpaca holds out
    by index. ``seed`` chooses the training rows (and, with the same value, the training randomness); ``eval_seed`` chooses the evaluation rows and stays at the
    default so that runs with different seeds are scored on the SAME held-out rows (their spread is then training variance, not a different test set).
    ``loaders`` lets tests inject small synthetic data instead of downloading."""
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
        ev = _take(pos, half, eval_seed) + _take(neg, n_eval - half, eval_seed)
        random.Random(eval_seed).shuffle(ev)
        return train, [{"input": r["text"], "label": names[r["label"]]} for r in ev]
    if p.task == "yelp":
        names = {0: "negative", 1: "positive"}
        tr, te = _hf(YELP_IDS, "train"), _hf(YELP_IDS, "test")
        idx = list(range(len(tr)))
        random.Random(seed).shuffle(idx)
        train = [{"input": r["text"], "label": names[r["label"]]} for r in tr.select(idx[:n_train])]
        te_list = list(te)
        pos = [r for r in te_list if r["label"] == 1]
        neg = [r for r in te_list if r["label"] == 0]
        half = n_eval // 2
        ev = _take(pos, half, eval_seed) + _take(neg, n_eval - half, eval_seed)
        random.Random(eval_seed).shuffle(ev)
        return train, [{"input": r["text"], "label": names[r["label"]]} for r in ev]
    if p.task == "gsm8k":
        tr, te = list(_hf(GSM8K_IDS, "train", "main")), list(_hf(GSM8K_IDS, "test", "main"))
        train = [{"prompt": f"Question: {r['question']}\nAnswer:", "completion": " " + r["answer"]} for r in _take(tr, n_train, seed)]
        ev = [{"prompt": f"Question: {r['question']}\nAnswer:", "gold": gsm8k_gold(r["answer"])} for r in _take(te, n_eval, eval_seed)]
        return train, ev
    if p.task == "e2e":
        tr, va = (_e2e_original("train"), _e2e_original(p.eval_split.split(":")[1])) if p.eval_split.startswith("original:") else (_e2e("train"), _e2e(p.eval_split))
        train = [{"prompt": f"Meaning representation: {r['meaning_representation']}\nDescription:", "completion": " " + r["target"]} for r in _take(tr, n_train, seed)]
        ev = []
        if p.unique_mr:
            return train, e2e_unique_mr_rows(va, n_eval, eval_seed)
        for r in _take(va, n_eval, eval_seed):
            refs = [x for x in (r.get("references") or []) if x] or [r["target"]]
            ev.append({"prompt": f"Meaning representation: {r['meaning_representation']}\nDescription:", "mr": r["meaning_representation"], "refs": list(refs)})
        return train, ev
    if p.task == "alpaca":
        rows = list(_hf(ALPACA_IDS, "train"))
        idx = list(range(len(rows)))
        random.Random(eval_seed).shuffle(idx)
        held_idx = idx[:n_eval]
        rest_idx = idx[n_eval:]
        random.Random(seed).shuffle(rest_idx)                        # the training rows depend on the seed; the held-out rows never do
        held, rest = [rows[i] for i in held_idx], [rows[i] for i in rest_idx[:n_train]]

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


def e2e_unique_mr_rows(rows: Sequence[Dict[str, Any]], n_eval: int = 0, eval_seed: int = SEED) -> List[Dict[str, Any]]:
    """One evaluation row per DISTINCT meaning representation, carrying every reference written for it (the GEM files repeat an MR once per reference). The official
    E2E scoring generates once per MR and compares with all of its references. ``n_eval`` 0 keeps every MR. A split with no references at all is refused with a clear message
    (some GEM test files carry empty targets), never scored against nothing."""
    by_mr: Dict[str, List[str]] = {}
    for r in rows:
        refs = by_mr.setdefault(r["meaning_representation"], [])
        for x in list(r.get("references") or []) + [r.get("target")]:
            if x and x.strip() and x not in refs:
                refs.append(x)
    empty = [mr for mr, refs in by_mr.items() if not refs]
    if empty:
        raise RuntimeError(f"{len(empty)} of {len(by_mr)} meaning representations in this split have no reference text; use eval_split=validation or a copy of the split that has references")
    mrs = sorted(by_mr)
    if n_eval and n_eval < len(mrs):
        mrs = _take(mrs, n_eval, eval_seed)
    return [{"prompt": f"Meaning representation: {mr}\nDescription:", "mr": mr, "refs": list(by_mr[mr])} for mr in mrs]


def official_bleu(rows, outputs) -> Optional[float]:
    """Multi-reference BLEU as the official E2E scorer (github.com/tuetschek/e2e-metrics, NIST mteval) computes it: upper and lower case are ignored, and a row with fewer references is not padded.
    Compared with that scorer on 2026-12-24 for eight systems of the 2017 challenge: equal within 0.02 points. None when sacrebleu is missing."""
    try:
        import sacrebleu
    except ImportError:
        return None
    k = max(len(x["refs"]) for x in rows)
    return sacrebleu.corpus_bleu(list(outputs), [[x["refs"][j] if j < len(x["refs"]) else None for x in rows] for j in range(k)], lowercase=True).score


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
    official = official_bleu(rows, outputs)
    metrics["bleu_multi_ref_official"] = {"status": "ok" if official is not None else "not_run", "value": official, "ci95": None, "reason": None if official is not None else "sacrebleu unavailable",
                                          "note": "case ignored, as the official E2E scorer does; use this one for any comparison with a published E2E score"}
    per_row = []
    best = []
    for x, r, o in zip(rows, first, outputs):
        res = compute_metric("rouge_l", [r])
        per_row.append(float(res.value) if res.status == "ok" else 0.0)
        scored = [compute_metric("rouge_l", [{"label": ref, "prediction": o}]) for ref in x["refs"]] if len(x["refs"]) > 1 else [res]
        best.append(max((float(q.value) for q in scored if q.status == "ok"), default=0.0))
    if rows and any(len(x["refs"]) > 1 for x in rows):
        metrics["rouge_l_best_of_refs"] = {"status": "ok", "value": sum(best) / len(best), "ci95": None, "reason": None,
                                           "note": "per output: the best ROUGE-L F1 over all of its references, averaged; the official toolkit uses a different F-measure weighting, so compare with care"}
    return "rouge_l", per_row, metrics


def score_alpaca(losses: Sequence[float]):
    r = [{"loss": float(l)} for l in losses]
    return "neg_loss", [-float(l) for l in losses], {"heldout_loss": _m("heldout_loss", r), "perplexity": _m("perplexity", r)}


SCORERS = {"imdb": score_imdb, "yelp": score_imdb, "gsm8k": score_gsm8k, "e2e": score_e2e}


# ------------------------------------------------------------------ fair baselines, output cleaning, fingerprints

_STOP_MARKERS = ("\nQuestion:", "\nMeaning representation:", "\nReview:", "\nInstruction:", "\n\n\n")


def clean_output(task: str, text: str) -> str:
    """Cut a model's output where it starts inventing the NEXT example. A tuned model stops at its end-of-sequence token; an untuned base model does not,
    and without this its run-on text is scored as if it were the answer (this is what made the first GSM8K base figure meaningless). Applied identically
    to every system that is scored, so it never favours one of them. E2E descriptions are one line, so they are cut at the first newline."""
    cut = len(text)
    for m in _STOP_MARKERS:
        k = text.find(m)
        if k != -1:
            cut = min(cut, k)
    text = text[:cut]
    if task == "e2e":
        text = text.split("\n")[0]
    return text.strip() if task in ("e2e", "imdb", "yelp") else text


def fewshot_prefix(p: Preset, train_records: Sequence[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    """The k worked examples shown to the untuned base model: the first training rows (balanced between the two classes for IMDb). Never an evaluation row."""
    k = p.few_shot_k
    if k <= 0 or not train_records:
        return "", {"k": 0}
    if p.task in ("imdb", "yelp"):
        pos = [r for r in train_records if r["label"] == "positive"]
        neg = [r for r in train_records if r["label"] == "negative"]
        chosen = []
        for i in range(k):
            pool = pos if i % 2 == 0 else neg
            if pool:
                chosen.append(pool[i // 2] if i // 2 < len(pool) else pool[0])
        parts = [f"Review: {r['input'][: p.few_shot_max_chars].strip()}\nSentiment: {r['label']}\n\n" for r in chosen]
    else:
        chosen = list(train_records[:k])
        parts = [f"{r['prompt'][-p.few_shot_max_chars * 4:]}{r['completion']}\n\n" for r in chosen]
    text = "".join(parts)
    return text, {"k": len(chosen), "prefix_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], "prefix_chars": len(text)}


def rows_fingerprint(rows: Sequence[Dict[str, Any]]) -> str:
    """Order-sensitive hash of the exact rows used, so two runs can be shown to have used the same data (or not)."""
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
    return h.hexdigest()[:16]
