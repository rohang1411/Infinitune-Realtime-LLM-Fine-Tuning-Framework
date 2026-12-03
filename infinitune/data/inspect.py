"""Data inspector (WP-D.5): everything worth knowing about a dataset before spending compute on it.

``inspect_records`` takes canonical records (see ``normalize``) and returns a JSON-serialisable report with a
``warnings`` list of ``{code, severity, message, fix}``. Every check is independent and reports ``not_run`` with a
reason when it cannot run (no tokenizer, no timestamp, optional library missing); none is silently skipped.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence

from infinitune.data.privacy import RegexRedactor
from infinitune.data.splits import contamination_report, near_duplicate_pairs
from infinitune.provenance import stable_hash

MOJIBAKE = re.compile(r"(Ã[\x80-\xbf]|â€[\x80-\xbf™œ\x9d]|Â[\xa0-\xbf]|ï¿½)")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TIME_NAMES = {"timestamp", "date", "created_at", "time", "datetime", "published", "created", "updated_at", "year"}


def _pct(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def record_text(rec: Dict[str, Any], canonical: str) -> str:
    if canonical == "language_modeling":
        return rec.get("text", "")
    if canonical == "prompt_completion":
        return rec.get("prompt", "") + rec.get("completion", "")
    if canonical == "classification":
        return rec.get("input", "")
    if canonical == "conversational":
        return "\n".join(m["content"] for m in rec.get("messages", []))
    if canonical in ("preference", "unpaired_preference"):
        def flat(v):
            return "\n".join(m["content"] for m in v) if isinstance(v, list) else str(v)
        return flat(rec.get("prompt", "")) + "\n" + flat(rec.get("chosen", rec.get("completion", "")))
    return str(rec)


def _warn(out: List[Dict[str, str]], code: str, severity: str, message: str, fix: str = "") -> None:
    out.append({"code": code, "severity": severity, "message": message, "fix": fix})


def inspect_records(records: Sequence[Dict[str, Any]], canonical: str, *, tokenizer=None, max_seq_length: Optional[int] = None,
                    label_words: Optional[Sequence[str]] = None, eval_records: Optional[Sequence[Dict[str, Any]]] = None,
                    times: Optional[Sequence[Any]] = None, sample_for_near_dup: int = 5000, language_detector=None) -> Dict[str, Any]:
    n = len(records)
    report: Dict[str, Any] = {"n": n, "canonical": canonical, "checks": {}}
    warnings: List[Dict[str, str]] = []
    texts = [record_text(r, canonical) for r in records]

    if n == 0:
        _warn(warnings, "empty", "error", "no usable rows", "check the source and the detected mapping")
        report["warnings"] = warnings
        return report
    if n < 200:
        _warn(warnings, "tiny_dataset", "warn", f"only {n} rows: confidence intervals will be wide and fine-tuning may overfit",
              "cap epochs, use k-fold evaluation, or add data")

    # --- empty / short rows
    chars = sorted(len(t) for t in texts)
    empty = sum(1 for t in texts if not t.strip())
    report["checks"]["lengths_chars"] = {"p50": _pct(chars, .5), "p95": _pct(chars, .95), "p99": _pct(chars, .99), "max": chars[-1], "empty": empty}
    if empty:
        _warn(warnings, "empty_rows", "warn", f"{empty} rows are empty after normalization", "drop them")

    # --- token lengths and truncation
    if tokenizer is not None:
        try:
            lens = sorted(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts[:20000])
            tl = {"p50": _pct(lens, .5), "p95": _pct(lens, .95), "p99": _pct(lens, .99), "max": lens[-1], "sampled": len(lens),
                  "histogram": _histogram(lens)}
            if max_seq_length:
                trunc = sum(1 for x in lens if x > max_seq_length) / len(lens)
                tl["truncated_share"] = trunc
                if trunc > 0.05:
                    _warn(warnings, "truncation", "warn", f"{trunc:.0%} of examples exceed max_seq_length={max_seq_length} (p99={tl['p99']:.0f})",
                          f"raise max_seq_length toward {int(tl['p99'])} or accept left-truncation of the prompt")
                elif lens[-1] and tl["p99"] * 2 < max_seq_length:
                    _warn(warnings, "seq_length_too_large", "info", f"max_seq_length={max_seq_length} is more than twice the data's p99 ({tl['p99']:.0f})",
                          "lower it to save memory and compute")
            report["checks"]["token_lengths"] = {"status": "ok", **tl}
        except Exception as exc:
            report["checks"]["token_lengths"] = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    else:
        report["checks"]["token_lengths"] = {"status": "not_run", "reason": "no tokenizer given"}

    # --- labels
    if canonical == "classification":
        labels = [r["label"] for r in records]
        counts = Counter(labels)
        majority = max(counts.values()) / n
        lab = {"counts": dict(counts), "n_classes": len(counts), "majority_baseline": majority}
        report["checks"]["labels"] = lab
        if majority > 0.9:
            _warn(warnings, "imbalance", "warn", f"majority class is {majority:.0%}: accuracy is a poor metric here", "use MCC or macro-F1 as primary")
        if len(counts) > 50:
            _warn(warnings, "many_labels", "info", f"{len(counts)} labels: generated label words get unwieldy", "consider a classification head")
        words = list(label_words or counts)
        if tokenizer is not None:
            toks = {w: tokenizer.encode(" " + str(w), add_special_tokens=False) for w in words}
            multi = {w: len(t) for w, t in toks.items() if len(t) > 1}
            first = Counter(t[0] for t in toks.values() if t)
            shared = [w for w, t in toks.items() if t and first[t[0]] > 1]
            report["checks"]["label_tokenization"] = {"status": "ok", "tokens": {w: len(t) for w, t in toks.items()}, "multi_token": multi, "shared_first_token": shared}
            if shared:
                _warn(warnings, "label_prefix_clash", "warn", f"labels share a first token: {shared[:5]}", "use forced-choice scoring over full sequences or distinct label words")
            elif multi:
                _warn(warnings, "multi_token_labels", "info", f"labels span several tokens: {dict(list(multi.items())[:5])}", "forced-choice scoring over full label sequences handles this")
        else:
            report["checks"]["label_tokenization"] = {"status": "not_run", "reason": "no tokenizer given"}
        # order effects: few runs of identical labels means the file is sorted by label
        runs = 1 + sum(1 for a, b in zip(labels, labels[1:]) if a != b)
        expected_runs = 1 + (n - 1) * (1 - sum((c / n) ** 2 for c in counts.values()))
        sorted_by_label = n >= 50 and len(counts) > 1 and runs < 0.2 * expected_runs
        report["checks"]["order"] = {"label_runs": runs, "expected_runs_if_shuffled": round(expected_runs, 1), "sorted_by_label": sorted_by_label}
        if sorted_by_label:
            _warn(warnings, "sorted_by_label", "warn", f"labels appear in {runs} runs (a shuffled file would have about {expected_runs:.0f})",
                  "shuffle before training; for streams the order is part of the experiment")
    else:
        report["checks"]["labels"] = {"status": "not_applicable"}

    # --- duplicates
    hashes = [stable_hash(t) for t in texts]
    exact = n - len(set(hashes))
    report["checks"]["duplicates"] = {"exact": exact, "exact_share": exact / n}
    if exact / n > 0.01:
        _warn(warnings, "duplicates", "warn", f"{exact} exact duplicate rows ({exact / n:.1%})", "deduplicate; duplicates inflate scores when they straddle splits")
    try:
        idx = list(range(n))[:sample_for_near_dup]
        pairs = near_duplicate_pairs([texts[i] for i in idx])
        report["checks"]["duplicates"]["near_pairs"] = len(pairs)
        report["checks"]["duplicates"]["near_sampled"] = len(idx)
    except ValueError as exc:
        report["checks"]["duplicates"]["near_status"] = f"not_run: {exc}"

    # --- contamination against eval
    if eval_records is not None:
        et = [record_text(r, canonical) for r in eval_records]
        rep = contamination_report(texts, et)
        report["checks"]["contamination"] = rep
        if rep.get("status") == "ok" and (rep["exact"] or rep["near"]):
            _warn(warnings, "contamination", "error", f"{rep['exact']} exact and {rep['near']} near-duplicate eval rows also appear in training",
                  "remove them from the eval set (drop_eval_indices)")
    else:
        report["checks"]["contamination"] = {"status": "not_run", "reason": "no eval set given"}

    # --- encoding and control characters
    moj = sum(1 for t in texts if MOJIBAKE.search(t))
    ctrl = sum(1 for t in texts if CONTROL.search(t))
    repl = sum(1 for t in texts if "\ufffd" in t)
    nonnorm = sum(1 for t in texts if unicodedata.normalize("NFC", t) != t)
    report["checks"]["encoding"] = {"mojibake_rows": moj, "control_char_rows": ctrl, "replacement_char_rows": repl, "non_nfc_rows": nonnorm}
    if moj or repl:
        _warn(warnings, "encoding", "warn", f"{moj} rows look like mojibake and {repl} contain replacement characters", "re-read the source with the correct encoding")
    if ctrl:
        _warn(warnings, "control_chars", "info", f"{ctrl} rows contain control characters", "strip them")

    # --- PII
    red = RegexRedactor()
    pii: Counter = Counter()
    rows_with = 0
    for t in texts[:20000]:
        c = red.scan(t)
        if c:
            rows_with += 1
            pii.update(c)
    report["checks"]["pii"] = {"rows_with_pii": rows_with, "by_kind": dict(pii), "sampled": min(n, 20000), "method": "regex"}
    if rows_with:
        _warn(warnings, "pii", "warn", f"{rows_with} sampled rows match PII patterns {dict(pii)}", "enable redaction before persistence (privacy.RegexRedactor or Presidio)")

    # --- language mix
    if language_detector is None:
        report["checks"]["language"] = {"status": "not_run", "reason": "no language detector installed; pass language_detector=callable(text)->code"}
    else:
        langs = Counter(language_detector(t) for t in texts[:2000] if t.strip())
        report["checks"]["language"] = {"status": "ok", "counts": dict(langs)}
        if len(langs) > 1 and langs.most_common(1)[0][1] / sum(langs.values()) < 0.9:
            _warn(warnings, "language_mix", "info", f"mixed languages: {dict(langs.most_common(4))}", "check the model supports them")

    # --- time
    if times is not None and len(times) == n:
        ts = [str(t) for t in times]
        monotonic = all(a <= b for a, b in zip(ts, ts[1:]))
        report["checks"]["time"] = {"status": "ok", "min": min(ts), "max": max(ts), "sorted_by_time": monotonic}
        _warn(warnings, "has_timestamp", "info", "a time field exists", "offer a temporal held-out split for drift evaluations")
    else:
        report["checks"]["time"] = {"status": "not_run", "reason": "no timestamp column"}

    report["warnings"] = warnings
    return report


def _histogram(sorted_vals: Sequence[float], bins: int = 10) -> List[Dict[str, float]]:
    lo, hi = sorted_vals[0], sorted_vals[-1]
    if hi == lo:
        return [{"lo": lo, "hi": hi, "count": len(sorted_vals)}]
    width = (hi - lo) / bins
    out = [{"lo": lo + i * width, "hi": lo + (i + 1) * width, "count": 0} for i in range(bins)]
    for v in sorted_vals:
        out[min(int((v - lo) / width), bins - 1)]["count"] += 1
    return out
