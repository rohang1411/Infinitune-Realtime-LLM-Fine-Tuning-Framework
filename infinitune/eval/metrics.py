"""Metric implementations (WP-2.0). Every metric returns a ``Result``: ``ok`` with provenance and a confidence
interval where the registry declares one, or ``not_run`` naming the missing input. Nothing is ever defaulted.

Input rows are dicts; the keys a metric needs are listed in ``REQUIRES``. Classification metrics are computed
over the REAL classes: an output that is not a class counts as an error for the gold class and is reported through
``format_valid_rate`` (the 'other' bucket never dilutes F1, fixing the artefact in the v1 evaluator).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from infinitune.eval.stats import bootstrap_ci, mean_ci, spearman, wilson_interval
from infinitune.provenance import Provenance, Result

METRIC_VERSION = "1"
INVALID = "__invalid__"
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")

REQUIRES = {
    "accuracy": ("label", "prediction"), "macro_f1": ("label", "prediction"), "mcc": ("label", "prediction"),
    "balanced_accuracy": ("label", "prediction"), "per_class_f1": ("label", "prediction"),
    "confusion_matrix": ("label", "prediction"), "format_valid_rate": ("prediction",), "stop_rate": ("stopped",),
    "forced_choice_accuracy": ("label", "choice_logprobs"), "ece": ("label", "prediction", "confidence"),
    "auroc": ("label", "score"), "heldout_loss": ("loss",), "perplexity": ("loss",), "bits_per_byte": ("loss", "n_bytes"),
    "mae": ("label", "prediction"), "spearman": ("label", "prediction"), "within_1_accuracy": ("label", "prediction"),
    "exact_match": ("label", "prediction"), "token_f1": ("label", "prediction"),
    "numeric_answer_accuracy": ("label", "prediction"), "json_valid_rate": ("raw_generation",),
    "length_stats": ("raw_generation",), "repetition_rate": ("raw_generation",),
    "preference_accuracy": ("chosen_logp", "rejected_logp"), "hamming_loss": ("label", "prediction"),
    "subset_accuracy": ("label", "prediction"),
}
IMPLEMENTED = frozenset(REQUIRES)


def normalize_text(s: Any) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s)


def parse_number(s: Any) -> Optional[float]:
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    m = _NUM.findall(str(s))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def _classes(rows: Sequence[Dict[str, Any]], classes: Optional[Sequence[str]]) -> List[str]:
    return list(classes) if classes else sorted({str(r["label"]) for r in rows})


def _pairs(rows, classes):
    cs = set(classes)
    y = [str(r["label"]) for r in rows]
    p = [str(r["prediction"]).strip() if str(r["prediction"]).strip() in cs else INVALID for r in rows]
    return y, p


def confusion(y: Sequence[str], p: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(list(classes) + [INVALID])}
    m = np.zeros((len(classes), len(classes) + 1), dtype=int)
    for a, b in zip(y, p):
        if a in idx and idx[a] < len(classes):
            m[idx[a], idx.get(b, len(classes))] += 1
    return m


def mcc_from_confusion(m: np.ndarray) -> float:
    """Multiclass MCC (Gorodkin). ``m`` may carry an extra 'invalid' column, which counts as a predicted class."""
    c = m.astype(float)
    t = c.sum(axis=1)
    pk = c.sum(axis=0)
    n = c.sum()
    correct = np.trace(c[:, :c.shape[0]])
    cov_xy = correct * n - float((t[: len(pk)] * pk).sum()) if len(t) == len(pk) else correct * n - float((np.pad(t, (0, len(pk) - len(t))) * pk).sum())
    cov_xx = n * n - float((pk * pk).sum())
    cov_yy = n * n - float((t * t).sum())
    if cov_xx <= 0 or cov_yy <= 0:
        return 0.0
    return float(cov_xy / math.sqrt(cov_xx * cov_yy))


def _f1_per_class(m: np.ndarray) -> List[float]:
    out = []
    for i in range(m.shape[0]):
        tp = m[i, i]
        fn = m[i].sum() - tp
        fp = m[:, i].sum() - tp
        d = 2 * tp + fp + fn
        out.append(float(2 * tp / d) if d else 0.0)
    return out


def _ok(value: Any, prov: Optional[Provenance], **detail: Any) -> Result:
    return Result.ok(value, prov, metric_version=METRIC_VERSION, **detail)


def _ci(ci) -> Optional[List[float]]:
    return [float(ci[0]), float(ci[1])] if ci else None


def compute_metric(mid: str, rows: Sequence[Dict[str, Any]], *, classes: Optional[Sequence[str]] = None,
                   provenance: Optional[Provenance] = None, bootstrap_draws: int = 1000, seed: int = 0) -> Result:
    if mid not in IMPLEMENTED:
        return Result.not_run(f"metric {mid} is not implemented in this build")
    if not rows:
        return Result.not_run("no evaluation rows")
    missing = [k for k in REQUIRES[mid] if any(k not in r or r[k] is None for r in rows)]
    if missing:
        return Result.not_run(f"rows lack required field(s): {', '.join(missing)}")
    n = len(rows)
    prov = provenance
    if prov is not None:
        prov = Provenance(**{**prov.to_dict(), "n": n, "metric_version": METRIC_VERSION})
    fn = _DISPATCH[mid]
    try:
        return fn(rows, classes, prov, bootstrap_draws, seed)
    except Exception as exc:                                    # a metric bug must surface as an error, not a number
        return Result.error(f"{mid}: {type(exc).__name__}: {exc}")


def compute_metrics(ids: Sequence[str], rows, **kw: Any) -> Dict[str, Result]:
    return {m: compute_metric(m, rows, **kw) for m in ids}


# ------------------------------------------------------------------ classification family

def _accuracy(rows, classes, prov, draws, seed):
    cs = _classes(rows, classes)
    y, p = _pairs(rows, cs)
    k = sum(a == b for a, b in zip(y, p))
    base = Counter(y).most_common(1)[0][1] / len(y)
    return _ok(k / len(y), prov, n=len(y), ci_method="wilson", ci=_ci(wilson_interval(k, len(y))), majority_baseline=base,
               lift_over_majority=k / len(y) - base)


def _macro_f1(rows, classes, prov, draws, seed):
    cs = _classes(rows, classes)
    y, p = _pairs(rows, cs)
    def f(yt, yp):
        return float(np.mean(_f1_per_class(confusion(yt, yp, cs))))
    ci = bootstrap_ci(y, p, f, draws=draws, seed=seed)
    return _ok(f(y, p), prov, classes=cs, ci_method="bootstrap", ci=_ci(ci), invalid_rate=sum(b == INVALID for b in p) / len(p))


def _mcc(rows, classes, prov, draws, seed):
    cs = _classes(rows, classes)
    y, p = _pairs(rows, cs)
    f = lambda yt, yp: mcc_from_confusion(confusion(yt, yp, cs))
    return _ok(f(y, p), prov, ci_method="bootstrap", ci=_ci(bootstrap_ci(y, p, f, draws=draws, seed=seed)))


def _balanced(rows, classes, prov, draws, seed):
    cs = _classes(rows, classes)
    y, p = _pairs(rows, cs)
    m = confusion(y, p, cs)
    rec = [m[i, i] / m[i].sum() for i in range(len(cs)) if m[i].sum()]
    return _ok(float(np.mean(rec)), prov, per_class_recall=dict(zip([c for c, i in zip(cs, range(len(cs))) if m[i].sum()], map(float, rec))))


def _per_class_f1(rows, classes, prov, draws, seed):
    cs = _classes(rows, classes)
    y, p = _pairs(rows, cs)
    m = confusion(y, p, cs)
    support = {c: int(m[i].sum()) for i, c in enumerate(cs)}
    return _ok(dict(zip(cs, _f1_per_class(m))), prov, support=support, thin_classes=[c for c, s in support.items() if s < 30])


def _confusion(rows, classes, prov, draws, seed):
    cs = _classes(rows, classes)
    y, p = _pairs(rows, cs)
    return _ok(confusion(y, p, cs).tolist(), prov, columns=cs + [INVALID], rows=cs)


def _format_valid(rows, classes, prov, draws, seed):
    cs = set(classes) if classes else {str(r["label"]) for r in rows if "label" in r}
    ok = sum(1 for r in rows if (str(r["prediction"]).strip() in cs if cs else bool(str(r["prediction"]).strip())))
    return _ok(ok / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(ok, len(rows))), other_rate=1 - ok / len(rows))


def _stop_rate(rows, classes, prov, draws, seed):
    k = sum(bool(r["stopped"]) for r in rows)
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))))


def _forced_choice(rows, classes, prov, draws, seed):
    k = 0
    for r in rows:
        lp = r["choice_logprobs"]
        k += max(lp, key=lp.get) == str(r["label"])
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))))


def _ece(rows, classes, prov, draws, seed, bins: int = 15):
    conf = np.array([float(r["confidence"]) for r in rows])
    correct = np.array([str(r["prediction"]).strip() == str(r["label"]) for r in rows], dtype=float)
    # equal-mass bin edges from quantiles; equal confidences always share a bin (an argsort split would not)
    qs = np.unique(np.quantile(conf, np.linspace(0, 1, bins + 1)))
    idx = np.searchsorted(qs[1:-1], conf, side="right")
    edges = [np.where(idx == b)[0] for b in range(int(idx.max()) + 1)]
    e = sum(len(b) / len(rows) * abs(correct[b].mean() - conf[b].mean()) for b in edges if len(b))
    return _ok(float(e), prov, bins=len(edges), binning="equal-mass")


def _auroc(rows, classes, prov, draws, seed):
    pos = sorted({str(r["label"]) for r in rows})
    if len(pos) != 2:
        return Result.not_run("AUROC needs exactly two classes (or one-vs-rest labels)")
    y = np.array([str(r["label"]) == pos[1] for r in rows])
    s = np.array([float(r["score"]) for r in rows])
    if y.all() or (~y).all():
        return Result.not_run("only one class present")
    ranks = np.argsort(np.argsort(s)) + 1
    auc = (ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
    return _ok(float(auc), prov, positive_class=pos[1])


# ------------------------------------------------------------------ loss family

def _loss_values(rows):
    return [float(r["loss"]) for r in rows]


def _heldout_loss(rows, classes, prov, draws, seed):
    v = _loss_values(rows)
    ci = mean_ci(v)
    return _ok(float(np.mean(v)), prov, ci_method="normal", ci=[ci[1], ci[2]] if ci else None)


def _perplexity(rows, classes, prov, draws, seed):
    return _ok(float(math.exp(np.mean(_loss_values(rows)))), prov, note="tokenizer-dependent; use bits_per_byte across tokenizers")


def _bpb(rows, classes, prov, draws, seed):
    tokens = [float(r.get("n_tokens", 1)) for r in rows]
    total_nats = sum(float(r["loss"]) * t for r, t in zip(rows, tokens))
    total_bytes = sum(float(r["n_bytes"]) for r in rows)
    return _ok(total_nats / (math.log(2) * total_bytes), prov)


# ------------------------------------------------------------------ scores, spans, structure

def _numeric_pairs(rows):
    a = [parse_number(r["label"]) for r in rows]
    b = [parse_number(r["prediction"]) for r in rows]
    return a, b


def _mae(rows, classes, prov, draws, seed):
    a, b = _numeric_pairs(rows)
    valid = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not valid:
        return Result.not_run("no numeric predictions to score")
    err = [abs(x - y) for x, y in valid]
    ci = mean_ci(err)
    return _ok(float(np.mean(err)), prov, n_valid=len(valid), unparsed=len(rows) - len(valid), ci=[ci[1], ci[2]] if ci else None)


def _spearman(rows, classes, prov, draws, seed):
    a, b = _numeric_pairs(rows)
    valid = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    rho = spearman([x for x, _ in valid], [y for _, y in valid]) if len(valid) > 2 else None
    return _ok(rho, prov, n_valid=len(valid)) if rho is not None else Result.not_run("too few numeric pairs for Spearman")


def _within1(rows, classes, prov, draws, seed):
    a, b = _numeric_pairs(rows)
    k = sum(1 for x, y in zip(a, b) if x is not None and y is not None and abs(x - y) <= 1)
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))))


def _exact_match(rows, classes, prov, draws, seed):
    k = sum(normalize_text(r["label"]) == normalize_text(r["prediction"]) for r in rows)
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))), normalization="lowercase, strip punctuation, collapse whitespace")


def _token_f1(rows, classes, prov, draws, seed):
    def f1(g, p):
        gt, pt = normalize_text(g).split(), normalize_text(p).split()
        common = sum((Counter(gt) & Counter(pt)).values())
        if not gt or not pt:
            return float(gt == pt)
        if common == 0:
            return 0.0
        pr, rc = common / len(pt), common / len(gt)
        return 2 * pr * rc / (pr + rc)
    vals = [f1(r["label"], r["prediction"]) for r in rows]
    ci = mean_ci(vals)
    return _ok(float(np.mean(vals)), prov, ci_method="normal", ci=[ci[1], ci[2]] if ci else None)


def _numeric_acc(rows, classes, prov, draws, seed, tol: float = 1e-6):
    k = 0
    for r in rows:
        a, b = parse_number(r["label"]), parse_number(r["prediction"])
        k += a is not None and b is not None and abs(a - b) <= tol
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))), tolerance=tol)


def _json_valid(rows, classes, prov, draws, seed):
    def ok(s):
        try:
            json.loads(str(s).strip())
            return True
        except ValueError:
            return False
    k = sum(ok(r["raw_generation"]) for r in rows)
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))))


def _length_stats(rows, classes, prov, draws, seed):
    lens = np.array([len(str(r["raw_generation"]).split()) for r in rows], dtype=float)
    return _ok({"mean": float(lens.mean()), "p50": float(np.percentile(lens, 50)), "p95": float(np.percentile(lens, 95)), "empty_share": float((lens == 0).mean())}, prov, unit="words")


def _repetition(rows, classes, prov, draws, seed):
    rates = []
    for r in rows:
        toks = str(r["raw_generation"]).split()
        grams = list(zip(toks, toks[1:]))
        rates.append(1 - len(set(grams)) / len(grams) if grams else 0.0)
    ci = mean_ci(rates)
    return _ok(float(np.mean(rates)), prov, definition="1 - distinct bigrams / bigrams", ci=[ci[1], ci[2]] if ci else None)


def _pref_acc(rows, classes, prov, draws, seed):
    k = sum(float(r["chosen_logp"]) > float(r["rejected_logp"]) for r in rows)
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))))


def _sets(rows):
    return [(set(map(str, r["label"])), set(map(str, r["prediction"]))) for r in rows]


def _hamming(rows, classes, prov, draws, seed):
    universe = set(classes) if classes else set().union(*[a | b for a, b in _sets(rows)])
    wrong = sum(len((a ^ b) & universe) for a, b in _sets(rows))
    return _ok(wrong / (len(rows) * max(len(universe), 1)), prov)


def _subset(rows, classes, prov, draws, seed):
    k = sum(a == b for a, b in _sets(rows))
    return _ok(k / len(rows), prov, ci_method="wilson", ci=_ci(wilson_interval(k, len(rows))))


_DISPATCH: Dict[str, Callable] = {
    "accuracy": _accuracy, "macro_f1": _macro_f1, "mcc": _mcc, "balanced_accuracy": _balanced, "per_class_f1": _per_class_f1,
    "confusion_matrix": _confusion, "format_valid_rate": _format_valid, "stop_rate": _stop_rate, "forced_choice_accuracy": _forced_choice,
    "ece": _ece, "auroc": _auroc, "heldout_loss": _heldout_loss, "perplexity": _perplexity, "bits_per_byte": _bpb, "mae": _mae,
    "spearman": _spearman, "within_1_accuracy": _within1, "exact_match": _exact_match, "token_f1": _token_f1,
    "numeric_answer_accuracy": _numeric_acc, "json_valid_rate": _json_valid, "length_stats": _length_stats,
    "repetition_rate": _repetition, "preference_accuracy": _pref_acc, "hamming_loss": _hamming, "subset_accuracy": _subset,
}


# second batch (text overlap, structured output, code, stream, suite, system, judge aggregates)
from infinitune.eval._metrics_extra import EXTRA_DISPATCH, EXTRA_REQUIRES  # noqa: E402

REQUIRES.update(EXTRA_REQUIRES)
_DISPATCH.update(EXTRA_DISPATCH)
IMPLEMENTED = frozenset(REQUIRES)
