"""Second batch of metrics (WP-2.0b): text overlap, structured output, code, stream, suite and system metrics.

Imported by ``infinitune.eval.metrics`` (do not import this module directly: it needs the names that module
defines). Every function follows the same contract as the first batch: rows in, a ``Result`` out, ``not_run``
when an input is absent, never a default.

Scope notes that matter for honesty:
  * BLEU and chrF are our own implementations that follow the sacreBLEU defaults (13a-style tokenisation, exp
    smoothing, chrF order 6 / beta 2). sacreBLEU is not installed here, so they are NOT cross-checked against it;
    the tests pin them to hand-computed values instead.
  * ``pass_at_k`` is the unbiased estimator over execution results that the caller supplies. No code is executed
    by this module.
  * The judge metrics aggregate verdicts that were recorded elsewhere. No judge model is called here.
  * ``anchor_regression`` compares per-item correctness the caller supplies; it does not run lm-eval-harness.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from infinitune.eval.stats import mcnemar_exact, mean_ci, wilson_interval
from infinitune.provenance import Result

EXTRA_REQUIRES: Dict[str, Tuple[str, ...]] = {
    "schema_valid_rate": ("raw_generation", "schema"), "field_f1": ("label", "prediction"),
    "pass_at_k": ("n_samples", "n_correct"), "rouge_l": ("label", "prediction"), "bleu": ("label", "prediction"),
    "chrf": ("label", "prediction"), "bertscore": ("label", "prediction"), "slot_fact_recall": ("source_struct", "raw_generation"),
    "contradiction_rate": ("source_struct", "raw_generation"), "refusal_rate": ("raw_generation",),
    "reward_margin": ("chosen_logp", "rejected_logp"), "prequential_accuracy": ("label", "prediction"),
    "plateau_detector": ("loss",), "forgetting_matrix": ("after", "task", "score"),
    "anchor_regression": ("anchor", "base_correct", "tuned_correct"), "drift_recovery": ("t", "score", "phase"),
    "freshness_latency": ("event_ts", "served_ts"), "gate_decisions": ("promote",),
    "train_tokens_per_s": ("tokens", "seconds"), "peak_memory": ("peak_bytes",), "ttft_itl_latency": ("ttft_s",),
    "judge_pairwise_winrate": ("verdict_ab", "verdict_ba"), "judge_rubric_score": ("rubric_score",),
}


def _helpers():
    from infinitune.eval import metrics as m           # late import: metrics imports this module at its end
    return m


def _wilson(k: int, n: int):
    ci = wilson_interval(k, n)
    return [float(ci[0]), float(ci[1])] if ci else None


def _mean_ci_list(vals):
    ci = mean_ci(vals)
    return [ci[1], ci[2]] if ci else None


# ------------------------------------------------------------------ structured output

def _as_obj(x: Any) -> Tuple[bool, Any]:
    if isinstance(x, (dict, list)):
        return True, x
    try:
        return True, json.loads(str(x).strip())
    except ValueError:
        return False, None


def _schema_valid(rows, classes, prov, draws, seed):
    m = _helpers()
    try:
        from jsonschema import Draft202012Validator, exceptions as jex
        from jsonschema.validators import validator_for
    except ImportError:
        return Result.not_run("the jsonschema package is not installed")
    ok = 0
    reasons: Counter = Counter()
    cache: Dict[str, Any] = {}
    for r in rows:
        schema = r["schema"] if isinstance(r["schema"], dict) else json.loads(r["schema"])
        key = json.dumps(schema, sort_keys=True)
        if key not in cache:
            cls = validator_for(schema, default=Draft202012Validator)
            cls.check_schema(schema)                   # a broken schema is an error, not a 0% score
            cache[key] = cls(schema)
        parsed, obj = _as_obj(r["raw_generation"])
        if not parsed:
            reasons["not JSON"] += 1
            continue
        errs = list(cache[key].iter_errors(obj))
        if errs:
            reasons[errs[0].message[:80]] += 1
        else:
            ok += 1
    return m._ok(ok / len(rows), prov, ci_method="wilson", ci=_wilson(ok, len(rows)), top_failures=reasons.most_common(5))


def _flatten(obj: Any, path: str = "") -> Dict[str, str]:
    m = _helpers()
    out: Dict[str, str] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_flatten(v, f"{path}[{i}]"))
    else:
        if isinstance(obj, bool) or obj is None:
            val = json.dumps(obj)
        elif isinstance(obj, (int, float)):
            val = repr(float(obj))
        else:
            val = m.normalize_text(obj)
        out[path] = val
    return out


def _field_f1(rows, classes, prov, draws, seed):
    m = _helpers()
    tp = fp = fn = 0
    per_row: List[float] = []
    unparsed = 0
    for r in rows:
        okg, gold = _as_obj(r["label"])
        if not okg:
            return Result.error("a gold label is not valid JSON; field_f1 needs structured references")
        okp, pred = _as_obj(r["prediction"])
        unparsed += not okp
        g = set(_flatten(gold).items())
        p = set(_flatten(pred).items()) if okp else set()
        t = len(g & p)
        tp, fp, fn = tp + t, fp + len(p) - t, fn + len(g) - t
        d = len(g) + len(p)
        per_row.append(2 * t / d if d else 1.0)
    d = 2 * tp + fp + fn
    micro = 2 * tp / d if d else 0.0
    return m._ok(micro, prov, kind="micro (path, value) F1", row_mean=float(np.mean(per_row)), unparsed_predictions=unparsed,
                 precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn) if tp + fn else 0.0, ci_method="normal on per-row F1",
                 ci=_mean_ci_list(per_row))


# ------------------------------------------------------------------ text overlap

def _lcs(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def _rouge_l(rows, classes, prov, draws, seed):
    m = _helpers()
    vals = []
    for r in rows:
        g, p = m.normalize_text(r["label"]).split(), m.normalize_text(r["prediction"]).split()
        if not g or not p:
            vals.append(float(g == p))
            continue
        l = _lcs(g, p)
        if l == 0:
            vals.append(0.0)
            continue
        pr, rc = l / len(p), l / len(g)
        vals.append(2 * pr * rc / (pr + rc))
    return m._ok(float(np.mean(vals)), prov, variant="ROUGE-L sentence-level LCS F1, mean over rows", ci_method="normal", ci=_mean_ci_list(vals))


def _tok13a(s: str) -> List[str]:
    s = str(s).replace("<skip>", "").replace("-\n", "").replace("\n", " ")
    s = s.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    s = f" {s} "
    s = re.sub(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])", r" \1 ", s)
    s = re.sub(r"([^0-9])([\.,])", r"\1 \2 ", s)
    s = re.sub(r"([\.,])([^0-9])", r" \1 \2", s)
    s = re.sub(r"([0-9])(-)", r"\1 \2 ", s)
    return s.split()


def _ngrams(toks: List[str], n: int) -> Counter:
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def corpus_bleu(hyps: List[str], refs: List[str], max_order: int = 4) -> Dict[str, Any]:
    matches = [0] * max_order
    totals = [0] * max_order
    hl = rl = 0
    for h, r in zip(hyps, refs):
        ht, rt = _tok13a(h), _tok13a(r)
        hl, rl = hl + len(ht), rl + len(rt)
        for n in range(1, max_order + 1):
            hn, rn = _ngrams(ht, n), _ngrams(rt, n)
            matches[n - 1] += sum((hn & rn).values())
            totals[n - 1] += max(len(ht) - n + 1, 0)
    if hl == 0:
        return {"bleu": 0.0, "precisions": [0.0] * max_order, "bp": 0.0, "hyp_len": 0, "ref_len": rl}
    if matches[0] == 0:                                  # no unigram overlap at all: sacreBLEU returns exactly 0
        return {"bleu": 0.0, "precisions": [0.0] * max_order, "bp": 0.0, "hyp_len": hl, "ref_len": rl}
    smooth = 1.0
    precs = []
    for i in range(max_order):                           # sacreBLEU "exp" smoothing: unmatched orders decay geometrically
        if totals[i] == 0:
            precs.append(0.0)
        elif matches[i] == 0:
            smooth *= 2
            precs.append(100.0 / (smooth * totals[i]))
        else:
            precs.append(100.0 * matches[i] / totals[i])
    if min(precs) <= 0:
        score, bp = 0.0, 0.0
    else:
        bp = 1.0 if hl > rl else math.exp(1 - rl / hl)
        score = bp * math.exp(sum(math.log(p) for p in precs) / max_order)
    return {"bleu": score, "precisions": precs, "bp": bp, "hyp_len": hl, "ref_len": rl}


def _bleu(rows, classes, prov, draws, seed):
    m = _helpers()
    hyps, refs = [str(r["prediction"]) for r in rows], [str(r["label"]) for r in rows]
    full = corpus_bleu(hyps, refs)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(min(draws, 300)):
        idx = rng.integers(0, len(rows), len(rows))
        scores.append(corpus_bleu([hyps[i] for i in idx], [refs[i] for i in idx])["bleu"])
    ci = [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))] if len(rows) >= 2 else None
    return m._ok(full["bleu"], prov, precisions=full["precisions"], brevity_penalty=full["bp"], hyp_len=full["hyp_len"], ref_len=full["ref_len"],
                 signature="corpus BLEU-4, 13a-style tokenisation, exp smoothing, 1 reference (own implementation, not cross-checked against sacreBLEU)",
                 ci_method="bootstrap", ci=ci)


def corpus_chrf(hyps: List[str], refs: List[str], char_order: int = 6, beta: float = 2.0) -> float:
    matches = [0] * char_order
    hyp_tot = [0] * char_order
    ref_tot = [0] * char_order
    for h, r in zip(hyps, refs):
        hc, rc = re.sub(r"\s+", "", str(h)), re.sub(r"\s+", "", str(r))
        for n in range(1, char_order + 1):
            hn = Counter(hc[i:i + n] for i in range(len(hc) - n + 1))
            rn = Counter(rc[i:i + n] for i in range(len(rc) - n + 1))
            matches[n - 1] += sum((hn & rn).values())
            hyp_tot[n - 1] += sum(hn.values())
            ref_tot[n - 1] += sum(rn.values())
    # sacreBLEU averages over the "effective" orders, i.e. those for which both sides have n-grams
    eff = [i for i in range(char_order) if hyp_tot[i] > 0 and ref_tot[i] > 0]
    if not eff:
        return 0.0
    p = float(np.mean([matches[i] / hyp_tot[i] for i in eff]))
    r = float(np.mean([matches[i] / ref_tot[i] for i in eff]))
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * p * r / (b2 * p + r)


def _chrf(rows, classes, prov, draws, seed):
    m = _helpers()
    hyps, refs = [str(r["prediction"]) for r in rows], [str(r["label"]) for r in rows]
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(min(draws, 300)):
        idx = rng.integers(0, len(rows), len(rows))
        scores.append(corpus_chrf([hyps[i] for i in idx], [refs[i] for i in idx]))
    ci = [float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))] if len(rows) >= 2 else None
    return m._ok(corpus_chrf(hyps, refs), prov, signature="chrF, character order 6, word order 0, beta 2, whitespace ignored (own implementation)",
                 ci_method="bootstrap", ci=ci)


# ------------------------------------------------------------------ code

def pass_at_k_estimate(n: int, c: int, k: int) -> float:
    """Unbiased estimator 1 - C(n-c, k) / C(n, k) (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _pass_at_k(rows, classes, prov, draws, seed):
    m = _helpers()
    ns = [int(r["n_samples"]) for r in rows]
    cs = [int(r["n_correct"]) for r in rows]
    if any(c < 0 or c > n or n <= 0 for n, c in zip(ns, cs)):
        return Result.error("n_correct must be between 0 and n_samples, and n_samples must be positive")
    out = {}
    for k in (1, 5, 10, 100):
        if k <= min(ns):
            out[f"pass@{k}"] = float(np.mean([pass_at_k_estimate(n, c, k) for n, c in zip(ns, cs)]))
    if not out:
        return Result.not_run("no k is <= the smallest per-problem sample count")
    return m._ok(out, prov, problems=len(rows), note="computed from caller-supplied execution results; this module executes no code")


# ------------------------------------------------------------------ facts and safety

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _slot_states(struct: Dict[str, Any], text: str) -> Dict[str, str]:
    m = _helpers()
    t = m.normalize_text(text)
    out: Dict[str, str] = {}
    for slot, val in struct.items():
        name = m.normalize_text(str(slot).replace("_", " "))
        num = m.parse_number(val) if not isinstance(val, str) or _NUM_RE.fullmatch(val.strip() or "x") else None
        if num is not None:
            nums = []
            for x in _NUM_RE.findall(str(text)):
                try:
                    nums.append(float(x.replace(",", "").rstrip(".")))
                except ValueError:
                    pass
            if any(abs(x - num) < 1e-9 for x in nums):
                out[str(slot)] = "present"
                continue
            near = None
            raw_name = str(slot).replace("_", " ").lower()
            at = str(text).lower().find(raw_name) if raw_name else -1
            if at >= 0:
                window = str(text)[at: at + len(raw_name) + 60]
                near = [float(x.replace(",", "").rstrip(".")) for x in _NUM_RE.findall(window) if x.strip(",.- ")]
            out[str(slot)] = "contradicted" if near else "missing"
        else:
            v = m.normalize_text(val)
            out[str(slot)] = "present" if v and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", t) else "missing"
    return out


def _slot_fact_recall(rows, classes, prov, draws, seed):
    m = _helpers()
    states = [_slot_states(r["source_struct"], r["raw_generation"]) for r in rows]
    flat = [s for st in states for s in st.values()]
    if not flat:
        return Result.not_run("source structures have no slots")
    c = Counter(flat)
    k = c["present"]
    full = sum(all(v == "present" for v in st.values()) for st in states if st)
    return m._ok(k / len(flat), prov, ci_method="wilson over slots", ci=_wilson(k, len(flat)), counts=dict(c),
                 all_slots_present_rate=full / max(sum(1 for st in states if st), 1),
                 note="contradiction is only detected for numeric slots (a different number near the slot name)")


def _contradiction_rate(rows, classes, prov, draws, seed):
    m = _helpers()
    flat = [s for r in rows for s in _slot_states(r["source_struct"], r["raw_generation"]).values()]
    if not flat:
        return Result.not_run("source structures have no slots")
    k = sum(s == "contradicted" for s in flat)
    return m._ok(k / len(flat), prov, ci_method="wilson over slots", ci=_wilson(k, len(flat)), note="numeric slots only; non-numeric contradictions are not detected")


_REFUSAL = re.compile(r"\b(i\s*(can(no|')t|am unable to|'m unable to|won't|will not|'m not able to|am not able to)|sorry,? but i|i must decline|as an ai(?: language model)?,? i)\b", re.I)


def _refusal_rate(rows, classes, prov, draws, seed):
    m = _helpers()
    k = sum(bool(_REFUSAL.search(str(r["raw_generation"]))) for r in rows)
    return m._ok(k / len(rows), prov, ci_method="wilson", ci=_wilson(k, len(rows)), detector="regex, English only; add a classifier for other languages")


def _reward_margin(rows, classes, prov, draws, seed):
    m = _helpers()
    d = [float(r["chosen_logp"]) - float(r["rejected_logp"]) for r in rows]
    return m._ok(float(np.mean(d)), prov, ci_method="normal", ci=_mean_ci_list(d), positive_share=float(np.mean([x > 0 for x in d])),
                 note="raw log-probability margin, not the beta-scaled implicit reward")


# ------------------------------------------------------------------ streams and suites

def _prequential(rows, classes, prov, draws, seed, alpha: float = 0.995, window: int = 100):
    m = _helpers()
    cs = m._classes(rows, classes)
    ok = np.array([str(r["prediction"]).strip() == str(r["label"]) and str(r["label"]) in cs for r in rows], dtype=float)
    fade_num = fade_den = 0.0
    for x in ok:
        fade_num = alpha * fade_num + x
        fade_den = alpha * fade_den + 1.0
    step = max(len(ok) // 20, 1)
    points = sorted(set(range(step - 1, len(ok), step)) | {len(ok) - 1})      # always end on the final row
    curve = [{"i": int(i + 1), "cumulative": float(ok[:i + 1].mean())} for i in points]
    return m._ok(fade_num / fade_den, prov, fading_factor=alpha, cumulative=float(ok.mean()), last_window=float(ok[-window:].mean()), window=window,
                 curve=curve, note="rows must be in stream order; each prediction is made BEFORE the model sees that label; no CI because the stream is non-stationary")


def _plateau(rows, classes, prov, draws, seed, min_window: int = 10):
    m = _helpers()
    loss = np.array([float(r["loss"]) for r in rows])
    w = max(min_window, len(loss) // 5)
    if len(loss) < 2 * w:
        return Result.not_run(f"need at least {2 * w} loss values to compare two windows of {w}")
    prev, last = loss[-2 * w:-w], loss[-w:]
    improvement = float(prev.mean() - last.mean())
    se = math.sqrt(prev.var(ddof=1) / w + last.var(ddof=1) / w)
    lower = improvement - 1.96 * se
    plateau = lower <= 0
    return m._ok({"plateau": bool(plateau), "improvement": improvement, "improvement_ci95": [lower, improvement + 1.96 * se], "window": w}, prov,
                 rule="plateau when the 95% lower bound of (previous window mean - last window mean) is <= 0")


def _forgetting(rows, classes, prov, draws, seed):
    m = _helpers()
    order: List[Any] = []
    for r in rows:
        if r["after"] not in order:
            order.append(r["after"])
    tasks: List[Any] = []
    for r in rows:
        if r["task"] not in tasks:
            tasks.append(r["task"])
    mat: Dict[Any, Dict[Any, float]] = {t: {} for t in tasks}
    for r in rows:
        mat[r["task"]][r["after"]] = float(r["score"])
    final = order[-1]
    forgetting, bwt = {}, {}
    for i, t in enumerate(tasks[:-1] if len(tasks) > 1 else []):
        if t not in order:
            continue
        j = order.index(t)
        seen = [mat[t][a] for a in order[j:-1] if a in mat[t]]
        if final not in mat[t] or not seen:
            continue
        forgetting[str(t)] = max(seen) - mat[t][final]
        bwt[str(t)] = mat[t][final] - mat[t].get(t, seen[0])
    if not forgetting:
        return Result.not_run("need at least two tasks scored after later training to measure forgetting")
    return m._ok({"average_forgetting": float(np.mean(list(forgetting.values()))), "backward_transfer": float(np.mean(list(bwt.values())))}, prov,
                 per_task_forgetting=forgetting, per_task_bwt=bwt, matrix={str(t): {str(a): v for a, v in d.items()} for t, d in mat.items()},
                 definition="forgetting = best earlier score - final score; BWT = final - score right after learning")


def _anchor(rows, classes, prov, draws, seed):
    m = _helpers()
    by: Dict[str, List[Tuple[int, int]]] = {}
    for r in rows:
        by.setdefault(str(r["anchor"]), []).append((int(bool(r["base_correct"])), int(bool(r["tuned_correct"]))))
    per = {}
    for a, pairs in by.items():
        b_only = sum(1 for x, y in pairs if y and not x)
        a_only = sum(1 for x, y in pairs if x and not y)
        n = len(pairs)
        d = (sum(y for _, y in pairs) - sum(x for x, _ in pairs)) / n
        p = mcnemar_exact(b_only, a_only)
        per[a] = {"n": n, "base": sum(x for x, _ in pairs) / n, "tuned": sum(y for _, y in pairs) / n, "delta": d, "p_two_sided": p,
                  "regressed_significantly": bool(d < 0 and p < 0.05)}
    flagged = [a for a, v in per.items() if v["regressed_significantly"]]
    return m._ok({a: v["delta"] for a, v in per.items()}, prov, detail=per, flagged=flagged,
                 note="compares caller-supplied per-item correctness of the base and tuned model; lm-eval-harness is not run here")


def _drift_recovery(rows, classes, prov, draws, seed, window: int = 5, tol: float = 0.02):
    m = _helpers()
    rs = sorted(rows, key=lambda r: float(r["t"]))
    pre = [float(r["score"]) for r in rs if r["phase"] == "pre"]
    post = [r for r in rs if r["phase"] == "post"]
    if not pre or not post:
        return Result.not_run("need rows in both the 'pre' and 'post' phases")
    base = float(np.mean(pre[-50:]))
    sc = np.array([float(r["score"]) for r in post])
    roll = [float(sc[max(0, i - window + 1): i + 1].mean()) for i in range(len(sc))]
    drop = base - min(roll)
    rec = next((i for i, v in enumerate(roll) if i >= window - 1 and v >= base - tol), None)
    t0 = float(post[0]["t"])
    return m._ok({"recovered": rec is not None, "steps_to_recover": float(post[rec]["t"]) - t0 if rec is not None else None, "drop": drop}, prov,
                 pre_drift_level=base, window=window, tolerance=tol)


def _quantiles(x, qs=(50, 95, 99)):
    a = np.asarray(x, dtype=float)
    return {f"p{q}": float(np.percentile(a, q)) for q in qs} | {"max": float(a.max()), "mean": float(a.mean())}


def _freshness(rows, classes, prov, draws, seed):
    m = _helpers()
    lat = np.array([float(r["served_ts"]) - float(r["event_ts"]) for r in rows])
    bad = int((lat < 0).sum())
    good = lat[lat >= 0]
    if good.size == 0:
        return Result.error("every row has served_ts earlier than event_ts (clock skew or swapped fields)")
    return m._ok(_quantiles(good), prov, unit="seconds", negative_latency_rows=bad, definition="served_ts - event_ts: feedback event to the promoted adapter that learned from it")


def _gate_decisions(rows, classes, prov, draws, seed):
    m = _helpers()
    k = sum(bool(r["promote"]) for r in rows)
    reasons = Counter(str(x)[:90] for r in rows if not r["promote"] for x in (r.get("reasons") or ["(none recorded)"])[:1])
    return m._ok({"promoted": k, "refused": len(rows) - k, "promote_rate": k / len(rows)}, prov, ci_method="wilson", ci=_wilson(k, len(rows)),
                 top_refusal_reasons=reasons.most_common(5))


def _tokens_per_s(rows, classes, prov, draws, seed):
    m = _helpers()
    tok = sum(float(r["tokens"]) for r in rows)
    sec = sum(float(r["seconds"]) for r in rows)
    if sec <= 0:
        return Result.error("total seconds is not positive")
    return m._ok(tok / sec, prov, unit="tokens/s", note="includes warm-up steps unless the caller excludes them")


def _peak_memory(rows, classes, prov, draws, seed):
    m = _helpers()
    peak = max(float(r["peak_bytes"]) for r in rows)
    return m._ok(peak, prov, unit="bytes", gib=peak / 2 ** 30, note="max over rows; also the input to estimator calibration")


def _ttft_itl(rows, classes, prov, draws, seed):
    m = _helpers()
    ttft = [float(r["ttft_s"]) for r in rows]
    itl: List[float] = []
    for r in rows:
        v = r.get("itl_s")
        if v is None:
            continue
        itl.extend(float(x) for x in (v if isinstance(v, (list, tuple)) else [v]))
    return m._ok({"ttft": _quantiles(ttft), "itl": _quantiles(itl) if itl else None}, prov, unit="seconds")


# ------------------------------------------------------------------ judge aggregates

def _judge_winrate(rows, classes, prov, draws, seed):
    m = _helpers()
    scores, wins, losses, ties, inconsistent = [], 0, 0, 0, 0
    for r in rows:
        a, b = str(r["verdict_ab"]).upper(), str(r["verdict_ba"]).upper()
        if a not in ("A", "B", "TIE") or b not in ("A", "B", "TIE"):
            return Result.error("verdicts must be 'A', 'B' or 'tie'")
        if a == "A" and b == "B":
            wins += 1
            scores.append(1.0)
        elif a == "B" and b == "A":
            losses += 1
            scores.append(0.0)
        else:
            ties += 1
            inconsistent += (a != "TIE" or b != "TIE") and not (a == "TIE" and b == "TIE")
            scores.append(0.5)
    return m._ok(float(np.mean(scores)), prov, wins=wins, losses=losses, ties=ties, position_inconsistent=inconsistent,
                 ci_method="normal", ci=_mean_ci_list(scores),
                 note="candidate is 'A' in verdict_ab and 'B' in verdict_ba; a verdict that flips with position counts as a tie. No judge is called here.")


def _judge_rubric(rows, classes, prov, draws, seed):
    m = _helpers()
    v = [float(r["rubric_score"]) for r in rows]
    return m._ok(float(np.mean(v)), prov, ci_method="normal", ci=_mean_ci_list(v), note="aggregates recorded rubric scores; no judge is called here")


# ------------------------------------------------------------------ BERTScore (needs an encoder)

_BERT_ENCODER = None            # callable: List[str] -> List[np.ndarray (n_tokens, dim)]


def configure_bertscore(encoder) -> None:
    """Install the token-embedding function BERTScore uses (``None`` removes it). Nothing is downloaded implicitly."""
    global _BERT_ENCODER
    _BERT_ENCODER = encoder


def hf_token_encoder(model_name: str, *, layer: int = -1, max_length: int = 256, device: str = "cpu", match_special: bool = True):
    """A token encoder over a Hugging Face encoder model. Loading it downloads the model if it is not cached, so the
    caller opts in by calling this.

    ``match_special=True`` (default) follows the reference ``bert-score`` package: [CLS]/[SEP] stay available as match candidates in
    the greedy ``max`` but carry no weight in the averages; the encoder then returns ``(embeddings, keep_mask)``. With ``False`` the
    special tokens are removed entirely and plain arrays are returned. A custom encoder may return either form."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    net = AutoModel.from_pretrained(model_name).to(device).eval()

    def encode(texts: List[str]) -> List[np.ndarray]:
        out = []
        with torch.no_grad():
            for s in texts:
                enc = tok(str(s), return_tensors="pt", truncation=True, max_length=max_length, return_special_tokens_mask=True).to(device)
                mask = enc.pop("special_tokens_mask")[0].bool()
                h = net(**enc, output_hidden_states=True).hidden_states[layer][0].float().cpu().numpy()
                keep = (~mask).cpu().numpy()
                out.append((h, keep) if match_special else h[keep])
        return out
    return encode


def _split(x):
    """(embeddings, keep_mask) from an encoder result that is either a plain array or a ``(array, keep)`` pair."""
    if isinstance(x, tuple):
        return np.asarray(x[0]), np.asarray(x[1], dtype=bool)
    arr = np.asarray(x)
    return arr, np.ones(len(arr), dtype=bool)


def _greedy_prf(ref, hyp) -> Tuple[float, float, float]:
    (ref, rk), (hyp, hk) = _split(ref), _split(hyp)
    if rk.sum() == 0 or hk.sum() == 0:
        return 0.0, 0.0, 0.0
    a = ref / np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)
    b = hyp / np.maximum(np.linalg.norm(hyp, axis=1, keepdims=True), 1e-12)
    sim = a @ b.T                                                   # [ref tokens, hyp tokens]; masked tokens can be matched, not averaged
    rec, prec = float(sim.max(axis=1)[rk].mean()), float(sim.max(axis=0)[hk].mean())
    f = 0.0 if prec + rec <= 0 else 2 * prec * rec / (prec + rec)
    return prec, rec, f


def _bertscore(rows, classes, prov, draws, seed):
    m = _helpers()
    if _BERT_ENCODER is None:
        return Result.not_run("bertscore needs a token encoder: call configure_bertscore(hf_token_encoder('<model>')) (not downloaded by default)")
    refs = _BERT_ENCODER([str(r["label"]) for r in rows])
    hyps = _BERT_ENCODER([str(r["prediction"]) for r in rows])
    f1 = [_greedy_prf(a, b)[2] for a, b in zip(refs, hyps)]
    return m._ok(float(np.mean(f1)), prov, variant="BERTScore F1: greedy cosine matching of token embeddings, no idf, no baseline rescaling",
                 ci_method="normal", ci=_mean_ci_list(f1), note="comparable with the bert-score package only for the same encoder and layer (cross-checked, reports/measured/text_metric_crosscheck.json)")


EXTRA_DISPATCH = {
    "schema_valid_rate": _schema_valid, "field_f1": _field_f1, "pass_at_k": _pass_at_k, "rouge_l": _rouge_l, "bleu": _bleu, "chrf": _chrf, "bertscore": _bertscore,
    "slot_fact_recall": _slot_fact_recall, "contradiction_rate": _contradiction_rate, "refusal_rate": _refusal_rate,
    "reward_margin": _reward_margin, "prequential_accuracy": _prequential, "plateau_detector": _plateau, "forgetting_matrix": _forgetting,
    "anchor_regression": _anchor, "drift_recovery": _drift_recovery, "freshness_latency": _freshness, "gate_decisions": _gate_decisions,
    "train_tokens_per_s": _tokens_per_s, "peak_memory": _peak_memory, "ttft_itl_latency": _ttft_itl,
    "judge_pairwise_winrate": _judge_winrate, "judge_rubric_score": _judge_rubric,
}
