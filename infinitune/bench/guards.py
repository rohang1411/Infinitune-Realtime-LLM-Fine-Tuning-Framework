"""Alarms that stop a bad measurement before it spends GPU time.

Why this exists: on 2026-12-05, 12-06 and 12-24 the untuned model's GSM8K answers were scored wrongly (5% instead of 36%), and on 2026-12-24 a run on the cleaned E2E corpus was compared with a
paper that used the original one. Every one of these had been visible in a file on disk, and some were written down as a warning. A warning did not stop anything, so an alarm here raises
``MeasurementStop``: the run ends, the reason is in the result file, and nothing after it is trained.

What is checked, in the order a run meets it:
  1. known answers   the scorers must give the right score on real, saved model outputs whose answers were read by hand, and on the example files of the official E2E scorer (no GPU, under a second);
  2. data            every dataset must have the published number of rows, and the evaluation rows must have the recorded hash;
  3. baselines first the untuned model is scored BEFORE anything is trained. Its outputs go through a second scorer that shares no code with the first, through plausibility limits, and through a
                     comparison with a published score of the same model where one exists;
  4. samples         real outputs with their scores are written to SAMPLES.md, for a person to read before the long runs (``infinitune.runall`` waits for that);
  5. tuned model     the same checks after training, plus a limit on how large a gain may be before somebody has to read the outputs.

The limits were chosen on 2026-12-24 with the saved outputs of all earlier runs in view (docs/ImplementationPlan/11_Measurement_Guards.md lists the measured values on both sides of each limit).
They decide whether a number may be used at all; they are not pass rules of any test.

An alarm that turns out to be right about the numbers and wrong about the cause can be accepted by hand, with a reason: ``INFINITUNE_ACCEPT_ALARMS='{"<code>": "<why>"}'``. The reason is written into the result
and its report.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

GUARDS_VERSION = 1
MARK = "ALARM"
STATUS_ALARM = "alarm"           # a result file with this status holds outputs to look at, never a result
ACCEPT_ENV = "INFINITUNE_ACCEPT_ALARMS"
SAMPLES = "SAMPLES.md"
KNOWN = Path(__file__).with_name("known_answers")


@dataclass
class Alarm:
    code: str                       # stable name, for example "gsm8k/base/two_scorers"
    text: str                       # what was measured, and why that cannot be used

    def __str__(self) -> str:
        return f"{MARK} [{self.code}] {self.text}"


class MeasurementStop(RuntimeError):
    """The measurement is not trustworthy. Not an error of the machine: trying again gives the same."""

    def __init__(self, alarms: Sequence[Alarm]) -> None:
        self.alarms = list(alarms)
        super().__init__(" | ".join(map(str, self.alarms)))


def accepted() -> Dict[str, str]:
    """Alarm codes a person has accepted, each with the reason. An entry without a reason is not accepted."""
    raw = os.environ.get(ACCEPT_ENV) or "{}"
    try:
        d = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{ACCEPT_ENV} is not JSON: {exc}") from exc
    return {str(k): str(v).strip() for k, v in d.items() if str(v).strip()}


def stop_on(alarms: Sequence[Alarm], record: Optional[Dict[str, Any]] = None) -> None:
    """Raise unless every alarm was accepted by hand. ``record`` (the result's ``guards`` part) keeps all of them, accepted or not."""
    ok = accepted()
    if record is not None:
        for a in alarms:
            record.setdefault("alarms", []).append({**asdict(a), **({"accepted_because": ok[a.code]} if a.code in ok else {})})
    left = [a for a in alarms if a.code not in ok]
    if left:
        raise MeasurementStop(left)


def is_alarm(reason: Any) -> bool:
    return f"{MARK} [" in str(reason or "")


# ------------------------------------------------------------------ data

# Published sizes. A split that is missing here is refused: nobody has written down what it should be.
DATASET_ROWS: Dict[Tuple[str, str], int] = {
    ("stanfordnlp/imdb", "train"): 25000, ("stanfordnlp/imdb", "test"): 25000, ("imdb", "train"): 25000, ("imdb", "test"): 25000,
    ("fancyzhx/yelp_polarity", "train"): 560000, ("fancyzhx/yelp_polarity", "test"): 38000, ("yelp_polarity", "train"): 560000, ("yelp_polarity", "test"): 38000,
    ("openai/gsm8k", "train"): 7473, ("openai/gsm8k", "test"): 1319, ("gsm8k", "train"): 7473, ("gsm8k", "test"): 1319,
    ("tatsu-lab/alpaca", "train"): 52002,
    ("GEM/e2e_nlg (cleaned)", "train"): 33525, ("GEM/e2e_nlg (cleaned)", "validation"): 1484, ("GEM/e2e_nlg (cleaned)", "test"): 1847,
    ("E2E original", "train"): 42061, ("E2E original", "validation"): 4672, ("E2E original", "test"): 4693,
}

# Hashes of the exact evaluation rows of every earlier run (reports/ledger). For GSM8K they were also reproduced on 2026-12-24 from the authors' own files (github.com/openai/grade-school-math).
# Key: (task, evaluation split, number of rows, evaluation seed).
EVAL_ROWS_SHA: Dict[Tuple[str, str, int, int], str] = {
    ("gsm8k", "validation", 300, 42): "990e73856382fcf0", ("gsm8k", "validation", 200, 42): "22031e6d9258de7e",
    ("imdb", "validation", 1000, 42): "6f8e10a81d1131b0", ("imdb", "validation", 40, 42): "bf481df0b9ae9118",
    ("e2e", "validation", 400, 42): "146c14e07db1f567",
    ("e2e", "original:test", 630, 42): "5885baae1f051c2a",
    ("alpaca", "validation", 300, 42): "c0027ab4ff514d68",
}


def check_rows(name: str, split: str, n: int) -> None:
    want = DATASET_ROWS.get((name, split))
    if want is None:
        raise MeasurementStop([Alarm("data/unknown", f"dataset {name!r} split {split!r} has no expected size in infinitune/bench/guards.py. Look its size up in the paper or on its page and add it first")])
    if n != want:
        raise MeasurementStop([Alarm("data/rows", f"dataset {name!r} split {split!r} has {n:,} rows, its published size is {want:,}. This is another version of the data")])


def check_eval_rows(task: str, split: str, n: int, seed: int, sha: str) -> List[Alarm]:
    want = EVAL_ROWS_SHA.get((task, split, n, seed))
    if want and want != sha:
        return [Alarm(f"{task}/eval_rows", f"the {n} evaluation rows hash to {sha}, the earlier runs used {want}; the scores would not be comparable")]
    return []


PAPER_OF = {"e2e-lora-paper": "LoRA paper, E2E"}            # presets whose score is compared with a paper

# Which data a published number was measured on. A comparison is refused on any other data.
PAPER_DATA = {"LoRA paper, E2E": {"train_pairs": 42061, "test_inputs": 630, "min_refs_per_input": 7.0,          # measured on the original test file: 7.27 distinct references per input
                                  "source": "arXiv 2106.09685 section 5; data github.com/tuetschek/e2e-dataset, arXiv 1706.09254"}}


def same_data_as(paper: str, *, train_pairs: int, test_inputs: int, refs_per_input: float) -> List[Alarm]:
    p = PAPER_DATA[paper]
    if train_pairs == p["train_pairs"] and test_inputs == p["test_inputs"] and refs_per_input >= p["min_refs_per_input"]:
        return []
    return [Alarm("paper/other_data", f"{paper} used {p['train_pairs']:,} training pairs and {p['test_inputs']} test inputs with about 7 references each ({p['source']}); this run has {train_pairs:,} pairs, "
                                      f"{test_inputs:,} and {refs_per_input:.2f}. The two scores cannot be compared")]


# ------------------------------------------------------------------ a second scorer for each task, written separately from infinitune/bench/tasks.py

_NEW_ITEM = re.compile(r"^\s*(?:\*\*)?(?:\[\s*(?:question|problem|exercise)\s*\]|(?:question|problem|exercise|q)\s*\d*\s*[:.])", re.I)
_NUMBER = re.compile(r"[-\u2212]?\$?\d[\d,]*(?:\.\d+)?")


def _value(s: str) -> Optional[float]:
    s = s.replace("\u2212", "-").replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def second_gsm8k(text: str) -> Optional[float]:
    """The answer a reader would take from ``text``: read line by line until a line opens a new item or a '####' line ends the answer. Shares no code with ``tasks.gsm8k_extract``."""
    lines: List[str] = []
    for i, line in enumerate(text.split("\n")):
        if i and _NEW_ITEM.match(line):
            break
        for word in ("Question:", "[Question]"):                     # the new question can start on the same line
            line = line.split(word)[0] if i or not line.startswith(word) else line
        lines.append(line)
        if "####" in line:
            m = _NUMBER.search(line.split("####", 1)[1])
            return _value(m.group(0)) if m else None
    said = [m for ln in lines for m in re.finditer(r"answer\s*(?:is|:|=)\s*[^\w\n$\u2212-]{0,6}([-\u2212]?\s?\$?\s?\d[\d,]*(?:\.\d+)?)", ln, re.I)]
    if said:
        return _value(said[0].group(1).replace(" ", ""))
    every = [n for ln in lines for n in _NUMBER.findall(ln)]
    return _value(every[-1]) if every else None


def second_label(text: str) -> str:
    """The first sentiment word anywhere in the output."""
    m = re.search(r"\b(positive|negative)\b", text, re.I)
    return m.group(1).lower() if m else ""


def _bleu_words(s: str) -> List[str]:
    """Lower-cased words split the way NIST's mteval-v13a does, which is what the official E2E script runs."""
    s = " " + s.lower().replace("&quot;", '"').replace("&amp;", "&") + " "
    s = re.sub(r"([{-~\[-` -&(-+:-@/])", r" \1 ", s)
    s = re.sub(r"([^0-9])([.,])", r"\1 \2 ", s)
    s = re.sub(r"([.,])([^0-9])", r" \1 \2", s)
    return re.sub(r"([0-9])(-)", r"\1 \2 ", s).split()


def second_bleu(outputs: Sequence[str], refs: Sequence[Sequence[str]]) -> float:
    """Corpus BLEU-4 (0 to 100), case ignored, the closest reference length per output."""
    hit, tot = [0] * 4, [0] * 4
    out_len = ref_len = 0
    for o, rs in zip(outputs, refs):
        h, r = _bleu_words(o), [_bleu_words(x) for x in rs]
        out_len += len(h)
        ref_len += min((len(x) for x in r), key=lambda n: (abs(n - len(h)), n))
        for n in range(1, 5):
            grams = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
            best: Counter = Counter()
            for x in r:
                best |= Counter(tuple(x[i:i + n]) for i in range(len(x) - n + 1))
            hit[n - 1] += sum((grams & best).values())
            tot[n - 1] += sum(grams.values())
    if not out_len or not all(hit):
        return 0.0
    return 100 * min(1.0, math.exp(1 - ref_len / out_len)) * math.exp(sum(math.log(a / b) for a, b in zip(hit, tot)) / 4)


# ------------------------------------------------------------------ known answers

def known_answers(task: str) -> Dict[str, Any]:
    """Score saved outputs whose right score is known. Raises ``MeasurementStop`` when the scorer is wrong about any of them."""
    from infinitune.bench import tasks as T
    bad: List[Alarm] = []
    done: Dict[str, Any] = {"task": task, "checked": 0}
    if task == "gsm8k":
        rows = json.loads((KNOWN / "gsm8k_read_by_hand.json").read_text(encoding="utf-8"))["rows"]
        for name, scorer in (("scorer", lambda t: _value(T.gsm8k_extract(T.clean_output("gsm8k", t)))), ("second scorer", second_gsm8k)):
            wrong = [r for r in rows if (scorer(r["output"]) == r["gold"]) != (r["read"] == r["gold"])]
            if wrong:
                w = wrong[0]
                bad.append(Alarm(f"gsm8k/known_answers/{name.replace(' ', '_')}", f"the {name} is wrong about {len(wrong)} of {len(rows)} real outputs that were read by hand. First: {w['model']} {w['system']} says "
                                                                                 f"{w['read']}, the {name} takes {scorer(w['output'])}"))
        done["checked"] = len(rows)
    elif task == "e2e":
        d = json.loads((KNOWN / "e2e_official_example.json").read_text(encoding="utf-8"))
        rows = [{"mr": "name[x]", "refs": r["refs"]} for r in d["rows"]]
        outs = [r["output"] for r in d["rows"]]
        got = T.official_bleu(rows, outs)
        for name, v in (("scorer", got), ("second scorer", second_bleu(outs, [r["refs"] for r in rows]))):
            if v is None or abs(v - d["official_bleu"]) > 0.05:
                bad.append(Alarm(f"e2e/known_answers/{name.replace(' ', '_')}", f"the {name} gives BLEU {'nothing (is sacrebleu installed?)' if v is None else f'{v:.2f}'} on the example files of the official scorer; that scorer gives {d['official_bleu']:.2f}"))
        done["checked"] = len(rows)
    if bad:
        raise MeasurementStop(bad)
    return done


# ------------------------------------------------------------------ plausibility of one system's outputs

MAX_DISAGREE = 0.02                 # rows on which the two scorers differ (at least 2 rows)
MAX_BLEU_GAP = 0.5                  # BLEU points between the two scorers
MAX_MISSED = 0.20                   # right number present in the model's own answer, but scored wrong
MAX_OFF_FORMAT = 0.20               # classification outputs that name no label
MAX_ONE_LABEL = 0.90                # share of one label on a balanced test set
MAX_EMPTY = 0.05
MAX_CUT_OFF = 0.10                  # outputs that used up the token limit before giving an answer
MAX_GAIN = 0.20                     # GSM8K: tuned minus the best untuned score
MAX_PROMPT_GAP = 0.20               # GSM8K: untuned with examples minus untuned without
MIN_E2E_BLEU = 55.0                 # original E2E test set, tuned model

# Numbers that are not a measurement of the model by design. They are kept in the result, marked, and never compared with anything.
NOT_A_RESULT = {("imdb", "base"): "the untuned model without examples never writes a label word, so this counts formatting, not sentiment", ("yelp", "base"): "the untuned model without examples never writes a label word, so this counts formatting, not sentiment"}

PUBLISHED_WITHIN = 3.0              # points, the same limit as in the scorer calibration (docs/ImplementationPlan/07, test 2b)
_QWEN = "Qwen2.5 Technical Report (arXiv 2412.15115), Table 5, base model, 4 examples"
PUBLISHED = {("gsm8k", "Qwen/Qwen2.5-0.5B", 4): (41.6, _QWEN), ("gsm8k", "Qwen/Qwen2.5-1.5B", 4): (68.5, _QWEN), ("gsm8k", "Qwen/Qwen2.5-3B", 4): (79.1, _QWEN), ("gsm8k", "Qwen/Qwen2.5-7B", 4): (85.4, _QWEN)}


def _wilson(k: float, n: int) -> Tuple[float, float]:
    from infinitune.eval.stats import wilson_interval
    lo, hi = wilson_interval(int(round(k)), n)
    return lo, hi


def review(task: str, system: str, rows: Sequence[Dict[str, Any]], raw_outputs: Optional[Sequence[str]], per_row: Sequence[float], *, metrics: Optional[Dict[str, Any]] = None,
           hit_limit: Optional[Sequence[bool]] = None) -> List[Alarm]:
    """``system``: 'base', 'base_fewshot' or 'tuned'. ``raw_outputs``: the text exactly as generated. ``per_row``: what the main scorer made of it."""
    from infinitune.bench import tasks as T
    n = len(per_row)
    out: List[Alarm] = []

    def alarm(code: str, text: str) -> None:
        out.append(Alarm(f"{task}/{system}/{code}", text))
    if not n:
        return [Alarm(f"{task}/{system}/no_rows", "nothing was scored")]
    if any(not math.isfinite(float(x)) for x in per_row):
        alarm("not_finite", f"{sum(not math.isfinite(float(x)) for x in per_row)} of {n} scores are not finite numbers")
        return out
    if raw_outputs is None or (task, system) in NOT_A_RESULT:
        return out
    score = sum(per_row) / n
    empty = sum(not o.strip() for o in raw_outputs)
    if empty > max(1, MAX_EMPTY * n):
        alarm("empty", f"{empty} of {n} outputs are empty")
    few = max(2, MAX_DISAGREE * n)
    if task == "gsm8k":
        gold = [_value(str(r["gold"])) for r in rows]
        second = [float(second_gsm8k(o) == g) for o, g in zip(raw_outputs, gold)]
        diff = sum(a != b for a, b in zip(per_row, second))
        if diff > few:
            alarm("two_scorers", f"two independent scorers disagree on {diff} of {n} answers: {100 * score:.1f}% against {100 * sum(second) / n:.1f}%. One of them misreads this model's outputs")
        missed = sum(1 for o, g, s in zip(raw_outputs, gold, per_row) if not s and g in {_value(x) for ln in _first_answer(o) for x in _NUMBER.findall(ln)})
        if missed > max(2, MAX_MISSED * n):
            alarm("answer_missed", f"in {missed} of {n} answers the right number is there and the answer is scored wrong")
        if hit_limit is not None:
            cut = sum(1 for o, h in zip(raw_outputs, hit_limit) if h and "####" not in o and not re.search(r"answer\s*(?:is|:|=)", o, re.I))
            if cut > max(2, MAX_CUT_OFF * n):
                alarm("cut_off", f"{cut} of {n} outputs reached the token limit before giving an answer")
    elif task in ("imdb", "yelp"):
        labels = [T.classification_label(T.clean_output(task, o), ["negative", "positive"]) for o in raw_outputs]
        off = sum(not x for x in labels)
        if off > max(1, MAX_OFF_FORMAT * n):
            alarm("off_format", f"{off} of {n} outputs name no label, so the accuracy counts formatting and not sentiment")
        else:
            second = [float(second_label(o) == r["label"]) for o, r in zip(raw_outputs, rows)]
            diff = sum(a != b for a, b in zip(per_row, second))
            if diff > few:
                alarm("two_scorers", f"two independent scorers disagree on {diff} of {n} labels")
            major = Counter(r["label"] for r in rows).most_common(1)[0][1] / n
            top, k = Counter(x for x in labels if x).most_common(1)[0]
            if n >= 100 and k / n > MAX_ONE_LABEL and major < 0.7:
                alarm("one_label", f"{100 * k / n:.0f}% of the answers are '{top}' on a test set where {100 * major:.0f}% is the largest class: the prompt, not the review, decides the answer")
            if _wilson(sum(per_row), n)[1] < major:
                alarm("below_chance", f"accuracy {100 * score:.1f}% is below always answering the most common label ({100 * major:.1f}%)")
    elif task == "e2e":
        cut_outs = [T.clean_output(task, o) for o in raw_outputs]
        main = T.official_bleu(rows, cut_outs)
        second_b = second_bleu(cut_outs, [r["refs"] for r in rows])
        if main is None or abs(main - second_b) > MAX_BLEU_GAP:
            alarm("two_scorers", f"two independent BLEU scorers disagree: {main if main is None else round(main, 2)} against {second_b:.2f}")
        if system == "tuned" and hit_limit is not None and sum(hit_limit) > max(2, MAX_CUT_OFF * n):
            alarm("cut_off", f"{sum(hit_limit)} of {n} descriptions reached the token limit; a tuned model ends them itself")
    return out


def _first_answer(text: str) -> List[str]:
    """The lines of the model's own answer, up to where it opens a new item."""
    keep: List[str] = []
    for i, ln in enumerate(text.split("\n")):
        if i and _NEW_ITEM.match(ln):
            break
        keep.append(ln)
    return keep


def against_published(task: str, model: str, k: int, score: float, n: int) -> Tuple[Dict[str, Any], List[Alarm]]:
    """The untuned model with ``k`` examples must come out at its published score: within 3 points, or the published score inside our 95% interval."""
    hit = PUBLISHED.get((task, model, k))
    if hit is None:
        return {"compared": False, "why": f"no published score is on file for {model} with {k} examples on {task}"}, []
    value, source = hit
    lo, hi = _wilson(score * n, n)
    ok = abs(100 * score - value) <= PUBLISHED_WITHIN or 100 * lo <= value <= 100 * hi
    rec = {"compared": True, "published": value, "source": source, "ours": round(100 * score, 1), "ours_ci95": [round(100 * lo, 1), round(100 * hi, 1)], "n": n, "matches": ok}
    return rec, [] if ok else [Alarm(f"{task}/{model.split('/')[-1]}/published", f"the untuned model scores {100 * score:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] here and {value}% in {source}. "
                                                                                 "Until our prompt reproduces the published score, a gain over our own baseline can be a gain over a weak prompt")]


def compare_systems(task: str, tuned: Optional[float], base: Optional[float], fewshot: Optional[float], *, metrics_tuned: Optional[Dict[str, Any]] = None, original_e2e: bool = False) -> List[Alarm]:
    out: List[Alarm] = []
    if task == "gsm8k":
        if base is not None and fewshot is not None and fewshot - base > MAX_PROMPT_GAP:
            out.append(Alarm("gsm8k/base/prompt_gap", f"the same untuned model scores {100 * base:.1f}% without examples and {100 * fewshot:.1f}% with them. A gap this large was a scoring mistake last time; read the outputs"))
        best = max((x for x in (base, fewshot) if x is not None), default=None)
        if tuned is not None and best is not None and tuned - best > MAX_GAIN:
            out.append(Alarm("gsm8k/tuned/gain", f"the tuned model is {100 * (tuned - best):.1f} points above the best untuned score. A short LoRA run does not usually do that; read the outputs of both"))
    if task == "e2e" and original_e2e and metrics_tuned is not None:
        b = (metrics_tuned.get("bleu_multi_ref_official") or {}).get("value")
        if b is not None and b < MIN_E2E_BLEU:
            out.append(Alarm("e2e/tuned/low_bleu", f"BLEU {b:.1f} on the original E2E test set is below the 2017 challenge baseline (65.9) by more than 10 points; look at the data, the prompt and the outputs before calling it a result"))
    return out


def recheck_saved(result_file: Path) -> List[Alarm]:
    """The checks above on a finished benchmark result of an older version of the code, from its saved outputs. Nothing is generated. A result that already ran with the checks is not looked at again."""
    from infinitune.fsio import load_jsonl, read_json
    d = read_json(Path(result_file)) or {}
    preds = Path(result_file).parent / "telemetry" / "predictions.jsonl"
    if (d.get("guards") or {}).get("on") or not preds.is_file():
        return []
    task, saved = d.get("task", ""), list(load_jsonl(preds))
    rows = [r["reference"] for r in saved]
    out: List[Alarm] = []
    mean: Dict[str, Optional[float]] = {}
    for system in ("base", "base_fewshot", "tuned"):
        if saved and all(system in r and "output_raw" in r[system] for r in saved):
            per = [float(r[system]["score"]) for r in saved]
            mean[system] = sum(per) / len(per)
            out += review(task, system, rows, [r[system]["output_raw"] for r in saved], per)
    out += compare_systems(task, mean.get("tuned"), mean.get("base"), mean.get("base_fewshot"))
    k = (((d.get("config") or {}).get("few_shot")) or {}).get("k", 0)
    if task == "gsm8k" and mean.get("base_fewshot") is not None:
        out += against_published(task, d.get("model", ""), k, mean["base_fewshot"], len(saved))[1]
    return out


# ------------------------------------------------------------------ outputs for a person to read

def write_samples(path: Path, title: str, rows: Sequence[Dict[str, Any]], systems: Dict[str, Dict[str, Any]], *, k: int = 8, chars: int = 500) -> str:
    """Real outputs with what the scorer made of them. ``systems``: name -> {"raw_outputs": [...], "per_row": [...]}. The rows are spread over the test set; for 0/1 scores half are 'wrong' ones, where scoring
    mistakes hide. Returns the short code a person types to say it was read."""
    L = [f"# Read these before the long run: {title}", "",
         "For every output ask: is the answer I would take from this text the one the scorer took? Does the model start inventing a next question? Does the text stop in the middle?", ""]
    for name, ev in systems.items():
        raw, per = ev.get("raw_outputs"), ev.get("per_row") or []
        if not raw:
            continue
        n = len(raw)
        binary = set(per) <= {0.0, 1.0}
        zero = [i for i in range(n) if per[i] == 0.0] if binary else []
        rest = [i for i in range(n) if i not in set(zero)]
        pick = lambda xs, m: [xs[int(j * len(xs) / m)] for j in range(min(m, len(xs)))] if xs else []                   # noqa: E731
        chosen = sorted({*pick(zero, k // 2), *pick(rest, k - min(k // 2, len(zero)))})
        L += [f"## {name}: mean score {sum(per) / n:.3f} on {n} rows", ""]
        for i in chosen:
            r = rows[i]
            want = r.get("gold") or r.get("label") or (r.get("refs") or [""])[0]
            ask = str(r.get("prompt") or r.get("input") or "")
            text = raw[i] if len(raw[i]) <= chars else raw[i][:chars] + f" [... {len(raw[i]) - chars} more characters]"
            L += [f"### row {i}: scored {per[i]:.3g}", "", f"- asked: {ask[-chars:]!r}", f"- expected: {str(want)!r}", f"- the model wrote: {text!r}", ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(L)
    Path(path).write_text(body, encoding="utf-8")
    return samples_code([body])


def samples_code(texts: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:6]
