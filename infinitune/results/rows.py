"""Row-level results: the score of every test item in every run, and the saved answers behind them.

The loader does not read ``predictions.jsonl`` (they are large), but notes where each run's file is. This module reads them when
asked, checks that every run of a test was scored on the same items in the same order, and serves scores, groups and examples.

A run or test id is only ever looked up in what was loaded; no path is built from a request.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
import threading
from typing import Any, Dict, List, Optional, Tuple

from ..eval import e2e_slots
from .readers import MAX_FILE_BYTES, SourceFile

PAGE_SIZE = 20
OFFLINE_EXAMPLES = 12
BINARY_GROUPS = ("fixed", "broken", "both_wrong", "both_right")
GRADED_GROUPS = ("helped", "hurt", "both_weak", "both_strong")
TEXT_TESTS = ("imdb", "e2e", "gsm8k")          # tests whose saved files hold answers as text; others hold scores only


class Unknown(KeyError):
    """A test, run or group that is not in the loaded results."""


# ---------------------------------------------------------------------------------------------------------- reading

def _parse(sf: SourceFile) -> List[Dict[str, Any]]:
    if sf.size > MAX_FILE_BYTES:
        raise ValueError(f"larger than the {MAX_FILE_BYTES // 2**20} MB limit")
    text = sf.text()
    sf._cache = None                          # the parsed result is kept, not the bytes
    out = [json.loads(line) for line in text.split("\n") if line.strip()]      # not splitlines: answers may hold U+2028
    if not all(isinstance(r, dict) and isinstance(r.get("reference"), dict) and isinstance(r.get("tuned"), dict) for r in out):
        raise ValueError("not a saved-answers file (each line needs reference and tuned)")
    return out


def _score(block: Any) -> Optional[float]:
    v = block.get("score") if isinstance(block, dict) else None
    return round(float(v), 4) if isinstance(v, (int, float)) else None


def _base_key(row: Dict[str, Any]) -> Optional[str]:
    return "base_fewshot" if "base_fewshot" in row else ("base" if "base" in row else None)


def _fingerprint_refs(rows: List[Dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r["reference"], sort_keys=True, ensure_ascii=False).encode("utf-8", "replace"))
        h.update(b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------- tags and failure types

def _words(text: str) -> int:
    return len(text.split())


def tags_for(task: str, rows: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    """Groups a test item belongs to, from the item alone. imdb: review length (0: under 150 words, 1: 150 to 299, 2: 300 or more);
    e2e: how many facts the input lists."""
    if task == "imdb":
        return {"length": [0 if n < 150 else 1 if n < 300 else 2 for n in (_words(str(r["reference"].get("input", ""))) for r in rows)]}
    if task == "e2e":
        return {"facts": [len(re.findall(r"\w[\w ]*\[", str(r["reference"].get("mr", "")))) for r in rows]}
    return {}


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?|\.\d+")


def evaluate(expr: str) -> Optional[float]:
    """The value of an expression of numbers, ``+ - * / ( )``, or None. A small parser of its own: nothing is ever executed."""
    if len(expr) > 200:
        return None
    tokens = re.findall(r"\d[\d,]*(?:\.\d+)?|\.\d+|[()+\-*/]", expr)
    if not tokens or "".join(tokens) != re.sub(r"[\s$]", "", expr):
        return None
    pos = 0

    def peek() -> str:
        return tokens[pos] if pos < len(tokens) else ""

    def take() -> str:
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def factor() -> float:
        t = peek()
        if t in "+-" and t:
            take()
            return -factor() if t == "-" else factor()
        if t == "(":
            take()
            v = total()
            if take() != ")":
                raise ValueError("unbalanced")
            return v
        if not _NUMBER.fullmatch(t):
            raise ValueError("number expected")
        return float(take().replace(",", ""))

    def product() -> float:
        v = factor()
        while peek() in ("*", "/"):
            v = v * factor() if take() == "*" else v / factor()
        return v

    def total() -> float:
        v = product()
        while peek() in ("+", "-"):
            v = v + product() if take() == "+" else v - product()
        return v

    try:
        value = total()
    except (ValueError, ZeroDivisionError, IndexError, RecursionError, OverflowError):
        return None
    return value if pos == len(tokens) else None


_STEP = re.compile(r"<<([^<>=]+)=([^<>]+)>>")
_FINAL = re.compile(r"####\s*-?\$?\s*-?\d")
FAILURE_KINDS = ("right", "no_number", "arithmetic", "method")


def gsm8k_failure(score: Optional[float], answer: str) -> str:
    """Why a maths answer is wrong: no final ``####`` number; a ``<<a=b>>`` step whose value is wrong; otherwise the method or reading."""
    if score:
        return "right"
    if not _FINAL.search(answer):
        return "no_number"
    for left, right in _STEP.findall(answer):
        a, b = evaluate(left.strip()), evaluate(right.strip())
        if a is None or b is None:
            continue
        shown = right.strip().replace(",", "")
        places = len(shown.split(".")[1]) if "." in shown else 0
        if abs(a - b) > (0.5 * 10 ** -places if places else 1e-6) + 1e-9:
            return "arithmetic"
    return "method"


def _said(text: str) -> str:
    m = re.match(r"\W*(positive|negative)\b", text.lower())
    return m.group(1) if m else "other"


def _texts(ref: Dict[str, Any]) -> Dict[str, str]:
    refs = ref.get("refs")
    return {"input": str(ref.get("input") or ref.get("mr") or ref.get("prompt") or ""),
            "expected": str(ref.get("label") or ref.get("gold") or (refs[0] if refs else "") or ref.get("completion") or "")}


def confusion(rows: List[Dict[str, Any]], system: str) -> Dict[str, Dict[str, int]]:
    out = {label: {"positive": 0, "negative": 0, "other": 0} for label in ("positive", "negative")}
    for r in rows:
        label = r["reference"].get("label")
        if label in out and isinstance(r.get(system), dict):
            out[label][_said(str(r[system].get("output_cut", "")))] += 1
    return out


# ---------------------------------------------------------------------------------------------------------- the store

class RowStore:
    """The row files of one loaded bundle. Parsed scores are kept; answer texts are read from the file when asked."""

    def __init__(self, tests: List[Dict[str, Any]], row_files: Dict[str, SourceFile]):
        self.tests = {t["id"]: t for t in tests if t.get("kind") == "eval"}
        self.files = row_files
        self._scores: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _test(self, test_id: str) -> Dict[str, Any]:
        if test_id not in self.tests:
            raise Unknown(f"no test called {test_id!r} has saved answers")
        return self.tests[test_id]

    def _run_order(self, test: Dict[str, Any]) -> List[str]:
        """Runs with a row file, the default configuration first (by seed): the first one sets the reference."""
        keys = [c["runs"] for c in test.get("configs", [])]
        order = [r for runs in keys for r in runs]
        return [r for r in order if r in self.files]

    def _read(self, run: str) -> List[Dict[str, Any]]:
        return _parse(self.files[run])

    def scores(self, test_id: str) -> Dict[str, Any]:
        with self._lock:
            if test_id not in self._scores:
                self._scores[test_id] = self._build(self._test(test_id))
            return self._scores[test_id]

    def _build(self, test: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"test": test["id"], "eval_sha": test.get("eval_sha"), "n": 0, "tags": {}, "runs": {}, "warnings": []}
        reference: Optional[str] = None
        for run in self._run_order(test):
            try:
                rows = self._read(run)
            except (ValueError, OSError, KeyError) as exc:
                out["warnings"].append(f"{self.files[run].path}: saved answers not read ({exc})")
                continue
            if not rows:
                continue
            refs = _fingerprint_refs(rows)
            if reference is None:
                reference, out["n"], out["tags"] = refs, len(rows), tags_for(test["id"], rows)
            elif refs != reference:
                out["warnings"].append(f"{self.files[run].path}: its test items differ from the other runs of this test, so it is left out")
                continue
            base = _base_key(rows[0])
            entry: Dict[str, Any] = {"tuned": [_score(r.get("tuned")) for r in rows]}
            if base:
                entry["prompted"] = [_score(r.get(base)) for r in rows]
            if test["id"] == "imdb":
                entry["confusion"] = {"tuned": confusion(rows, "tuned"), **({"prompted": confusion(rows, base)} if base else {})}
            if test["id"] == "gsm8k":
                entry["failure"] = [FAILURE_KINDS.index(gsm8k_failure(_score(r["tuned"]), str(r["tuned"].get("output_cut", "")))) for r in rows]
                if base:
                    entry["failure_prompted"] = [FAILURE_KINDS.index(gsm8k_failure(_score(r.get(base)), str((r.get(base) or {}).get("output_cut", "")))) for r in rows]
            if test["id"] == "e2e":
                systems = {"tuned": "tuned", **({"prompted": base} if base else {})}
                entry["slots"] = {name: e2e_slots.count([(str(x["reference"].get("mr", "")), str((x.get(key) or {}).get("output_cut", ""))) for x in rows]) for name, key in systems.items()}
                if "slots_human" not in out:                  # the same test items in every run, so once is enough
                    out["slots_human"] = e2e_slots.count([(str(x["reference"].get("mr", "")), str(t)) for x in rows for t in x["reference"].get("refs") or []])
            out["runs"][run] = entry
        return out

    def _check_run(self, scores: Dict[str, Any], run: str) -> Dict[str, Any]:
        if run not in scores["runs"]:
            raise Unknown("no saved answers for that run")
        return scores["runs"][run]

    @staticmethod
    def graded(entry: Dict[str, Any]) -> bool:
        return any(v not in (0, 1, None) for key in ("tuned", "prompted") for v in entry.get(key, []))

    def group_rows(self, test_id: str, run: str, vs: str, group: str) -> Tuple[List[int], bool]:
        """Row numbers of one group, in a fixed shuffle (seed 0) so that nobody picks which example is shown first."""
        scores = self.scores(test_id)
        entry = self._check_run(scores, run)
        other = entry.get("prompted") if vs == "prompted" else self._check_run(scores, vs)["tuned"]
        if other is None:
            raise Unknown("that run has no prompted answers")
        mine, graded = entry["tuned"], self.graded(entry)
        names = GRADED_GROUPS if graded else BINARY_GROUPS
        if group not in names:
            raise Unknown(f"group must be one of {', '.join(names)}")
        cut = statistics.median([v for v in mine if v is not None]) if graded else 0.5
        want = {0: (False, True), 1: (True, False), 2: (False, False), 3: (True, True)}[names.index(group)]      # (other good, this run good)
        rows = [i for i, (a, b) in enumerate(zip(other, mine)) if a is not None and b is not None and (a >= cut, b >= cut) == want]
        random.Random(0).shuffle(rows)
        return rows, graded

    def groups(self, test_id: str, run: str, vs: str = "prompted") -> Dict[str, int]:
        entry = self._check_run(self.scores(test_id), run)
        names = GRADED_GROUPS if self.graded(entry) else BINARY_GROUPS
        return {name: len(self.group_rows(test_id, run, vs, name)[0]) for name in names}

    def examples(self, test_id: str, run: str, vs: str = "prompted", group: str = "fixed", page: int = 0, size: int = PAGE_SIZE) -> Dict[str, Any]:
        rows, _ = self.group_rows(test_id, run, vs, group)
        out: Dict[str, Any] = {"total": len(rows), "page": page, "page_size": size, "items": []}
        if test_id not in TEXT_TESTS:
            out["reason"] = "The saved files of this test hold scores only, not answers."
            return out
        picked = rows[page * size:(page + 1) * size] if page >= 0 else []
        if not picked:
            return out
        mine = self._read(run)
        other = mine if vs == "prompted" else self._read(vs)
        base = _base_key(mine[0])
        labels = {r: c["label"] for c in self._test(test_id).get("configs", []) for r in c["runs"]}
        out["file"] = self.files[run].path
        for i in picked:
            before = other[i].get(base) if vs == "prompted" else other[i].get("tuned")
            out["items"].append({
                "index": i, "row": mine[i].get("row", i), **_texts(mine[i]["reference"]),
                "answers": [{"label": "Prompted" if vs == "prompted" else labels.get(vs, "Other run"), "text": str((before or {}).get("output_cut", "")),
                             "score": _score(before)},
                            {"label": "Fine-tuned" if vs == "prompted" else labels.get(run, "This run"), "text": str(mine[i]["tuned"].get("output_cut", "")),
                             "score": _score(mine[i]["tuned"])}],
            })
        return out

    def row(self, test_id: str, index: int) -> Dict[str, Any]:
        """One test item with the answer of every run that saved answers, prompted and fine-tuned."""
        scores = self.scores(test_id)
        test = self._test(test_id)
        if test_id not in TEXT_TESTS:
            raise Unknown("the saved files of this test hold scores only, not answers")
        if not 0 <= index < scores["n"]:
            raise Unknown(f"this test has items 0 to {scores['n'] - 1}")
        labels = {r: c["label"] for c in test.get("configs", []) for r in c["runs"]}
        out: Dict[str, Any] = {"index": index, "answers": []}
        for run in [r for r in self._run_order(test) if r in scores["runs"]]:
            rec = self._read(run)[index]
            seed = (test["runs"].get(run) or {}).get("seed")
            if "input" not in out:
                out.update(row=rec.get("row", index), **_texts(rec["reference"]))
            base = _base_key(rec)
            for kind, block in (("prompted", rec.get(base) if base else None), ("tuned", rec.get("tuned"))):
                if isinstance(block, dict):
                    name = "Prompted" if kind == "prompted" else labels.get(run, "Fine-tuned")
                    out["answers"].append({"label": f"{name}, run {seed}", "kind": kind, "run": run, "file": self.files[run].path,
                                           "text": str(block.get("output_cut", "")), "score": _score(block)})
        return out

    def offline(self) -> Dict[str, Any]:
        """What the one-file export carries: every score, and the first few examples of each group for each test's default run."""
        out: Dict[str, Any] = {}
        for test_id, test in self.tests.items():
            scores = self.scores(test_id)
            default = next((c["runs"] for c in test.get("configs", []) if c["key"] == "default"), [])
            run = next((r for r in default if r in scores["runs"] and "prompted" in scores["runs"][r]), None)
            entry: Dict[str, Any] = {"scores": scores, "run": run, "examples": {}}
            if run:
                for group in self.groups(test_id, run):
                    entry["examples"][group] = self.examples(test_id, run, "prompted", group, 0, OFFLINE_EXAMPLES)
            out[test_id] = entry
        return out
