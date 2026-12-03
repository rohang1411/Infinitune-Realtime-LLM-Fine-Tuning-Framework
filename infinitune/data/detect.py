"""Format detection (WP-D.2): look at rows, return a guess, its evidence and a confidence. Never guess silently.

The detectors implement ``catalogs/dataset_formats.yaml``. A detection is one of:

* ``status="ok"``          one candidate clearly wins; the mapping can be used (the UI still shows it)
* ``status="ask"``         two plausible readings, a missing piece, or low confidence: the user must choose
* ``status="unsupported"`` recognised but out of scope in v1 (images, tool calls, multi-label)
* ``status="empty"``       nothing usable in the sample

Rows that disagree with the winning mapping are not a reason to guess differently; they go to the dead-letter
queue during normalization with a reason, and the run stops to ask above the configured failure rate.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SAMPLE_ROWS = 200
MAX_LABELS = 50

CANONICAL_TYPES = (
    "language_modeling", "prompt_completion", "conversational", "preference",
    "unpaired_preference", "classification", "prompt_only",
)

# (prompt-side, completion-side) column synonyms, tried in order
PAIR_SYNONYMS: Tuple[Tuple[str, str], ...] = (
    ("prompt", "completion"), ("question", "answer"), ("input", "output"), ("source", "target"),
    ("instruction", "response"), ("query", "response"), ("query", "answer"), ("prompt", "response"),
    ("context", "response"), ("src", "tgt"), ("text_input", "text_output"), ("inputs", "targets"),
    ("meaning_representation", "target"), ("mr", "ref"), ("document", "summary"), ("article", "highlights"),
    ("dialogue", "summary"), ("article", "summary"), ("problem", "solution"), ("english", "french"),
)
TEXT_NAMES = ("text", "sentence", "review", "content", "document", "article", "body", "comment", "tweet",
              "message", "utterance", "input", "inputs", "abstract", "title", "headline", "passage", "sentence1")
LABEL_NAMES = ("label", "labels", "target", "class", "category", "sentiment", "tag", "y", "intent", "topic",
               "polarity", "rating", "stars", "score")
ID_LIKE = re.compile(r"^(id|idx|index|uuid|guid|key|source|split|lang|language|timestamp|date|time|url|link)$|_(id|idx|uuid|hash)$")
ROLE_USER = {"user", "human", "prompter", "customer", "instruction"}
ROLE_ASSISTANT = {"assistant", "gpt", "bot", "model", "chatgpt", "ai", "agent", "response"}
ROLE_SYSTEM = {"system", "developer"}
ROLE_TOOL = {"tool", "function", "ipython", "observation"}


def norm_name(name: Any) -> str:
    """Case, whitespace, hyphen and camelCase insensitive column key: ' Chosen-Response ' -> 'chosen_response'."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name).strip())
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def normalize_role(role: Any) -> Optional[str]:
    r = str(role).strip().lower()
    if r in ROLE_USER:
        return "user"
    if r in ROLE_ASSISTANT:
        return "assistant"
    if r in ROLE_SYSTEM:
        return "system"
    if r in ROLE_TOOL:
        return "tool"
    return None


def maybe_json(value: Any) -> Any:
    """CSV/Parquet sources often store lists as JSON strings; decode those, leave everything else alone."""
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in "[{" and s[-1:] in "]}":
            try:
                return json.loads(s)
            except ValueError:
                return value
    return value


@dataclass
class Detection:
    format: Optional[str] = None
    canonical: Optional[str] = None
    status: str = "empty"
    confidence: float = 0.0
    columns: Dict[str, str] = field(default_factory=dict)          # canonical field -> source column
    options: Dict[str, Any] = field(default_factory=dict)          # template, label_kind, ...
    evidence: List[str] = field(default_factory=list)
    alternatives: List[Dict[str, Any]] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)
    n_sampled: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def usable(self) -> bool:
        return self.status == "ok"


@dataclass
class _Cand:
    format: str
    canonical: str
    confidence: float
    columns: Dict[str, str]
    evidence: List[str]
    options: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"


# ----------------------------------------------------------------------------- column statistics

class _Profile:
    """Per-column facts computed once over the sample."""

    def __init__(self, rows: Sequence[Dict[str, Any]]):
        self.n = len(rows)
        self.cols: Dict[str, str] = {}          # normalized -> original (first wins)
        self.values: Dict[str, List[Any]] = {}
        for row in rows:
            for k, v in row.items():
                nk = norm_name(k)
                if not nk:
                    continue
                self.cols.setdefault(nk, k)
                self.values.setdefault(nk, []).append(maybe_json(v))

    def has(self, *names: str) -> bool:
        return all(n in self.cols for n in names)

    def orig(self, nk: str) -> str:
        return self.cols[nk]

    def vals(self, nk: str) -> List[Any]:
        return [v for v in self.values.get(nk, []) if v is not None and v != ""]

    def frac_str(self, nk: str) -> float:
        v = self.vals(nk)
        return sum(isinstance(x, str) for x in v) / len(v) if v else 0.0

    def mean_len(self, nk: str) -> float:
        v = [len(x) for x in self.vals(nk) if isinstance(x, str)]
        return sum(v) / len(v) if v else 0.0

    def distinct(self, nk: str) -> int:
        try:
            return len({json.dumps(x, sort_keys=True, default=str) for x in self.vals(nk)})
        except Exception:
            return self.n

    def frac_bool_like(self, nk: str) -> float:
        v = self.vals(nk)
        if not v:
            return 0.0
        ok = 0
        for x in v:
            if isinstance(x, bool) or x in (0, 1) and not isinstance(x, str):
                ok += 1
            elif isinstance(x, str) and x.strip().lower() in {"true", "false", "yes", "no", "desirable", "undesirable"}:
                ok += 1
        return ok / len(v)

    def is_message_list(self, nk: str, role_keys: Tuple[str, ...], content_keys: Tuple[str, ...]) -> float:
        """Fraction of non-null values that are lists of dicts having a role-like and a content-like key."""
        v = self.vals(nk)
        if not v:
            return 0.0
        good = 0
        for x in v:
            if isinstance(x, list) and x and all(isinstance(m, dict) for m in x):
                if all(any(k in m for k in role_keys) and any(k in m for k in content_keys) for m in x):
                    good += 1
        return good / len(v)

    def has_message_parts(self, part_type: str) -> bool:
        for nk in self.values:
            for x in self.values[nk][:50]:
                if isinstance(x, list):
                    for m in x:
                        if isinstance(m, dict):
                            c = m.get("content")
                            if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == part_type for p in c):
                                return True
        return False


# ----------------------------------------------------------------------------- detectors

def _d_messages(p: _Profile) -> List[_Cand]:
    out = []
    for nk in ("messages", "conversation", "chat", "dialog", "dialogue"):
        if nk in p.cols:
            frac = p.is_message_list(nk, ("role", "from"), ("content", "value", "text"))
            if frac >= 0.8:
                has_from = any("from" in m for x in p.vals(nk) if isinstance(x, list) for m in x if isinstance(m, dict))
                fmt = "sharegpt" if has_from and not any("role" in m for x in p.vals(nk) if isinstance(x, list) for m in x if isinstance(m, dict)) else "openai_messages"
                out.append(_Cand(fmt, "conversational", 0.95 if nk == "messages" else 0.85, {"messages": p.orig(nk)},
                                 [f"column '{p.orig(nk)}' is a list of role/content turns in {frac:.0%} of rows"]))
    if "conversations" in p.cols:
        frac = p.is_message_list("conversations", ("from", "role"), ("value", "content"))
        if frac >= 0.8:
            out.append(_Cand("sharegpt", "conversational", 0.95, {"messages": p.orig("conversations")},
                             [f"column '{p.orig('conversations')}' is a list of from/value turns in {frac:.0%} of rows"],
                             options={"role_key": "from", "content_key": "value"}))
    return out


def _d_alpaca(p: _Profile) -> List[_Cand]:
    if p.has("instruction") and (p.has("output") or p.has("response")):
        out_col = "output" if p.has("output") else "response"
        cols = {"instruction": p.orig("instruction"), "completion": p.orig(out_col)}
        ev = [f"columns '{p.orig('instruction')}' + '{p.orig(out_col)}' (Alpaca convention)"]
        for opt, as_field in (("input", "input"), ("context", "input"), ("system", "system"), ("history", "history")):
            if opt in p.cols and p.vals(opt) and as_field not in cols:
                cols[as_field] = p.orig(opt)
                ev.append(f"optional '{p.orig(opt)}' present")
        return [_Cand("alpaca", "prompt_completion", 0.95, cols, ev, options={"template": "alpaca"})]
    return []


def _d_preference(p: _Profile) -> List[_Cand]:
    if p.has("chosen", "rejected"):
        cols = {"chosen": p.orig("chosen"), "rejected": p.orig("rejected")}
        ev = [f"columns '{p.orig('chosen')}' + '{p.orig('rejected')}' (TRL preference)"]
        pcol = next((c for c in ("prompt", "question", "instruction", "input", "query") if c in p.cols), None)
        if pcol:
            cols["prompt"] = p.orig(pcol)
            ev.append(f"explicit prompt column '{p.orig(pcol)}'")
        else:
            ev.append("no prompt column: prompt is implicit in chosen/rejected (conversational preference)")
        return [_Cand("trl_preference", "preference", 0.95, cols, ev)]
    return []


def _d_kto(p: _Profile) -> List[_Cand]:
    if p.has("prompt", "completion", "label") and p.frac_bool_like("label") >= 0.95:
        return [_Cand("trl_kto", "unpaired_preference",
                      0.95, {"prompt": p.orig("prompt"), "completion": p.orig("completion"), "label": p.orig("label")},
                      ["columns prompt + completion + boolean label (TRL KTO)"])]
    return []


def _d_pair(p: _Profile) -> List[_Cand]:
    out = []
    for a, b in PAIR_SYNONYMS:
        if p.has(a, b) and p.frac_str(a) >= 0.8 and p.frac_str(b) >= 0.8:
            conf = 0.95 if (a, b) == ("prompt", "completion") else 0.85
            # a short categorical second column is a label, not a completion: leave that to label_column
            if p.distinct(b) <= MAX_LABELS and p.mean_len(b) < 25 and p.n >= 20 and p.distinct(b) / max(p.n, 1) < 0.5:
                continue
            out.append(_Cand("prompt_completion", "prompt_completion",
                             conf, {"prompt": p.orig(a), "completion": p.orig(b)},
                             [f"columns '{p.orig(a)}' + '{p.orig(b)}' map to prompt/completion"]))
            break
    return out


def _d_label(p: _Profile) -> List[_Cand]:
    text_cols, label_cols = [], []
    for nk in p.cols:
        vals = p.vals(nk)
        if not vals:
            continue
        if ID_LIKE.match(nk):
            continue
        sample = vals[0]
        if all(isinstance(v, list) for v in vals) and nk in LABEL_NAMES:
            label_cols.append((nk, "multi_label"))
            continue
        if isinstance(sample, (list, dict)):
            continue
        str_frac = p.frac_str(nk)
        distinct = p.distinct(nk)
        long_text = str_frac >= 0.8 and (p.mean_len(nk) >= 25 or nk in TEXT_NAMES) and (distinct / max(p.n, 1) > 0.5 or sum(len(str(v).split()) for v in vals) / len(vals) >= 5)   # repeated texts (templated tickets, synthetic data) are still text: class names are rarely 5+ words
        if long_text:
            text_cols.append(nk)
            continue
        is_int = all(isinstance(v, (int, bool)) or (isinstance(v, float) and float(v).is_integer()) for v in vals)
        is_float = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
        short_str = str_frac >= 0.8 and p.mean_len(nk) < 40
        if 2 <= distinct <= MAX_LABELS and (is_int or short_str):
            label_cols.append((nk, "closed_label"))
        elif is_float and distinct > MAX_LABELS:
            label_cols.append((nk, "numeric_score"))
    if len(text_cols) != 1 or not label_cols:
        return []
    text = text_cols[0]
    named = [lc for lc in label_cols if lc[0] in LABEL_NAMES]
    chosen = named if len(named) == 1 else (label_cols if len(label_cols) == 1 else [])
    if not chosen:
        return []
    lab, kind = chosen[0]
    conf = 0.9 if lab in LABEL_NAMES else 0.7
    cand = _Cand("label_column", "classification", conf, {"input": p.orig(text), "label": p.orig(lab)},
                 [f"text column '{p.orig(text)}' + low-cardinality column '{p.orig(lab)}' ({p.distinct(lab)} distinct values)"],
                 options={"label_kind": kind})
    if kind == "multi_label":
        cand.status = "unsupported"
        cand.evidence.append("label cells are lists (multi-label): not supported in v1")
    elif kind == "numeric_score":
        cand.status = "ask"
        cand.confidence = 0.6
        cand.evidence.append("label is a continuous number: regression/ordinal scoring, not classification")
    else:
        vals = p.vals(lab)
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals) and p.distinct(lab) >= 5:
            cand.options["label_kind"] = "ordinal_score"
            cand.evidence.append("numeric label with 5+ distinct values: looks like a rating; MAE/Spearman fit better than exact match")
    return [cand]


def _d_text(p: _Profile) -> List[_Cand]:
    cols = []
    for nk in p.cols:
        if ID_LIKE.match(nk):
            continue
        if p.frac_str(nk) >= 0.8 and p.mean_len(nk) >= 20:
            cols.append(nk)
    if "text" in cols and len(cols) >= 1:
        others = [c for c in cols if c != "text"]
        conf = 0.9 if not others else 0.6
        ev = [f"column '{p.orig('text')}' holds long free text"]
        if others:
            ev.append("other long text columns also present: " + ", ".join(p.orig(c) for c in others))
        return [_Cand("plain_text", "language_modeling", conf, {"text": p.orig("text")}, ev)]
    if len(cols) == 1:
        return [_Cand("plain_text", "language_modeling", 0.8, {"text": p.orig(cols[0])},
                      [f"single long text column '{p.orig(cols[0])}'"])]
    return []


DETECTORS = (_d_messages, _d_alpaca, _d_preference, _d_kto, _d_pair, _d_label, _d_text)


def detect_format(rows: Iterable[Dict[str, Any]], *, sample: int = SAMPLE_ROWS, expect: Optional[str] = None) -> Detection:
    """Detect the dataset format from up to ``sample`` rows. ``expect`` pins a canonical type (still verified)."""
    sample_rows = []
    for r in rows:
        if isinstance(r, dict) and r:
            sample_rows.append(r)
        if len(sample_rows) >= sample:
            break
    det = Detection(n_sampled=len(sample_rows))
    if not sample_rows:
        det.evidence.append("no usable rows in the sample")
        return det
    p = _Profile(sample_rows)

    if p.has_message_parts("image") or any(c in p.cols for c in ("images", "image", "image_url", "pixel_values")):
        det.status = "unsupported"
        det.format = "vision"
        det.evidence.append("image columns or image content parts found: vision training is out of scope in v1")
        return det
    if "tools" in p.cols and any(k in p.cols for k in ("messages", "conversation")):
        det.status = "unsupported"
        det.format = "tool_calls"
        det.evidence.append("'tools' column with messages: tool-call training arrives in a later phase")
        return det
    for nk in ("messages", "conversations"):
        if nk in p.cols and any(isinstance(m, dict) and (m.get("tool_calls") or m.get("role") == "tool")
                                for x in p.vals(nk) if isinstance(x, list) for m in x):
            det.status = "unsupported"
            det.format = "tool_calls"
            det.evidence.append("messages with tool calls or tool role: not supported before the feedback phase")
            return det

    cands: List[_Cand] = []
    for fn in DETECTORS:
        cands.extend(fn(p))
    if len(cands) > 1:
        # a lone long column that is not called 'text' next to a structured candidate is metadata (e.g. UltraChat's 'prompt')
        cands = [c for c in cands if not (c.format == "plain_text" and norm_name(c.columns["text"]) != "text")]
    if any(c.canonical in ("preference", "unpaired_preference") for c in cands):
        # chosen/rejected and prompt/completion/label are more specific than the generic prompt/completion pair
        cands = [c for c in cands if c.canonical != "prompt_completion"]
    if any(c.canonical == "preference" for c in cands):
        # UltraFeedback-style sets carry a 'messages' mirror of the chosen conversation next to chosen/rejected
        cands = [c for c in cands if c.canonical != "conversational" or c.format == "tool_calls"]
    if any(c.canonical == "classification" and c.status == "ok" for c in cands):
        # text + label is a classification set; the text column alone is not a competing reading
        cands = [c for c in cands if c.canonical != "language_modeling"]
    if expect:
        cands = [c for c in cands if c.canonical == expect]
        if not cands:
            det.status = "ask"
            det.questions.append(f"the data does not look like '{expect}'; pick the columns by hand")
            det.evidence.append(f"requested type '{expect}' did not match any detector")
            return det
    if not cands:
        det.status = "ask"
        det.evidence.append("no detector matched; columns: " + ", ".join(map(str, p.cols.values())))
        det.questions.append("which column is the input and which is the target?")
        return det

    top = cands[0]
    det.format, det.canonical, det.columns = top.format, top.canonical, dict(top.columns)
    det.options, det.evidence, det.confidence = dict(top.options), list(top.evidence), top.confidence
    det.status = top.status
    others = [c for c in cands[1:] if c.canonical != top.canonical and c.confidence >= 0.55]
    # same canonical type with different columns is not ambiguity; a different type is.
    for c in cands[1:]:
        det.alternatives.append({"format": c.format, "canonical": c.canonical, "columns": c.columns,
                                 "confidence": c.confidence, "evidence": c.evidence})
    if others and det.status == "ok":
        det.status = "ask"
        det.confidence = min(det.confidence, 0.6)
        det.questions.append("the data fits more than one format: " + ", ".join(
            [f"{top.format} ({top.canonical})"] + [f"{c.format} ({c.canonical})" for c in others]))
        det.evidence.append("ambiguous: more than one canonical type matches")
    if det.status == "ok" and top.confidence < 0.7:
        det.status = "ask"
        det.questions.append(f"confidence is only {top.confidence:.0%}; confirm the mapping")
    return det
