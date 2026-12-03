"""One call from "a path" to "what is in it": read, detect, normalize, inspect, and the profile the advisor needs.

Used by the CLI (`data inspect`, `check`), the service API and the UI, so all three show the same facts. Nothing is
guessed: an ambiguous layout returns ``status: ask`` with the questions, an unusable one ``unsupported`` or ``empty``
(each with evidence), and any measurement that could not run says ``not_run`` with the reason (for example token
lengths without a tokenizer fall back to a labelled characters/4 estimate, never to a silent number).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from infinitune.data.detect import Detection, detect_format
from infinitune.data.dlq import DeadLetterQueue, TooManyBadRows
from infinitune.data.inspect import inspect_records
from infinitune.data.normalize import LabelMap, Normalizer, normalize_rows
from infinitune.data.sources import ReadInfo, SourceError, read_rows

CHARS_PER_TOKEN = 4.0


def _p(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return float(s[min(len(s) - 1, int(math.ceil(q * len(s))) - 1)])


def _response_texts(records: List[Dict[str, Any]], canonical: str, label_map: Optional[LabelMap]) -> List[str]:
    if canonical == "classification":
        words = label_map.mapping if label_map else {}
        return [str(words.get(str(r.get("label")), r.get("label"))) for r in records]
    if canonical == "prompt_completion":
        return [str(r.get("completion", "")) for r in records]
    if canonical == "conversational":
        out = []
        for r in records:
            asst = [m["content"] for m in r.get("messages", []) if m.get("role") == "assistant"]
            out.append(asst[-1] if asst else "")
        return out
    return []


def profile_source(source: Any, *, limit: Optional[int] = 5000, expect: Optional[str] = None, tokenizer: Any = None,
                   max_seq_length: Optional[int] = None, label_map: Optional[Dict[Any, str]] = None, max_bad_row_rate: float = 0.02,
                   eval_source: Any = None, hf_config: Optional[str] = None, hf_split: Optional[str] = None, sample: int = 0) -> Dict[str, Any]:
    """``sample``: also return the first N raw rows and the first N normalized records (cells cut to 200 characters) so a person can see how the columns were read."""
    out: Dict[str, Any] = {"status": "ok", "source": str(source)[:300], "limit": limit}
    info, dlq_read = ReadInfo(), DeadLetterQueue()
    try:
        rows = list(read_rows(source, limit=limit, dlq=dlq_read, info=info, hf_config=hf_config, hf_split=hf_split))
    except SourceError as exc:
        return {**out, "status": "error", "error": str(exc)}
    except Exception as exc:                                    # noqa: BLE001 - a reader crash is reported, not raised at the UI
        return {**out, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}
    out["read"], out["dlq_read"] = info.to_dict(), dlq_read.report()
    try:
        dlq_read.check(max_bad_row_rate)
    except TooManyBadRows as exc:
        return {**out, "status": "error", "error": str(exc), "hint": "fix the source or raise splits.max_bad_row_rate on purpose"}

    det: Detection = detect_format(rows, expect=expect)
    out["detection"] = det.to_dict()
    if det.status not in ("ok", "confirmed"):
        out["status"] = det.status                              # ask | unsupported | empty: the caller must resolve it
        return out

    lm: Optional[LabelMap] = None
    if det.canonical == "classification":
        col = det.columns.get("label")
        raw_vals = [r.get(col) for r in rows if isinstance(r, dict)]
        lm = LabelMap.from_user(label_map) if label_map else LabelMap.from_values(raw_vals)
    try:
        norm = Normalizer(det, label_map=lm)
    except ValueError as exc:
        return {**out, "status": "error", "error": str(exc)}
    dlq_norm = DeadLetterQueue()
    records = list(normalize_rows(rows, norm, dlq_norm, source=out["source"]))
    out["dlq_normalize"] = dlq_norm.report()
    if sample:
        def cut(v: Any) -> Any:
            if isinstance(v, str):
                return v if len(v) <= 200 else v[:200] + "..."
            if isinstance(v, dict):
                return {str(k): cut(x) for k, x in list(v.items())[:30]}
            if isinstance(v, (list, tuple)):
                return [cut(x) for x in list(v)[:10]]
            return v
        out["sample"] = {"raw": [cut(r) for r in rows[:sample]], "normalized": [cut(r) for r in records[:sample]], "mapping": det.columns}
    if lm is not None:
        out["label_map"] = lm.to_dict()
    if not records:
        return {**out, "status": "empty", "error": "no row survived normalization", "hint": "see dlq_normalize for the reasons"}
    try:
        dlq_norm.check(max_bad_row_rate)
    except TooManyBadRows as exc:
        out["status"] = "error"
        out["error"] = str(exc)
        out["hint"] = "the detected mapping probably does not fit this file: check the columns or pass an explicit mapping"

    eval_records = None
    if eval_source is not None:
        try:
            ev_rows = list(read_rows(eval_source, limit=limit))
            eval_records = list(normalize_rows(ev_rows, norm, DeadLetterQueue()))
        except Exception as exc:                                # noqa: BLE001
            out.setdefault("notes", []).append(f"eval source unreadable, contamination check not run: {exc}")

    insp = inspect_records(records, det.canonical, tokenizer=tokenizer, max_seq_length=max_seq_length, label_words=lm.words if lm else None, eval_records=eval_records)
    out["inspection"] = insp
    out["profile"] = advisor_profile(records, det.canonical, insp, lm, tokenizer, max_seq_length)
    out["n_rows"] = len(records)
    return out


def advisor_profile(records: List[Dict[str, Any]], canonical: str, insp: Dict[str, Any], lm: Optional[LabelMap], tokenizer: Any, max_seq_length: Optional[int]) -> Dict[str, Any]:
    """The few numbers the fit advisor needs. Token counts are measured with the tokenizer when given, else estimated and labelled."""
    checks = insp.get("checks", {})
    tl = checks.get("token_lengths", {})
    prof: Dict[str, Any] = {"n_rows": len(records), "canonical": canonical}
    if tl.get("status") == "ok":
        prof.update(p99_tokens=int(math.ceil(tl["p99"])), mean_tokens=None, tokens_source="measured", share_truncated=tl.get("truncated_share"))
    else:
        chars = checks.get("lengths_chars", {})
        if chars.get("p99"):
            prof.update(p99_tokens=int(math.ceil(chars["p99"] / CHARS_PER_TOKEN)), tokens_source=f"estimated at {CHARS_PER_TOKEN:g} chars/token (no tokenizer)")
            if max_seq_length:
                from infinitune.data.inspect import record_text
                lens = [len(record_text(r, canonical)) / CHARS_PER_TOKEN for r in records]
                prof["share_truncated"] = sum(1 for x in lens if x > max_seq_length) / len(lens)
    resp = _response_texts(records, canonical, lm)
    if resp:
        if tokenizer is not None:
            try:
                rl = [len(tokenizer.encode(t, add_special_tokens=False)) + 1 for t in resp[:20000]]       # +1: end-of-sequence token is also a labeled position
                prof.update(response_tokens_max=max(rl), response_tokens_p99=int(_p(rl, .99)), response_source="measured")
            except Exception:                                   # noqa: BLE001
                pass
        if "response_tokens_max" not in prof:
            rl = [len(t) / CHARS_PER_TOKEN for t in resp]
            prof.update(response_tokens_max=int(math.ceil(max(rl))) + 1, response_tokens_p99=int(math.ceil(_p(rl, .99))) + 1, response_source=f"estimated at {CHARS_PER_TOKEN:g} chars/token")
    lab = checks.get("labels", {})
    if canonical == "classification":
        prof.update(output_kind="closed_label", n_classes=lab.get("n_classes"), majority_baseline=lab.get("majority_baseline"))
        lt = checks.get("label_tokenization", {})
        if lt.get("status") == "ok":
            prof["multi_token_labels"] = bool(lt.get("multi_token") or lt.get("shared_first_token"))
    return {k: v for k, v in prof.items() if v is not None}
