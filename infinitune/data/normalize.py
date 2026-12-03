"""Normalization (WP-D.3, D.7): raw rows -> canonical records, row by row, with a reason for every rejection.

``Normalizer(detection)`` applies a stored mapping. A row that does not fit raises ``RowProblem`` (caught by
``normalize_rows`` and sent to the dead-letter queue); nothing is coerced into a wrong shape.

Canonical records:

* language_modeling   ``{"text"}``
* prompt_completion   ``{"prompt", "completion"}``
* conversational      ``{"messages": [{"role", "content"}, ...]}``
* preference          ``{"prompt", "chosen", "rejected"}`` (strings, or message lists for conversational pairs)
* unpaired_preference ``{"prompt", "completion", "label": bool}``
* classification      ``{"input", "label"}`` plus a ``LabelMap``
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from infinitune.data.detect import Detection, maybe_json, norm_name, normalize_role
from infinitune.data.dlq import DeadLetterQueue

ALPACA_TEMPLATE = {
    "with_input": "Below is an instruction that describes a task, paired with an input that provides further context. "
                  "Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n"
                  "### Input:\n{input}\n\n### Response:\n",
    "no_input": "Below is an instruction that describes a task. Write a response that appropriately completes the request."
                "\n\n### Instruction:\n{instruction}\n\n### Response:\n",
}
TRUE_WORDS = {"true", "yes", "1", "desirable", "good", "accept", "accepted", "chosen"}
FALSE_WORDS = {"false", "no", "0", "undesirable", "bad", "reject", "rejected"}


class RowProblem(ValueError):
    """A row that cannot be normalized. ``reason`` is a short stable code, the message is for humans."""

    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        self.reason = reason


@dataclass
class LabelMap:
    """label value (as found in the data) -> label word (what the model is trained to say)."""

    mapping: Dict[str, str] = field(default_factory=dict)
    frozen: bool = False

    @staticmethod
    def key(value: Any) -> str:
        if isinstance(value, bool):
            return str(value).lower()
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value).strip()

    def word(self, value: Any) -> str:
        k = self.key(value)
        if k in self.mapping:
            return self.mapping[k]
        if self.frozen:
            raise RowProblem("unknown_label", f"label {k!r} is not in the label map {sorted(self.mapping)}")
        self.mapping[k] = k
        return k

    @classmethod
    def from_user(cls, user: Dict[Any, str]) -> "LabelMap":
        return cls({cls.key(k): str(v) for k, v in user.items()}, frozen=True)

    @classmethod
    def from_values(cls, values: Iterable[Any]) -> "LabelMap":
        keys = {cls.key(v) for v in values if v is not None and v != ""}
        def order(k: str):
            try:
                return (0, float(k), k)
            except ValueError:
                return (1, 0.0, k.lower())
        return cls({k: k for k in sorted(keys, key=order)})

    @property
    def words(self) -> List[str]:
        return list(self.mapping.values())

    def to_dict(self) -> Dict[str, Any]:
        return {"mapping": dict(self.mapping), "frozen": self.frozen}


def _text(value: Any, what: str, *, allow_empty: bool = False) -> str:
    if value is None:
        raise RowProblem("missing_field", f"{what} is missing")
    if isinstance(value, list) and value and all(isinstance(x, str) for x in value):
        value = "\n".join(value)
    if not isinstance(value, str):
        raise RowProblem("wrong_type", f"{what} must be text, got {type(value).__name__}")
    value = value.strip() if not allow_empty else value
    if not value and not allow_empty:
        raise RowProblem("empty_field", f"{what} is empty")
    return value


def _content_to_text(content: Any) -> str:
    """OpenAI content parts ``[{"type":"text","text":...}]`` -> text; any non-text part is rejected."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                out.append(str(part.get("text", "")))
            else:
                raise RowProblem("unsupported_content", f"content part of type {part.get('type') if isinstance(part, dict) else type(part).__name__} is not text")
        return "".join(out)
    if content is None:
        return ""
    raise RowProblem("wrong_type", f"message content must be text, got {type(content).__name__}")


def normalize_messages(raw: Any, *, role_key: Optional[str] = None, content_key: Optional[str] = None,
                       merge_consecutive: bool = True, require_assistant: bool = True) -> List[Dict[str, str]]:
    raw = maybe_json(raw)
    if not isinstance(raw, list) or not raw:
        raise RowProblem("bad_messages", "messages must be a non-empty list")
    out: List[Dict[str, str]] = []
    for m in raw:
        if not isinstance(m, dict):
            raise RowProblem("bad_messages", f"turn is {type(m).__name__}, not an object")
        if m.get("tool_calls") or m.get("function_call"):
            raise RowProblem("unsupported_content", "tool calls are not supported yet")
        rk = role_key if role_key and role_key in m else next((k for k in ("role", "from", "speaker") if k in m), None)
        ck = content_key if content_key and content_key in m else next((k for k in ("content", "value", "text") if k in m), None)
        if rk is None or ck is None:
            raise RowProblem("bad_messages", f"turn lacks role/content keys: {sorted(m)}")
        role = normalize_role(m[rk])
        if role is None:
            raise RowProblem("unknown_role", f"unknown role {m[rk]!r}")
        if role == "tool":
            raise RowProblem("unsupported_content", "tool role is not supported yet")
        content = _content_to_text(m[ck]).strip()
        if not content:
            continue                                  # empty turns carry no signal
        if merge_consecutive and out and out[-1]["role"] == role and role != "system":
            out[-1]["content"] += "\n\n" + content
        elif role == "system" and out and out[-1]["role"] == "system":
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    if not out:
        raise RowProblem("empty_conversation", "every turn was empty")
    if out[0]["role"] == "assistant":
        # a conversation that opens with the assistant has no prompt; keep it but it cannot train a reply
        pass
    if require_assistant and not any(t["role"] == "assistant" for t in out):
        raise RowProblem("no_assistant_turn", "no assistant turn to learn from")
    if all(t["role"] == "system" for t in out):
        raise RowProblem("no_user_turn", "only system turns")
    return out


def _bool_label(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    s = str(value).strip().lower()
    if s in TRUE_WORDS:
        return True
    if s in FALSE_WORDS:
        return False
    raise RowProblem("bad_label", f"cannot read {value!r} as a boolean label")


def build_alpaca_prompt(instruction: str, extra_input: str = "", system: str = "") -> str:
    body = (ALPACA_TEMPLATE["with_input"].format(instruction=instruction, input=extra_input) if extra_input
            else ALPACA_TEMPLATE["no_input"].format(instruction=instruction))
    return (system.strip() + "\n\n" + body) if system and system.strip() else body


class Normalizer:
    """Applies one ``Detection`` mapping to rows."""

    def __init__(self, detection: Detection, *, label_map: Optional[LabelMap] = None,
                 min_chars: int = 1, max_chars: Optional[int] = None):
        if detection.status != "ok" and detection.status != "confirmed":
            raise ValueError(f"detection is {detection.status!r}; confirm or remap it before normalizing")
        self.d = detection
        self.canonical = detection.canonical
        self.label_map = label_map
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._cols = detection.columns

    def _get(self, row: Dict[str, Any], canonical_field: str) -> Any:
        col = self._cols.get(canonical_field)
        if col is None:
            return None
        if col in row:
            return maybe_json(row[col])
        lookup = {norm_name(k): k for k in row}     # tolerate case/whitespace drift between files
        k = lookup.get(norm_name(col))
        return maybe_json(row[k]) if k is not None else None

    def _check_len(self, text: str, what: str) -> None:
        if len(text) < self.min_chars:
            raise RowProblem("too_short", f"{what} shorter than {self.min_chars} chars")
        if self.max_chars and len(text) > self.max_chars:
            raise RowProblem("too_long", f"{what} longer than {self.max_chars} chars")

    def __call__(self, row: Dict[str, Any]) -> Dict[str, Any]:
        c = self.canonical
        if c == "language_modeling":
            text = _text(self._get(row, "text"), "text")
            self._check_len(text, "text")
            return {"text": text}
        if c == "prompt_completion":
            return self._prompt_completion(row)
        if c == "conversational":
            msgs = normalize_messages(self._get(row, "messages"), role_key=self.d.options.get("role_key"),
                                      content_key=self.d.options.get("content_key"))
            return {"messages": msgs}
        if c == "preference":
            return self._preference(row)
        if c == "unpaired_preference":
            prompt, completion = self._get(row, "prompt"), self._get(row, "completion")
            if isinstance(prompt, list) or isinstance(completion, list):       # conversational KTO
                p = normalize_messages(prompt, require_assistant=False) if isinstance(prompt, list) else                     [{"role": "user", "content": _text(prompt, "prompt")}]
                c = normalize_messages(completion, require_assistant=True) if isinstance(completion, list) else                     [{"role": "assistant", "content": _text(completion, "completion")}]
                return {"prompt": p, "completion": c, "label": _bool_label(self._get(row, "label"))}
            return {"prompt": _text(prompt, "prompt"), "completion": _text(completion, "completion"),
                    "label": _bool_label(self._get(row, "label"))}
        if c == "classification":
            if self.label_map is None:
                raise RuntimeError("classification needs a LabelMap (build it with LabelMap.from_values)")
            text = _text(self._get(row, "input"), "input")
            self._check_len(text, "input")
            raw_label = self._get(row, "label")
            if raw_label is None or raw_label == "" or (isinstance(raw_label, float) and raw_label != raw_label):
                raise RowProblem("missing_label", "label is missing")
            if isinstance(raw_label, (list, dict)):
                raise RowProblem("bad_label", "label must be a single value")
            return {"input": text, "label": self.label_map.word(raw_label), "label_raw": LabelMap.key(raw_label)}
        raise RowProblem("unsupported_type", f"cannot normalize canonical type {c!r}")

    def _prompt_completion(self, row: Dict[str, Any]) -> Dict[str, Any]:
        if self.d.format == "alpaca":
            instruction = _text(self._get(row, "instruction"), "instruction")
            completion = _text(self._get(row, "completion"), "output")
            extra = self._get(row, "input")
            extra = extra.strip() if isinstance(extra, str) else ""
            system = self._get(row, "system")
            system = system if isinstance(system, str) else ""
            history = self._get(row, "history")
            if isinstance(history, list) and history:
                raise RowProblem("unsupported_content", "Alpaca 'history' needs the conversational mapping")
            return {"prompt": build_alpaca_prompt(instruction, extra, system), "completion": completion}
        prompt = _text(self._get(row, "prompt"), "prompt")
        completion = _text(self._get(row, "completion"), "completion")
        self._check_len(prompt, "prompt")
        return {"prompt": prompt, "completion": completion}

    def _preference(self, row: Dict[str, Any]) -> Dict[str, Any]:
        prompt, chosen, rejected = self._get(row, "prompt"), self._get(row, "chosen"), self._get(row, "rejected")
        def side(v, what):
            if isinstance(v, list):
                return normalize_messages(v, require_assistant=True)
            return _text(v, what)
        ch, rj = side(chosen, "chosen"), side(rejected, "rejected")
        if type(ch) is not type(rj):
            raise RowProblem("mixed_pair", "chosen and rejected must both be text or both be message lists")
        if ch == rj:
            raise RowProblem("identical_pair", "chosen equals rejected: no preference signal")
        if isinstance(ch, str):
            return {"prompt": _text(prompt, "prompt") if prompt is not None else "", "chosen": ch, "rejected": rj}
        p = prompt if isinstance(prompt, list) else ([{"role": "user", "content": prompt}] if isinstance(prompt, str) and prompt.strip() else [])
        return {"prompt": normalize_messages(p, require_assistant=False) if p else [], "chosen": ch, "rejected": rj}


def normalize_rows(rows: Iterable[Dict[str, Any]], normalizer: Normalizer, dlq: Optional[DeadLetterQueue] = None,
                   *, source: str = "") -> Iterator[Dict[str, Any]]:
    """Yield canonical records; rows that fail go to the DLQ with the reason code."""
    dlq = dlq if dlq is not None else DeadLetterQueue()
    for i, row in enumerate(rows):
        dlq.seen()
        try:
            out = normalizer(row)
        except RowProblem as exc:
            dlq.add(i, exc.reason, str(exc), source, row)
            continue
        except Exception as exc:  # a normalizer bug must not look like a data problem, but must not crash the read either
            dlq.add(i, "normalizer_error", f"{type(exc).__name__}: {exc}", source, row)
            continue
        if isinstance(row, dict) and "id" in row and "id" not in out:
            out["_src_id"] = row["id"]
        yield out
