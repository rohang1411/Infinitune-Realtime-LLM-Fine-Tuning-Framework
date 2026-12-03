"""Feedback event schema (schemas/feedback_event.json is generated from this) and conversion to training records."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

SIGNALS = ("accept", "reject", "rating", "correction", "preference")
MAX_TEXT = 100_000


class FeedbackError(ValueError):
    pass


@dataclass
class FeedbackEvent:
    event_id: str
    tenant: str
    prompt: str
    response: str
    signal_type: str
    signal_value: Any = None
    adapter_version: Optional[str] = None
    ts: float = field(default_factory=time.time)
    user: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["signal"] = {"type": d.pop("signal_type"), "value": d.pop("signal_value")}
        return d


def event_json_schema() -> Dict[str, Any]:
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "FeedbackEvent", "type": "object",
            "required": ["event_id", "tenant", "prompt", "response", "signal"], "additionalProperties": False,
            "properties": {"event_id": {"type": "string", "minLength": 1, "maxLength": 200}, "tenant": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,64}$"},
                           "prompt": {"type": "string", "maxLength": MAX_TEXT}, "response": {"type": "string", "maxLength": MAX_TEXT},
                           "adapter_version": {"type": ["string", "null"]}, "ts": {"type": "number"}, "user": {"type": ["string", "null"]},
                           "signal": {"type": "object", "required": ["type"], "properties": {"type": {"enum": list(SIGNALS)}, "value": {}}, "additionalProperties": False},
                           "metadata": {"type": "object"}}}


def parse_event(raw: Any) -> FeedbackEvent:
    """Validate untrusted input. Every failure names the field so a client developer can fix it; nothing is coerced silently."""
    if not isinstance(raw, dict):
        raise FeedbackError("event must be a JSON object")
    unknown = set(raw) - set(event_json_schema()["properties"])
    if unknown:
        raise FeedbackError(f"unknown field(s): {', '.join(sorted(unknown))}")
    for k in ("event_id", "tenant", "prompt", "response"):
        if not isinstance(raw.get(k), str) or (k in ("event_id", "tenant") and not raw[k].strip()):
            raise FeedbackError(f"{k} must be a non-empty string" if k in ("event_id", "tenant") else f"{k} must be a string")
        if len(raw[k]) > MAX_TEXT:
            raise FeedbackError(f"{k} is longer than {MAX_TEXT} characters")
    sig = raw.get("signal")
    if not isinstance(sig, dict) or sig.get("type") not in SIGNALS:
        raise FeedbackError(f"signal.type must be one of {', '.join(SIGNALS)}")
    stype, val = sig["type"], sig.get("value")
    if stype == "rating" and (isinstance(val, bool) or not isinstance(val, (int, float)) or not (0 <= val <= 1)):
        raise FeedbackError("rating value must be a number from 0 to 1")
    if stype in ("correction", "preference") and (not isinstance(val, str) or not val.strip()):
        raise FeedbackError(f"{stype} value must be the corrected/preferred response text")
    ts = raw.get("ts", time.time())
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        raise FeedbackError("ts must be a unix timestamp number")
    if ts > time.time() + 86400:
        raise FeedbackError("ts is more than a day in the future")
    return FeedbackEvent(raw["event_id"], raw["tenant"], raw["prompt"], raw["response"], stype, val, raw.get("adapter_version"), float(ts), raw.get("user"), dict(raw.get("metadata") or {}))


def to_training_record(ev: FeedbackEvent, *, rating_threshold: float = 0.5) -> Optional[Dict[str, Any]]:
    """Canonical training record for an event, or None when the event carries no trainable signal (never trained on silently).
    correction -> prompt_completion (SFT); preference -> preference pair (DPO/ORPO); accept/reject/rating -> unpaired (KTO)."""
    t = ev.signal_type
    if t == "correction":
        return {"canonical": "prompt_completion", "prompt": ev.prompt, "completion": ev.signal_value, "event_id": ev.event_id}
    if t == "preference":
        return {"canonical": "preference", "prompt": ev.prompt, "chosen": ev.signal_value, "rejected": ev.response, "event_id": ev.event_id}
    if t in ("accept", "reject"):
        return {"canonical": "unpaired_preference", "prompt": ev.prompt, "completion": ev.response, "label": t == "accept", "event_id": ev.event_id}
    if t == "rating":
        if ev.signal_value == rating_threshold:
            return None                                       # exactly neutral: no preference expressed
        return {"canonical": "unpaired_preference", "prompt": ev.prompt, "completion": ev.response, "label": ev.signal_value > rating_threshold, "event_id": ev.event_id}
    return None
