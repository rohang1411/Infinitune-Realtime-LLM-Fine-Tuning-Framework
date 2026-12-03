"""Privacy hooks (WP-D.8): redaction before persistence, retention TTL, per-tenant isolation.

The default redactor is regex-only and deliberately conservative: it removes things that are almost never
meant to be learned (emails, phone numbers, card numbers that pass Luhn, government-id shapes, API keys, JWTs,
private IPs). Presidio can be plugged in through ``PresidioRedactor`` when installed. Redaction is a hook, not a
guarantee: the inspector's PII scan reports what it still finds.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,}|xox[abprs]-[A-Za-z0-9-]{10,})\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("IPV4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])|(?<!\w)\+\d{1,3}[\s.-]\d{2,4}[\s.-]\d{3,4}(?:[\s.-]\d{2,4})?(?!\w)")),
]
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def luhn_ok(digits: str) -> bool:
    ds = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(ds) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(ds)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class RegexRedactor:
    def __init__(self, kinds: Optional[Iterable[str]] = None):
        self.kinds = set(kinds) if kinds is not None else None

    def _on(self, kind: str) -> bool:
        return self.kinds is None or kind in self.kinds

    def redact(self, text: str) -> Tuple[str, Dict[str, int]]:
        counts: Dict[str, int] = {}
        if self._on("CARD"):
            def card(m: "re.Match[str]") -> str:
                if luhn_ok(m.group(0)):
                    counts["CARD"] = counts.get("CARD", 0) + 1
                    return "[CARD]"
                return m.group(0)
            text = _CARD.sub(card, text)
        for kind, pat in PATTERNS:
            if self._on(kind):
                text, n = pat.subn(f"[{kind}]", text)
                if n:
                    counts[kind] = counts.get(kind, 0) + n
        return text, counts

    def scan(self, text: str) -> Dict[str, int]:
        return self.redact(text)[1]


class PresidioRedactor:
    """Optional: wraps presidio-analyzer/anonymizer when installed; raises a clear error otherwise."""

    def __init__(self, language: str = "en"):
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore
            from presidio_anonymizer import AnonymizerEngine  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Presidio is not installed (pip install presidio-analyzer presidio-anonymizer)") from exc
        self._a, self._z, self.language = AnalyzerEngine(), AnonymizerEngine(), language

    def redact(self, text: str) -> Tuple[str, Dict[str, int]]:
        found = self._a.analyze(text=text, language=self.language)
        counts: Dict[str, int] = {}
        for f in found:
            counts[f.entity_type] = counts.get(f.entity_type, 0) + 1
        return self._z.anonymize(text=text, analyzer_results=found).text, counts


def redact_record(record: Dict[str, Any], redactor, fields: Optional[Iterable[str]] = None) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Redact string fields (and message contents) of a canonical record. Returns a copy and the counts."""
    total: Dict[str, int] = {}

    def add(c: Dict[str, int]) -> None:
        for k, v in c.items():
            total[k] = total.get(k, 0) + v

    def walk(v: Any, key: Optional[str]) -> Any:
        if isinstance(v, str) and (fields is None or key in fields) and key not in ("label", "label_raw", "role"):
            out, c = redactor.redact(v)
            add(c)
            return out
        if isinstance(v, list):
            return [walk(x, key) for x in v]
        if isinstance(v, dict):
            return {k: walk(x, k) for k, x in v.items()}
        return v

    return {k: walk(v, k) for k, v in record.items()}, total


_TENANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def tenant_dir(root: os.PathLike, tenant: str) -> Path:
    """Per-tenant isolation: one directory per tenant, ids validated so ``../`` cannot escape the root."""
    if not _TENANT.match(tenant or "") or ".." in tenant:
        raise ValueError(f"invalid tenant id {tenant!r}")
    p = (Path(root) / tenant).resolve()
    if Path(root).resolve() not in p.parents:
        raise ValueError("tenant directory escapes the root")
    p.mkdir(parents=True, exist_ok=True)
    return p


def purge_expired(path: os.PathLike, ttl_seconds: float, *, ts_key: str = "ts", now: Optional[float] = None) -> Dict[str, int]:
    """Rewrite a JSONL file keeping rows younger than the TTL. Rows without a numeric timestamp are kept and counted."""
    p = Path(path)
    if not p.is_file():
        return {"kept": 0, "dropped": 0, "undated": 0}
    now = time.time() if now is None else now
    kept, dropped, undated, lines = 0, 0, 0, []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            ts = json.loads(line).get(ts_key)
        except (ValueError, AttributeError):
            ts = None
        if isinstance(ts, (int, float)) and now - ts > ttl_seconds:
            dropped += 1
            continue
        if not isinstance(ts, (int, float)):
            undated += 1
        kept += 1
        lines.append(line)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return {"kept": kept, "dropped": dropped, "undated": undated}
