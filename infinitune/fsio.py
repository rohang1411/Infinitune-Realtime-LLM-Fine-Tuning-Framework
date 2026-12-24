"""Files that survive being killed at any moment: atomic writes, JSON that may be missing or damaged, JSON-lines whose last line may be half written."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional


def atomic_write_text(path: Any, text: str) -> Path:
    """The file is either the old version or the complete new one, never a mixture."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)
    return p


def read_json(path: Any) -> Optional[Dict[str, Any]]:
    """The object in the file, or None when the file is missing, empty, cut off or not an object. For files that can be produced again."""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def load_jsonl(path: Any) -> List[Dict[str, Any]]:
    """Every row of an append-only log. A process killed while appending leaves a half-written LAST line: it is dropped, and the file is repaired so that the next
    append starts on a fresh line. Damage anywhere else is not explained by a kill and raises."""
    p = Path(path)
    if not p.is_file():
        return []
    lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").split("\n") if ln.strip()]
    rows: List[Dict[str, Any]] = []
    for i, ln in enumerate(lines):
        try:
            rows.append(json.loads(ln))
        except ValueError:
            if i != len(lines) - 1:
                raise ValueError(f"{p}: line {i + 1} is damaged and is not the last line") from None
            lines.pop()
    text = "".join(ln + "\n" for ln in lines)
    if p.read_bytes() != text.encode("utf-8"):
        atomic_write_text(p, text)
    return rows


def append_jsonl(path: Any, *rows: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
        fh.flush()
        os.fsync(fh.fileno())
