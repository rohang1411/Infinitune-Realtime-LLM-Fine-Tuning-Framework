"""Shared helpers: the result envelope, markdown tables, and two small statistics (difference of proportions, Wilson)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infinitune.eval.stats import wilson_interval
from infinitune.provenance import STATUS_ERROR, STATUS_NOT_RUN, STATUS_OK, Provenance

__all__ = ["new_result", "write_result", "md_table", "fmt", "wilson", "newcombe_diff", "STATUS_OK", "STATUS_ERROR", "STATUS_NOT_RUN"]


def fmt(x: Optional[float], d: int = 3) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def wilson(k: int, n: int) -> Optional[List[float]]:
    ci = wilson_interval(int(k), int(n)) if n else None
    return [float(ci[0]), float(ci[1])] if ci else None


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, z: float = 1.959964) -> Optional[Dict[str, Any]]:
    """Difference p1 - p2 of two independent proportions with Newcombe's hybrid score interval (method 10). Independent samples; if the two systems were scored on the
    same rows a paired test is tighter, so this interval is wider than necessary, never narrower."""
    if not n1 or not n2:
        return None
    p1, p2 = k1 / n1, k2 / n2

    def wil(p: float, n: int) -> Tuple[float, float]:
        d = 1 + z * z / n
        c = p + z * z / (2 * n)
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return (c - h) / d, (c + h) / d

    l1, u1 = wil(p1, n1)
    l2, u2 = wil(p2, n2)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return {"diff": d, "ci95": [lo, hi], "method": "Newcombe hybrid score, independent samples"}


def md_table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    out += ["| " + " | ".join("" if c is None else str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def new_result(kind: str, name: str, *, config: Dict[str, Any], seed: Optional[int] = None, n: Optional[int] = None, device: Optional[str] = None) -> Dict[str, Any]:
    """The envelope every credibility result starts from. Status stays ``incomplete`` until the run says otherwise."""
    from infinitune.bench.env import capture_environment
    from infinitune.provenance import stable_hash
    return {"status": "incomplete", "kind": kind, "name": name, "quick": bool(config.get("quick")), "seed": seed, "device": device, "config": config,
            "environment": capture_environment(), "provenance": Provenance.capture(seed=seed, config_hash=stable_hash(config), n=n).to_dict(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def write_result(out_dir: Path, filename: str, res: Dict[str, Any], report_md: str, *, status: Optional[str] = None, t0: Optional[float] = None) -> Path:
    """Write ``<out_dir>/<filename>`` (the result) and ``report.md`` next to it. ``summary_table`` ({columns, rows}) is what STUDIES.md and the dashboard show."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if status:
        res["status"] = status
    if t0 is not None:
        res["wall_seconds"] = round(time.time() - t0, 1)
    tmp = out_dir / (filename + ".tmp")
    tmp.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    tmp.replace(out_dir / filename)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")
    return out_dir / filename
