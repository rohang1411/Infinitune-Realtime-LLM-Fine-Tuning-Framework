"""One self-contained HTML file of the Results page: the same page the service serves, with its CSS, scripts and the data bundle
inlined, so it opens from disk (file://) or as an e-mail attachment with no server. Data is embedded as JSON in a
``<script type="application/json">`` block (never executed) with ``<`` escaped, so no value from a result file can close the tag."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict

STATIC = Path(__file__).resolve().parents[1] / "service" / "static"


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, default=str, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_static(bundle: Dict[str, Any]) -> str:
    html = (STATIC / "results.html").read_text(encoding="utf-8")

    def css(m: "re.Match[str]") -> str:
        return "<style>\n" + (STATIC / m.group(1)).read_text(encoding="utf-8") + "\n</style>"

    def js(m: "re.Match[str]") -> str:
        code = (STATIC / m.group(1)).read_text(encoding="utf-8").replace("</script", "<\\/script")
        return "<script>\n" + code + "\n</script>"

    html = re.sub(r'<link rel="stylesheet" href="/static/([\w.-]+)">', css, html)
    data = f'<script type="application/json" id="results-data">{_safe_json(bundle)}</script>'
    html = html.replace("<!--RESULTS-DATA-->", data)
    html = re.sub(r'<script src="/static/([\w.-]+)"></script>', js, html)
    return html


def write_static(bundle: Dict[str, Any], out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_static(bundle), encoding="utf-8")
    return out
