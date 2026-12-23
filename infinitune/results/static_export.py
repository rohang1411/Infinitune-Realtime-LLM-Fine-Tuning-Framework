"""One self-contained HTML file of the Results page: the same page the service serves, with its CSS, scripts and the data bundle
inlined, so it opens from disk (file://) or as an e-mail attachment with no server. Data is embedded as JSON in a
``<script type="application/json">`` block (never executed) with ``<`` escaped, so no value from a result file can close the tag."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Dict

STATIC = Path(__file__).resolve().parents[1] / "service" / "static"


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, default=str, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


#: in the saved copy of the new page, an unrecognised table bigger than this is left out and named
GENERIC_CAP_BYTES = 200_000


def _saved(bundle: Dict[str, Any]) -> Dict[str, Any]:
    tables = {}
    for name, table in bundle["tables"].items():
        big = table.get("generic") and len(json.dumps(table["rows"], default=str)) > GENERIC_CAP_BYTES
        tables[name] = {**table, "n_rows": len(table["rows"])}
        if big:
            del tables[name]["rows"]
    return {**{k: v for k, v in bundle.items() if k != "registry"}, "tables": tables}


def render_static(bundle: Dict[str, Any], page: str = "results.html") -> str:
    if page == "results2.html":
        bundle = _saved(bundle)
    html = (STATIC / page).read_text(encoding="utf-8")

    def font(m: "re.Match[str]") -> str:
        # the served page keeps the file; the one-file copy has no policy header, so a data: address works there
        return 'url("data:font/woff2;base64,' + base64.b64encode((STATIC / m.group(1)).read_bytes()).decode("ascii") + '")'

    def css(m: "re.Match[str]") -> str:
        return "<style>\n" + re.sub(r'url\("([\w.-]+\.woff2)"\)', font, (STATIC / m.group(1)).read_text(encoding="utf-8")) + "\n</style>"

    def js(m: "re.Match[str]") -> str:
        code = (STATIC / m.group(1)).read_text(encoding="utf-8").replace("</script", "<\\/script")
        return "<script>\n" + code + "\n</script>"

    html = re.sub(r'<link rel="stylesheet" href="/static/([\w.-]+)">', css, html)
    data = f'<script type="application/json" id="results-data">{_safe_json(bundle)}</script>'
    html = html.replace("<!--RESULTS-DATA-->", data)
    html = re.sub(r'<script src="/static/([\w.-]+)"></script>', js, html)
    return html


def write_static(bundle: Dict[str, Any], out: Path, page: str = "results.html") -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_static(bundle, page), encoding="utf-8")
    return out
