"""Hand a file to the browser while the notebook cell is still running, and learn whether it arrived.

``google.colab.files.download`` cannot do that. It sends the file over a kernel "comm", and Colab's kernel (ipykernel 6.17) only answers comm messages between cells, so during a
long cell nothing is transferred until the cell ends. ``output.eval_js`` uses the kernel's input channel instead, which is served while a cell runs (the upload dialog works that
way). The file is sent in base64 pieces; every piece is acknowledged with the number of bytes received so far, and the last call checks the size before the browser saves it.

What an acknowledgement proves: the browser holds the complete file and was told to save it. Whether the browser's own settings then allowed the save cannot be seen from here.
"""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

CHUNK = 1 << 20
_JS_ADD = ("(() => { const w = window; w.__inf = w.__inf || {}; if (%(first)s) w.__inf = {[%(id)s]: {p: [], n: 0}}; const d = w.__inf[%(id)s]; if (!d) return -1;"
           " const s = atob(%(data)s); const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); d.p.push(a); d.n += a.length; return d.n; })()")
_JS_SAVE = ("(() => { const d = (window.__inf || {})[%(id)s]; if (!d || d.n !== %(size)d) return -1; const a = document.createElement('a');"
            " const u = URL.createObjectURL(new Blob(d.p, {type: 'application/zip'})); a.href = u; a.download = %(name)s; document.body.appendChild(a); a.click(); a.remove();"
            " setTimeout(() => URL.revokeObjectURL(u), 120000); const n = d.n; window.__inf = {}; return n; })()")


def _colab_eval() -> Optional[Callable[..., Any]]:
    try:
        from google.colab import output           # type: ignore
        return output.eval_js
    except ImportError:
        return None


def send(path: Path, *, eval_js: Optional[Callable[..., Any]] = None, timeout_s: float = 30.0, max_s: float = 900.0) -> bool:
    """True when the browser confirmed the whole file. False when there is no browser (tab closed, not Colab) or it stopped answering; the file on this machine is untouched.
    Never raises, except KeyboardInterrupt."""
    ev = eval_js or _colab_eval()
    if ev is None:
        return False
    path = Path(path)
    t0 = time.time()
    try:
        size, sent, fid = path.stat().st_size, 0, json.dumps(f"{path.name}:{t0}")
        with path.open("rb") as fh:
            while True:
                piece = fh.read(CHUNK)
                if not piece:
                    break
                got = ev(_JS_ADD % {"first": "true" if sent == 0 else "false", "id": fid, "data": json.dumps(base64.b64encode(piece).decode("ascii"))}, timeout_sec=timeout_s)
                sent += len(piece)
                if got != sent or time.time() - t0 > max_s:          # no answer in time, or the page was reloaded and lost the first pieces
                    return False
        return ev(_JS_SAVE % {"id": fid, "size": size, "name": json.dumps(path.name)}, timeout_sec=timeout_s) == size
    except KeyboardInterrupt:
        raise
    except Exception as exc:                                          # noqa: BLE001 - a failed download must never stop a run
        print(f"[save] the browser download failed ({type(exc).__name__}: {exc})", flush=True)
        return False
