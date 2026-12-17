"""Test 5: how long does a promoted adapter take to reach the server, over many promotions (not one)?

Reads the raw files of a finished live run (``live/adapter_history.json`` and ``live/client.jsonl``; the run itself is the Kafka stage of the clean-stream test, with
the policy that promotes every candidate publishing, so one run yields 20+ promotions). Per promotion:
    transport   publish start -> the server has the whole adapter assembled     (t_assembled - t_publish_start)
    load        assembled -> the new adapter is the one answering requests      (t_applied - t_assembled)
    end_to_end  publish start -> applied                                        (t_applied - t_publish_start)
    first_answer  publish start -> the first client answer that names the new version
and the effect on the client: answer latency while a swap is under way vs in steady state.

Declared before any run (docs/ImplementationPlan/06_Credibility_Tests.md): PASS needs >= 20 promotions, p95 end_to_end <= 15 s, no failed client request, and the
live run's own delivery checks V0-V7 all passing. The p95 limit is a threshold for this adapter size on one GPU; it is not a claim about other sizes or networks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from infinitune.credibility import common as K

KIND = "propagation"
FILENAME = "propagation_result.json"
MIN_PROMOTIONS = 20
P95_LIMIT_S = 15.0
SWAP_PAD_S = 2.0


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()] if path.is_file() else []


def pct(values: Sequence[float], q: float) -> Optional[float]:
    return float(np.percentile(np.asarray(values, dtype=float), q)) if len(values) else None


def stats(values: Sequence[float]) -> Dict[str, Any]:
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"n": 0, "p50": None, "p95": None, "max": None, "mean": None}
    return {"n": len(v), "p50": pct(v, 50), "p95": pct(v, 95), "max": max(v), "mean": float(np.mean(v))}


def per_promotion(history: Dict[str, Any], client: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per promotion that the server applied (history entries with all three timestamps)."""
    rows = []
    answers = sorted((c for c in client if c.get("status") == 200 and c.get("t") is not None), key=lambda c: c["t"])
    for h in sorted(history.get("history", []), key=lambda e: e.get("t_publish_start") or 0):
        t0, ta, tp = h.get("t_publish_start"), h.get("t_assembled"), h.get("t_applied")
        if None in (t0, ta, tp):
            continue
        first = next((c["t"] for c in answers if c.get("version_header") == h["version"] and c["t"] >= t0), None)
        rows.append({"version": h["version"], "seq": h.get("seq"), "transport_s": ta - t0, "load_s": tp - ta, "end_to_end_s": tp - t0,
                     "first_answer_s": (first - t0) if first is not None else None, "t_publish_start": t0, "t_applied": tp})
    return rows


def latency_during_swaps(rows: Sequence[Dict[str, Any]], client: Sequence[Dict[str, Any]], pad: float = SWAP_PAD_S) -> Dict[str, Any]:
    """Answer latency of requests that overlap a loading phase (assembled .. applied, padded) vs all other answers."""
    spans = [(r["t_publish_start"] + r["transport_s"] - pad, r["t_applied"] + pad) for r in rows]
    during, steady = [], []
    for c in client:
        if c.get("status") != 200 or c.get("latency_ms") is None or c.get("t") is None:
            continue
        end = c["t"]
        start = end - c["latency_ms"] / 1000.0
        (during if any(start <= hi and end >= lo for lo, hi in spans) else steady).append(float(c["latency_ms"]))
    return {"during_swap_ms": stats(during), "steady_ms": stats(steady), "pad_s": pad}


def analyze_run(live_dir: Path, verification_path: Optional[Path] = None) -> Dict[str, Any]:
    hist_p = live_dir / "adapter_history.json"
    if not hist_p.is_file():
        return {"available": False, "why": f"{hist_p} is missing"}
    history = json.loads(hist_p.read_text(encoding="utf-8"))
    client = _jsonl(live_dir / "client.jsonl")
    rows = per_promotion(history, client)
    failed = sum(1 for c in client if c.get("status") != 200)
    ver = None
    vp = verification_path or live_dir / "verification.json"
    if vp.is_file():
        v = json.loads(vp.read_text(encoding="utf-8")).get("verdict", {})
        ver = {"passed": v.get("passed"), "checks": [{"id": c["id"], "ok": c["ok"]} for c in v.get("checks", [])]}
    frames = json.loads((live_dir / "topic_frames.json").read_text(encoding="utf-8")) if (live_dir / "topic_frames.json").is_file() else []
    sizes = [f.get("bytes") or f.get("size") for f in frames if isinstance(f, dict)]
    sizes = [x for x in sizes if isinstance(x, (int, float))]
    out = {"available": True, "n_promotions": len(rows), "per_promotion": rows, "client_requests": len(client), "client_failed": failed, "verification": ver,
           "end_to_end_s": stats([r["end_to_end_s"] for r in rows]), "transport_s": stats([r["transport_s"] for r in rows]), "load_s": stats([r["load_s"] for r in rows]),
           "first_answer_s": stats([r["first_answer_s"] for r in rows]), "answer_latency": latency_during_swaps(rows, client),
           "largest_topic_record_bytes": int(max(sizes)) if sizes else None}
    p95 = out["end_to_end_s"]["p95"]
    out["rules"] = {"enough_promotions": {"ok": len(rows) >= MIN_PROMOTIONS, "need": MIN_PROMOTIONS, "have": len(rows)},
                    "p95_end_to_end": {"ok": p95 is not None and p95 <= P95_LIMIT_S, "limit_s": P95_LIMIT_S, "have": p95},
                    "no_failed_requests": {"ok": failed == 0, "failed": failed},
                    "delivery_checks": {"ok": bool(ver and ver["passed"]), "have": None if ver is None else ver["passed"]}}
    out["passed"] = all(r["ok"] for r in out["rules"].values())
    return out


def render_report(a: Dict[str, Any], run_label: str) -> str:
    if not a.get("available"):
        return f"NOT RUN: {a.get('why')}"
    f = lambda x: "-" if x is None else f"{x:.2f}"
    rows = [[name, a[key]["n"], f(a[key]["p50"]), f(a[key]["p95"]), f(a[key]["max"])] for name, key in
            (("publish start -> assembled (transport)", "transport_s"), ("assembled -> applied (load)", "load_s"), ("publish start -> applied (end to end)", "end_to_end_s"),
             ("publish start -> first answer with the new version", "first_answer_s"))]
    lat = a["answer_latency"]
    L = [f"# Adapter propagation over {a['n_promotions']} promotions ({run_label})", "",
         f"Verdict against the rules declared in advance: **{'PASS' if a['passed'] else 'FAIL'}**. " + "; ".join(f"{k}: {'ok' if v['ok'] else 'NOT MET'}" for k, v in a["rules"].items()) + ".", "",
         K.md_table(["phase (seconds)", "n", "p50", "p95", "max"], rows), "",
         f"Client answers: {a['client_requests']} requests, {a['client_failed']} failed. Answer latency (ms), requests overlapping a swap vs steady: "
         f"p50 {f(lat['during_swap_ms']['p50'])} vs {f(lat['steady_ms']['p50'])}, p95 {f(lat['during_swap_ms']['p95'])} vs {f(lat['steady_ms']['p95'])} "
         f"(n = {lat['during_swap_ms']['n']} vs {lat['steady_ms']['n']}).", "",
         f"Largest record on the weights topic: {a['largest_topic_record_bytes']} bytes.", "",
         "Scope: one model size, one GPU, a broker on the same machine. This measures the pipeline's own time (assemble, verify, load), not a wide-area network."]
    return "\n".join(L)


def run(live_dir: Path, out_dir: Path, *, label: str = "") -> Dict[str, Any]:
    t0 = time.time()
    a = analyze_run(live_dir)
    res = K.new_result(KIND, "propagation_latency", config={"live_dir": str(live_dir), "min_promotions": MIN_PROMOTIONS, "p95_limit_s": P95_LIMIT_S, "swap_pad_s": SWAP_PAD_S})
    res.update(a)
    if a.get("available"):
        res["summary_table"] = {"columns": ["phase (seconds)", "p50", "p95", "max"],
                                "rows": [[n, f"{a[k]['p50']:.2f}" if a[k]["p50"] is not None else "-", f"{a[k]['p95']:.2f}" if a[k]["p95"] is not None else "-",
                                          f"{a[k]['max']:.2f}" if a[k]["max"] is not None else "-"] for n, k in (("transport", "transport_s"), ("load", "load_s"), ("end to end", "end_to_end_s"))]}
    K.write_result(out_dir, FILENAME, res, render_report(a, label or str(live_dir)), status=K.STATUS_OK if a.get("available") else K.STATUS_NOT_RUN, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Analyse the adapter propagation of a finished live run")
    ap.add_argument("--live", required=True, help="the run's live/ folder (adapter_history.json, client.jsonl)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = run(Path(a.live), Path(a.out))
    print(render_report(res, a.live))
    return 0


if __name__ == "__main__":
    sys.exit(main())
