"""Test 8, step 1 (CPU, minutes): can HuffPost support a test of damage that only the anchor can see?

The first two gate-stream experiments injected damage that the fresh window also saw, so they could not show what the anchor adds. Test 8's damage (``anchor_era_rotate``)
teaches a wrong label for the category most over-represented before 2014. That can only be invisible to the fresh window if the category is much rarer in the fresh set than
in the anchor set. This module prepares the streams with ``--plan anchor_only`` and reads ``anchor_visibility`` from the manifest.

Rule, written before any run (docs/ImplementationPlan/07_Credibility_Tests.md, test 8): POSSIBLE if the anchor share is at least 3 times the fresh share AND at least 0.10;
otherwise NOT POSSIBLE ON THIS DATA, and the GPU experiment is not built or run.

    python -m infinitune.credibility.anchor_check --out DIR [--raw News_Category_Dataset_v3.json]

The raw file is not needed when a gate-stream results zip exists: it holds the held-out sets and ``prep_manifest.json``, and the training counts per category and year follow by
subtraction. ``--saved`` reads those, checks the files against the hashes in the manifest, and with ``--checks checks.jsonl`` (the stream clock at every gate check) also reports the
category's share of the fresh WINDOW the gate would really score. That second table is extra information: it never changes the verdict.

    python -m infinitune.credibility.anchor_check --out DIR --saved <results>/data --checks <results>/runs/seed_42/gate/checks.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infinitune.credibility import common as K

KIND = "anchor_check"
FILENAME = "anchor_check_result.json"
MIN_RATIO, MIN_ANCHOR_SHARE = 3.0, 0.10


def decide(vis: Dict[str, Any]) -> str:
    a, ratio = vis.get("anchor"), vis.get("anchor_to_fresh_ratio")
    if a is None:
        return "NOT RUN"
    ok = a >= MIN_ANCHOR_SHARE and (ratio is None or ratio >= MIN_RATIO)        # ratio None = the category is absent from the fresh set: the strongest case
    return "POSSIBLE" if ok else "NOT POSSIBLE ON THIS DATA"


def _write(out_dir: Path, res: Dict[str, Any], t0: float) -> None:
    vis, choice = res["visibility"], res["category_choice"]
    f = lambda x: "-" if x is None else f"{x:.3f}"
    res["summary_table"] = {"columns": ["damaged category", "anchor share", "fresh share", "monitor share", "anchor / fresh", "verdict"],
                            "rows": [[vis["category"], f(vis["anchor"]), f(vis["fresh"]), f(vis["monitor"]), "-" if vis["anchor_to_fresh_ratio"] is None else f"{vis['anchor_to_fresh_ratio']:.1f}", res["verdict"]]]}
    md = ["# Test 8 check: can HuffPost support anchor-only damage?", "",
          K.md_table(res["summary_table"]["columns"], res["summary_table"]["rows"]), "",
          f"Rule, written in advance: POSSIBLE if the anchor share is at least {MIN_ANCHOR_SHARE} and at least {MIN_RATIO:g} times the fresh share. "
          "A consistent wrong label on that category can cost each held-out set at most about its share, so the ratio bounds how much more the anchor can see than the fresh window.",
          f"Category rule: {choice.get('rule')}.", f"Raw file sha256 {res.get('raw_sha256')}."]
    if res.get("window_shares"):
        md += ["", "## What the gate would score at the damaged checks (extra information, does not change the verdict)", "",
               K.md_table(["step", "stream date", "anchor share", "fresh-window share", "anchor / fresh window", "share of the next six months"],
                          [[w["step"], w["clock"], f(w["anchor"]), f(w["fresh_window"]), "-" if w["anchor_to_fresh_window_ratio"] is None else f"{w['anchor_to_fresh_window_ratio']:.1f}",
                            f(w["next_six_months"])] for w in res["window_shares"]]), "",
               "The rule compares the anchor with the whole fresh POOL (2012-2017), which includes the old era. The gate scores only the most recent rows of that pool."]
    K.write_result(out_dir, FILENAME, res, "\n".join(md) + "\n", status=K.STATUS_OK, t0=t0)


def run(out_dir: Path, *, raw: Optional[Path] = None, work: Optional[Path] = None, prep_kw: Optional[Dict[str, Any]] = None, log=print) -> Dict[str, Any]:
    from infinitune.streaming import prep as R
    t0 = time.time()
    out_dir = Path(out_dir)
    work = Path(work or out_dir / "prep_anchor_only")
    res = K.new_result(KIND, "anchor_only_visibility", config={"rule": {"min_anchor_to_fresh_ratio": MIN_RATIO, "min_anchor_share": MIN_ANCHOR_SHARE}, "plan": "anchor_only"})
    try:
        if raw is None:
            from infinitune.streaming.fetch import fetch_raw
            src = fetch_raw(work / "raw", log=log)
            raw = Path(src["path"])
            res["raw_source"] = {k: src.get(k) for k in ("source", "bytes", "sha256", "rows")}
        man = R.prepare(raw, work, plan="anchor_only", log=log, **(prep_kw or {}))
    except Exception as exc:                                        # noqa: BLE001 - recorded, never replaced by a guess
        res.update({"verdict": "NOT RUN", "reason": f"{type(exc).__name__}: {exc}"})
        K.write_result(out_dir, FILENAME, res, f"# Test 8 check: anchor-only damage\n\nNOT RUN: {res['reason']}\n", status=K.STATUS_ERROR, t0=t0)
        return res
    vis = man["anchor_visibility"]
    side = json.loads((work / "streams" / f"main_seed{man['seeds'][0]}.injections.json").read_text(encoding="utf-8"))
    choice = (side["windows"][0] if side.get("windows") else {}).get("category_choice", {})
    res.update({"visibility": vis, "category_choice": choice, "raw_sha256": man.get("raw_sha256"), "pool_sizes": man.get("pool_sizes"), "verdict": decide(vis)})
    _write(out_dir, res, t0)
    return res


def train_counts(man: Dict[str, Any], sets: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[Tuple[str, str], int]:
    """(category, year) -> training rows: every deduplicated row minus the held-out ones. Includes the few rows later dropped as near-duplicates (4 in the real release)."""
    out = {(c, y): int(n) for c, years in man["year_counts"].items() for y, n in years.items()}
    for rows in sets.values():
        for r in rows:
            out[r["target"], r["date"][:4]] -= 1
    if min(out.values()) < 0 or sum(out.values()) != man["pool_sizes"]["train"]:
        raise ValueError("the saved held-out sets do not fit the manifest's year counts")
    return out


def window_shares(category: str, sets: Dict[str, Sequence[Dict[str, Any]]], clocks: Dict[int, str], specs: Sequence[Any], every_k_steps: int) -> List[Dict[str, Any]]:
    """The category's share of what the gate and the users see at the checks that end inside each planned damage window."""
    from infinitune.streaming import pools as P
    share = lambda rows: sum(1 for r in rows if r["target"] == category) / len(rows) if rows else None        # noqa: E731
    a = share(sets["anchor"])
    out = []
    for sp in specs:
        for step in range(sp.start_step + every_k_steps, sp.start_step + sp.n_steps + 1, every_k_steps):
            fresh, _ = P.fresh_window(sets["fresh"], clocks[step])
            mon, _ = P.monitor_window(sets["monitor"], clocks[step])
            f = share(fresh)
            out.append({"step": step, "clock": clocks[step], "anchor": a, "fresh_window": f, "n_fresh_window": len(fresh), "anchor_to_fresh_window_ratio": a / f if f else None,
                        "next_six_months": share(mon), "n_next_six_months": len(mon)})
    return out


def run_saved(out_dir: Path, data_dir: Path, *, checks: Optional[Path] = None) -> Dict[str, Any]:
    from infinitune.streaming import injections as J
    from infinitune.streaming import pools as P
    from infinitune.streaming.prep import ANCHOR_ONLY_PLAN
    t0 = time.time()
    data_dir = Path(data_dir)
    res = K.new_result(KIND, "anchor_only_visibility", config={"rule": {"min_anchor_to_fresh_ratio": MIN_RATIO, "min_anchor_share": MIN_ANCHOR_SHARE}, "plan": "anchor_only", "source": "saved held-out sets"})
    try:
        man = json.loads((data_dir / "prep_manifest.json").read_text(encoding="utf-8"))
        sets = {}
        for n in ("anchor", "fresh", "monitor"):
            f = data_dir / "eval_sets" / f"{n}.jsonl"
            if P.file_sha256(f) != man["files"][f"eval_sets/{n}.jsonl"]["sha256"]:
                raise ValueError(f"{f.name} does not match the hash in prep_manifest.json")
            sets[n] = P.read_jsonl(f)
        rows = [{"date": f"{y}-06-30", "target": c} for (c, y), n in train_counts(man, sets).items() for _ in range(n)]      # only the year matters to the category rule
        cat, choice = J.old_era_category(rows, man["labels"])
        vis = {"category": cat, **J.anchor_visibility(cat, sets)}
        windows = None
        if checks:
            clocks = {int(r["step"]): r["clock"] for r in P.read_jsonl(Path(checks))}
            specs = J.default_schedule(man["eval_start_step"], man["n_eval_steps"], man["every_k_steps"], ANCHOR_ONLY_PLAN)
            windows = window_shares(cat, sets, clocks, specs, man["every_k_steps"])
    except Exception as exc:                                        # noqa: BLE001 - recorded, never replaced by a guess
        res.update({"verdict": "NOT RUN", "reason": f"{type(exc).__name__}: {exc}"})
        K.write_result(out_dir, FILENAME, res, f"# Test 8 check: anchor-only damage\n\nNOT RUN: {res['reason']}\n", status=K.STATUS_ERROR, t0=t0)
        return res
    res.update({"visibility": vis, "category_choice": choice, "raw_sha256": man.get("raw_sha256"), "pool_sizes": man.get("pool_sizes"), "verdict": decide(vis), "window_shares": windows})
    _write(out_dir, res, t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Test 8 check: anchor-only damage visibility on HuffPost (CPU)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", help="News_Category_Dataset_v3.json (default: an uploaded file in /content, else the Hugging Face mirror)")
    ap.add_argument("--saved", help="data folder of a gate-stream results zip (prep_manifest.json and eval_sets/); no raw file needed")
    ap.add_argument("--checks", help="with --saved: a gate checks.jsonl of the same data, for the fresh-window shares")
    a = ap.parse_args(argv)
    if a.saved:
        res = run_saved(Path(a.out), Path(a.saved), checks=Path(a.checks) if a.checks else None)
    else:
        res = run(Path(a.out), raw=Path(a.raw) if a.raw else None)
    print(json.dumps({"verdict": res.get("verdict"), "visibility": res.get("visibility"), "reason": res.get("reason")}, indent=2))
    return 0 if res.get("status") == K.STATUS_OK else 1


if __name__ == "__main__":
    sys.exit(main())
