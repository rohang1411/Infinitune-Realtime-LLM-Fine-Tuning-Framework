"""Test 8, step 1 (CPU, minutes): can HuffPost support a test of damage that only the anchor can see?

The first two gate-stream experiments injected damage that the fresh window also saw, so they could not show what the anchor adds. Test 8's damage (``anchor_era_rotate``)
teaches a wrong label for the category most over-represented before 2014. That can only be invisible to the fresh window if the category is much rarer in the fresh set than
in the anchor set. This module prepares the streams with ``--plan anchor_only`` and reads ``anchor_visibility`` from the manifest.

Rule, written before any run (docs/ImplementationPlan/07_Credibility_Tests.md, test 8): POSSIBLE if the anchor share is at least 3 times the fresh share AND at least 0.10;
otherwise NOT POSSIBLE ON THIS DATA, and the GPU experiment is not built or run.

    python -m infinitune.credibility.anchor_check --out DIR [--raw News_Category_Dataset_v3.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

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
    f = lambda x: "-" if x is None else f"{x:.3f}"
    res["summary_table"] = {"columns": ["damaged category", "anchor share", "fresh share", "monitor share", "anchor / fresh", "verdict"],
                            "rows": [[vis["category"], f(vis["anchor"]), f(vis["fresh"]), f(vis["monitor"]), "-" if vis["anchor_to_fresh_ratio"] is None else f"{vis['anchor_to_fresh_ratio']:.1f}", res["verdict"]]]}
    md = ["# Test 8 check: can HuffPost support anchor-only damage?", "",
          K.md_table(res["summary_table"]["columns"], res["summary_table"]["rows"]), "",
          f"Rule, written in advance: POSSIBLE if the anchor share is at least {MIN_ANCHOR_SHARE} and at least {MIN_RATIO:g} times the fresh share. "
          "A consistent wrong label on that category can cost each held-out set at most about its share, so the ratio bounds how much more the anchor can see than the fresh window.",
          f"Category rule: {choice.get('rule')}.", f"Raw file sha256 {man.get('raw_sha256')}."]
    K.write_result(out_dir, FILENAME, res, "\n".join(md) + "\n", status=K.STATUS_OK, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Test 8 check: anchor-only damage visibility on HuffPost (CPU)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--raw", help="News_Category_Dataset_v3.json (default: an uploaded file in /content, else the Hugging Face mirror)")
    a = ap.parse_args(argv)
    res = run(Path(a.out), raw=Path(a.raw) if a.raw else None)
    print(json.dumps({"verdict": res.get("verdict"), "visibility": res.get("visibility"), "reason": res.get("reason")}, indent=2))
    return 0 if res.get("status") == K.STATUS_OK else 1


if __name__ == "__main__":
    sys.exit(main())
