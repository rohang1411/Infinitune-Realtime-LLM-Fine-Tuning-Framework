"""Prepare the HuffPost News Category stream experiment from the raw file.

    python -m infinitune.streaming.prep --raw data.json --out data/gate_stream [--seeds 42 43 44] [--k 100]

Writes (all hashed in ``prep_manifest.json``):
    eval_sets/          fresh.jsonl, anchor.jsonl, monitor.jsonl, manifest.json   (shared by every seed and arm; never altered by injections)
    streams/main_seed<S>.jsonl (+ .injections.json)   training stream 2012-2017, damage injected in the evaluation segment
    streams/calib.jsonl        (+ .injections.json)   training stream 2012-2013 for the record-only calibration run

Everything here is deterministic given the raw file, the seeds and the settings, and nothing reads the network.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from infinitune.streaming import injections as J
from infinitune.streaming import pools as P

FIRST_YEAR, LAST_YEAR, RULE_LAST_YEAR = 2012, 2017, 2018        # Wild-Time picks categories present in every year 2012-2018
N_CLASSES = 11
EVAL_START = "2014-01-01"
CALIB_END = "2013-12-31"
MAIN_PLAN = (("rotate60", 0.20), ("single_shuffled", 0.50), ("rotate60", 0.78))
ANCHOR_ONLY_PLAN = (("anchor_era_rotate", 0.30), ("anchor_era_rotate", 0.70))   # test 8: damage aimed at what only the anchor holds (old-era category)
PLANS = {"main": MAIN_PLAN, "anchor_only": ANCHOR_ONLY_PLAN}
CALIB_PLAN = (("rotate60", 0.22), ("single_shuffled", 0.58))      # the calibration stream is only ~790 steps: two 200-step windows must fit with a gap to observe recovery


def read_raw(path: Any) -> List[Dict[str, Any]]:
    """JSON lines (the Kaggle / Hugging Face release) or a JSON array. Anything unreadable is an error naming the line."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"{p}: expected a JSON array of objects")
        return data
    rows = []
    for i, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            rows.append(json.loads(ln))
        except ValueError as exc:
            raise ValueError(f"{p}: line {i} is not JSON ({exc})") from exc
    return rows


def to_records(raw: Sequence[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Normalise raw rows to {id, date, input, target}. Rows missing a headline, category or parsable date are counted and dropped."""
    out, bad = [], Counter()
    for r in raw:
        head, cat, day = r.get("headline"), r.get("category"), r.get("date")
        if not isinstance(head, str) or not head.strip():
            bad["no_headline"] += 1
            continue
        if not isinstance(cat, str) or not cat.strip():
            bad["no_category"] += 1
            continue
        try:
            rec = P.make_record(head, cat.strip(), day)
        except (ValueError, TypeError):
            bad["bad_date"] += 1
            continue
        out.append(rec)
    return out, dict(bad)


def choose_categories(records: Sequence[Dict[str, Any]], n_classes: int = N_CLASSES) -> tuple[List[str], Dict[str, Any]]:
    """Wild-Time's rule: categories present in every year 2012-2018. If that is not exactly ``n_classes`` (the Hugging Face copy is a later
    release than the one Wild-Time used), fall back, loudly and in a recorded way, to the ``n_classes`` most frequent categories present
    in every year 2012-2017. The rule that was used is written to the manifest and printed."""
    per_year: Dict[str, Counter] = defaultdict(Counter)
    for r in records:
        per_year[r["target"]][P.parse_date(r["date"]).year] += 1
    full = sorted(c for c, yc in per_year.items() if all(yc[y] > 0 for y in range(FIRST_YEAR, RULE_LAST_YEAR + 1)))
    info: Dict[str, Any] = {"wild_time_rule_categories": full, "n_wild_time_rule": len(full)}
    if len(full) == n_classes:
        info["rule_used"] = "wild_time_present_every_year_2012_2018"
        return full, info
    present = [c for c, yc in per_year.items() if all(yc[y] > 0 for y in range(FIRST_YEAR, LAST_YEAR + 1))]
    present.sort(key=lambda c: (-sum(per_year[c][y] for y in range(FIRST_YEAR, LAST_YEAR + 1)), c))
    if len(present) < n_classes:
        raise ValueError(f"only {len(present)} categories are present in every year {FIRST_YEAR}-{LAST_YEAR}; need {n_classes}. "
                         f"Found: {sorted(present)}. This changes the experiment, so it is not decided here: report it.")
    chosen = sorted(present[:n_classes])
    info["rule_used"] = f"fallback_top{n_classes}_by_count_present_every_year_{FIRST_YEAR}_{LAST_YEAR}"
    info["WARNING"] = (f"Wild-Time's rule gave {len(full)} categories, not {n_classes}; the {n_classes} most frequent categories present in every year "
                       f"{FIRST_YEAR}-{LAST_YEAR} were used instead. State this in the report.")
    return chosen, info


def year_counts(records: Sequence[Dict[str, Any]], labels: Sequence[str]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Counter] = {lab: Counter() for lab in labels}
    for r in records:
        out[r["target"]][str(P.parse_date(r["date"]).year)] += 1
    return {k: dict(sorted(v.items())) for k, v in out.items()}


def prepare(raw_path: Any, out_dir: Any, *, seeds: Sequence[int] = (42, 43, 44), calib_seed: int = 0, every_k_steps: int = 100,
            records_per_step: int = 16, near_dup_threshold: float = 0.8, categories: Optional[Sequence[str]] = None,
            min_anchor_rows: int = 600, min_fresh_rows: int = 600, plan: str = "main", log=print) -> Dict[str, Any]:
    out = Path(out_dir)
    (out / "streams").mkdir(parents=True, exist_ok=True)
    raw = read_raw(raw_path)
    recs, bad = to_records(raw)
    log(f"raw rows {len(raw)}, usable {len(recs)}, dropped {bad}")
    if categories:
        labels, cat_info = sorted(categories), {"rule_used": "explicit_list_from_caller"}
    else:
        labels, cat_info = choose_categories(recs)
    if "WARNING" in cat_info:
        log("WARNING: " + cat_info["WARNING"])
    log(f"categories ({len(labels)}): {labels} [{cat_info['rule_used']}]")
    window = [r for r in recs if r["target"] in set(labels) and FIRST_YEAR <= P.parse_date(r["date"]).year <= LAST_YEAR]
    deduped, dd = P.dedupe(window)
    log(f"window {FIRST_YEAR}-{LAST_YEAR}: {len(window)} rows -> {len(deduped)} after dedupe {dd}")
    rules = P.PoolRules()
    pools = P.split_pools(deduped, rules)
    held = pools["fresh"] + pools["anchor"] + pools["monitor"]
    train, nd = P.drop_near_duplicates(pools["train"], held, threshold=near_dup_threshold)
    log(f"pools: " + ", ".join(f"{k}={len(v)}" for k, v in pools.items()) + f"; near-duplicate removal {nd}")
    for name in ("fresh", "anchor", "monitor"):
        if not pools[name]:
            raise ValueError(f"the {name} pool is empty; the data does not look like the expected HuffPost release")
    if len(pools["anchor"]) < min_anchor_rows or len(pools["fresh"]) < min_fresh_rows:
        raise ValueError(f"the anchor pool has {len(pools['anchor'])} rows and the fresh pool {len(pools['fresh'])}; the gate needs at least 500 in each set "
                         f"and a margin above that ({min_anchor_rows} / {min_fresh_rows}) so one dropped duplicate cannot make every decision 'insufficient_rows'. "
                         "Check that the raw file is the full release.")
    ids = [set(r["id"] for r in pools[n]) for n in ("fresh", "anchor", "monitor")] + [set(r["id"] for r in train)]
    for i in range(4):
        for j in range(i + 1, 4):
            if ids[i] & ids[j]:
                raise ValueError("pools overlap; refusing to write them")

    if plan not in PLANS:
        raise ValueError(f"unknown injection plan {plan!r}; known: {sorted(PLANS)}")
    sets_dir = out / "eval_sets"
    cat_counts = {n: dict(Counter(r["target"] for r in pools[n])) for n in ("fresh", "anchor", "monitor")}
    set_manifest = P.write_eval_sets(sets_dir, fresh=pools["fresh"], anchor=pools["anchor"], monitor=pools["monitor"], labels=labels,
                                     extra={"pool_rules": rules.to_dict(), "category_info": cat_info, "category_counts": cat_counts})

    n_before_eval = sum(1 for r in train if r["date"] < EVAL_START)
    n_eval_rows = len(train) - n_before_eval
    k_records = every_k_steps * records_per_step
    eval_start_step = (n_before_eval // k_records) * every_k_steps + (every_k_steps if n_before_eval % k_records else 0)   # first check boundary at/after 2014-01-01
    n_eval_steps = len(train) // records_per_step - eval_start_step
    if n_eval_steps < 10 * every_k_steps:
        raise ValueError(f"only {n_eval_steps} steps remain after {EVAL_START}; the injection plan needs a longer evaluation segment")
    files: Dict[str, Any] = {}
    schedules: Dict[str, Any] = {}
    files["streams/train_clean.jsonl"] = {"sha256": P.write_jsonl(out / "streams" / "train_clean.jsonl", train), "rows": len(train),
                                          "note": "all training rows in date order, no injections (drift probe and audits only)"}
    for seed in seeds:
        stream = J.shuffle_within_day(train, seed)
        specs = J.default_schedule(eval_start_step, n_eval_steps, every_k_steps, PLANS[plan])
        injected, side = J.apply_injections(stream, specs, labels, records_per_step=records_per_step, seed=seed)
        name = f"main_seed{seed}"
        sha = P.write_jsonl(out / "streams" / f"{name}.jsonl", injected)
        (out / "streams" / f"{name}.injections.json").write_text(json.dumps(side, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
        files[f"streams/{name}.jsonl"] = {"sha256": sha, "rows": len(injected), "seed": seed}
        schedules[name] = [vars(s) for s in specs]
    visibility = None
    if plan == "anchor_only":                                       # test 8 validity check, before any GPU time: is the damaged category mostly in the anchor?
        cat, _ = J.old_era_category(train, labels)
        visibility = {"category": cat, **J.anchor_visibility(cat, {n: pools[n] for n in ("anchor", "fresh", "monitor")})}
        log(f"anchor-only damage targets {cat}: anchor share {visibility['anchor']:.3f}, fresh share {visibility['fresh']:.3f}, ratio {visibility['anchor_to_fresh_ratio']}")
    calib_train = [r for r in train if r["date"] <= CALIB_END]
    cstream = J.shuffle_within_day(calib_train, calib_seed)
    c_steps = len(cstream) // records_per_step
    cspecs = J.default_schedule(0, c_steps, every_k_steps, CALIB_PLAN)
    cinj, cside = J.apply_injections(cstream, cspecs, labels, records_per_step=records_per_step, seed=calib_seed)
    sha = P.write_jsonl(out / "streams" / "calib.jsonl", cinj)
    (out / "streams" / "calib.injections.json").write_text(json.dumps(cside, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    files["streams/calib.jsonl"] = {"sha256": sha, "rows": len(cinj), "seed": calib_seed}
    schedules["calib"] = [vars(s) for s in cspecs]
    for f in sorted((out / "streams").glob("*.injections.json")):
        files[f"streams/{f.name}"] = {"sha256": P.file_sha256(f)}
    for n, m in set_manifest["files"].items():
        files[f"eval_sets/{n}"] = m
    files["eval_sets/manifest.json"] = {"sha256": P.file_sha256(sets_dir / "manifest.json")}
    manifest = {
        "kind": "gate_stream_prep_v1", "raw_file": str(raw_path), "raw_sha256": P.file_sha256(raw_path), "raw_rows": len(raw), "dropped_unusable": bad,
        "labels": labels, "category_info": cat_info, "years": [FIRST_YEAR, LAST_YEAR], "dedupe": dd, "near_duplicates": nd,
        "pool_sizes": {k: len(v) for k, v in pools.items()} | {"train_after_near_dup": len(train)}, "pool_rules": rules.to_dict(),
        "train_rows_before_eval": n_before_eval, "train_rows_eval_segment": n_eval_rows, "eval_start": EVAL_START,
        "every_k_steps": every_k_steps, "records_per_step": records_per_step, "eval_start_step": eval_start_step, "n_eval_steps": n_eval_steps,
        "calibration": {"seed": calib_seed, "rows": len(cinj), "steps": c_steps}, "seeds": list(seeds), "injection_schedules": schedules,
        "anchor_ready_after": set_manifest["anchor_ready_after"], "year_counts": year_counts(deduped, labels), "files": files,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "license_note": "Sources disagree: Wild-Time README says CC0; the Hugging Face mirror says cc-by-4.0. The report states both; check the Kaggle page.",
    }
    if plan != "main":                                              # the main-plan manifest stays byte-identical to earlier versions (runs fingerprint it)
        manifest.update({"injection_plan": plan, "anchor_visibility": visibility})
    (out / "prep_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    log(f"wrote {out} ({len(files)} files)")
    return manifest


def verify(out_dir: Any) -> Dict[str, Any]:
    """Re-hash every file named in prep_manifest.json; raises ValueError naming the first that differs."""
    out = Path(out_dir)
    man = json.loads((out / "prep_manifest.json").read_text(encoding="utf-8"))
    for name, meta in man["files"].items():
        p = out / name
        if not p.is_file():
            raise ValueError(f"prepared file missing: {name}")
        if P.file_sha256(p) != meta["sha256"]:
            raise ValueError(f"prepared file {name} does not match prep_manifest.json (it changed after preparation)")
    return man


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--k", type=int, default=100, help="gate interval in optimizer steps")
    ap.add_argument("--records-per-step", type=int, default=16)
    ap.add_argument("--categories", nargs="+", default=None, help="explicit category list (overrides the Wild-Time rule)")
    ap.add_argument("--plan", default="main", choices=sorted(PLANS), help="injection plan: main (the first experiment) or anchor_only (test 8)")
    a = ap.parse_args(argv)
    prepare(a.raw, a.out, seeds=a.seeds, every_k_steps=a.k, records_per_step=a.records_per_step, categories=a.categories, plan=a.plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
