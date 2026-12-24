"""Test 2a: what does a classical baseline score in the SAME harness, on the SAME rows?

The recorded IMDb result (DistilGPT-2 + LoRA 0.918) is compared in the docs with a 4-shot base model at 0.53, which is close to chance, so "+39 points" says little. A bag-of-words
logistic regression got 88.9% on IMDb in 2011. This module trains TF-IDF + logistic regression (regularisation chosen by cross-validation on TRAINING rows only) and scores it on:

  * IMDb: the 1,000 balanced test reviews the benchmark uses (same selection code), after training on the 16,000 rows the DistilGPT-2 run consumed (same data) and on all 25,000
    training reviews; also on the full 25,000-review test split, where the interval is narrow.
  * HuffPost 2012-2017: per-year accuracy of a model trained on 2012 only and on 2016 only (the rows the drift probe used), so the 79.8% to 46.5% drift of the LLM probe has a floor
    that is not an LLM. Needs the prepared data (``<workdir>/data``) of the gate-stream experiment.

No GPU. A few minutes on a laptop CPU. The tuned-model numbers it is compared with are read from ``reports/ledger/runs.jsonl``; nothing is typed in.

    python -m infinitune.credibility.baselines --out reports/credibility/baselines            # IMDb (downloads IMDb through `datasets`)
    python -m infinitune.credibility.baselines --out DIR --huffpost-data /content/gate_stream/data
    python -m infinitune.credibility.baselines --out DIR --imdb-dir aclImdb                    # a local copy of the original folder layout (train|test)/(neg|pos)/*.txt

A local copy has the same reviews as the Hub dataset but not its row order, and the benchmark picks rows by index. So with ``--imdb-dir`` the 1,000 evaluation reviews come from the
recorded predictions (accepted only if their fingerprint equals the ledger's), and "the same 16,000 training rows" becomes three random draws of 16,000, reported as such.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from infinitune.credibility.common import fmt, md_table, new_result, newcombe_diff, wilson, write_result

warnings.filterwarnings("ignore", message=".*deprecated in version 1\\.10.*", category=FutureWarning)      # scikit-learn 1.10 renames C; the older releases on Colab use C

KIND = "baselines"
FILENAME = "baselines_result.json"
C_GRID = (1.0, 4.0, 16.0)


def tfidf_logreg(train_x: Sequence[str], train_y: Sequence[Any], tests: Dict[str, Tuple[Sequence[str], Sequence[Any]]], *, seed: int = 0, folds: int = 3,
                 c_grid: Sequence[float] = C_GRID, max_features: int = 200_000) -> Dict[str, Any]:
    """Fit on the training rows only. C is picked by ``folds``-fold cross-validated accuracy on those rows; the test sets are never looked at before the fit.
    Returns {"c": chosen C, "cv": {C: accuracy}, "tests": {name: {"pred": [...], "true": [...]}}}."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline

    def make(c: float):
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=max_features, lowercase=True),
                             LogisticRegression(C=c, max_iter=2000))

    y = list(train_y)
    cv: Dict[str, float] = {}
    counts = np.unique(np.asarray(y), return_counts=True)[1]
    k = int(min(folds, counts.min())) if len(counts) else 0
    if len(c_grid) > 1 and k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for c in c_grid:
            cv[str(c)] = float(np.mean(cross_val_score(make(c), list(train_x), y, cv=skf, scoring="accuracy")))
        best = max(c_grid, key=lambda c: (cv[str(c)], -c))
    else:
        best = c_grid[0]
    model = make(best).fit(list(train_x), y)
    out = {name: {"pred": [str(p) for p in model.predict(list(x))], "true": [str(t) for t in ys]} for name, (x, ys) in tests.items()}
    return {"c": best, "cv": cv, "tests": out, "n_train": len(y), "features": int(len(model.steps[0][1].vocabulary_))}


def classification_metrics(pred: Sequence[str], true: Sequence[str]) -> Dict[str, Any]:
    from sklearn.metrics import f1_score, matthews_corrcoef
    n = len(true)
    k = int(sum(p == t for p, t in zip(pred, true)))
    return {"n": n, "accuracy": k / n if n else None, "accuracy_ci95": wilson(k, n), "macro_f1": float(f1_score(true, pred, average="macro")) if n else None,
            "mcc": float(matthews_corrcoef(true, pred)) if n else None}


def tuned_reference(ledger_path: Path, preset: str) -> List[Dict[str, Any]]:
    """The recorded full-size, protocol-v2 core/seed runs of ``preset`` (accuracy, n, seed) from the ledger; ablations and quick runs are excluded."""
    p = Path(ledger_path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        tags = set(e.get("tags") or [])
        if e.get("preset") != preset or e.get("quick") or e.get("status") != "ok" or "protocol-v2" not in tags or not (tags & {"core", "seeds"}) or "ablations" in tags:
            continue
        acc = (e.get("metrics_tuned") or {}).get("accuracy") or {}
        if acc.get("value") is None:
            continue
        out.append({"entry_id": e["entry_id"], "eval_rows_sha": (e.get("config") or {}).get("eval_rows_sha"), "seed": e.get("seed"), "accuracy": acc["value"], "n": e.get("n_eval_rows"), "base_fewshot_accuracy": ((e.get("metrics_base_fewshot") or {}).get("accuracy") or {}).get("value")})
    return sorted(out, key=lambda r: (r["seed"] is None, r["seed"]))


def _imdb_rows(loaders: Optional[Dict[str, Callable]], seed: int):
    """(the 16,000 training rows the benchmark consumed, its 1,000 evaluation rows, all 25,000 training rows, all 25,000 test rows)."""
    from infinitune.bench import tasks as T
    from infinitune.bench.presets import get_preset
    p = get_preset("imdb-distilgpt2")
    train16, ev1000 = T.load_task(p, seed, loaders)
    if loaders and "imdb_full" in loaders:
        full_train, full_test = loaders["imdb_full"]()
    else:
        names = {0: "negative", 1: "positive"}
        full_train = [{"input": r["text"], "label": names[r["label"]]} for r in T._hf(T.IMDB_IDS, "train")]
        full_test = [{"input": r["text"], "label": names[r["label"]]} for r in T._hf(T.IMDB_IDS, "test")]
    return train16, ev1000, full_train, full_test


def recorded_predictions(ledger: Path, entry_id: str) -> Optional[List[Dict[str, Any]]]:
    """The per-review predictions stored with a ledger entry ([{"input", "label", "correct"}] in evaluation order), or None if that run did not keep them."""
    f = Path(ledger).parent / "artifacts" / entry_id / "telemetry" / "predictions.jsonl"
    if not f.is_file():
        return None
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").split("\n") if line.strip()]      # not splitlines(): some reviews hold a raw U+0085
    return [{"input": r["reference"]["input"], "label": r["reference"]["label"], "correct": bool(r["tuned"]["score"])} for r in rows]


def imdb_from_dir(folder: Path, ledger: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(the benchmark's evaluation reviews, all training reviews, all test reviews) from a local copy. Refuses evaluation rows whose fingerprint is not the ledger's
    or that are missing from the local test split."""
    from infinitune.bench.tasks import rows_fingerprint
    names = {"neg": "negative", "pos": "positive"}
    splits = {s: [{"input": f.read_text(encoding="utf-8"), "label": names[d]} for d in ("neg", "pos") for f in sorted((Path(folder) / s / d).glob("*.txt"))] for s in ("train", "test")}
    known = {r["input"]: r["label"] for r in splits["test"]}
    for ref in tuned_reference(ledger, "imdb-distilgpt2"):
        rows = [{"input": r["input"], "label": r["label"]} for r in recorded_predictions(ledger, ref["entry_id"]) or []]
        if rows and rows_fingerprint(rows) == ref["eval_rows_sha"] and all(known.get(r["input"]) == r["label"] for r in rows):
            return rows, splits["train"], splits["test"]
    raise ValueError("no recorded predictions whose evaluation rows match both the ledger fingerprint and the local test split")


def mcnemar(a: Sequence[bool], b: Sequence[bool], z: float = 1.959964) -> Dict[str, Any]:
    """Two systems on the same rows: difference in accuracy (a minus b) with a paired Wald interval, and the exact two-sided McNemar p value."""
    n = len(a)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    d, m = (only_a - only_b) / n, only_a + only_b
    se = math.sqrt(max(m - (only_a - only_b) ** 2 / n, 0.0)) / n
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(only_a, only_b) + 1)) / 2 ** m) if m else 1.0
    return {"diff": d, "ci95": [d - z * se, d + z * se], "only_first_right": only_a, "only_second_right": only_b, "p_exact": p, "n": n, "method": "paired: Wald interval, exact McNemar p"}


def imdb_baseline(*, seed: int = 42, loaders: Optional[Dict[str, Callable]] = None, ledger: Optional[Path] = None, imdb_dir: Optional[Path] = None) -> Dict[str, Any]:
    ledger = Path(ledger) if ledger else Path("reports/ledger/runs.jsonl")
    if imdb_dir:
        import random
        ev1000, full_train, full_test = imdb_from_dir(imdb_dir, ledger)
        trains = {f"lr_random_16000_rows_draw{s}": random.Random(s).sample(full_train, min(16000, len(full_train))) for s in (seed, seed + 1, seed + 2)}
    else:
        train16, ev1000, full_train, full_test = _imdb_rows(loaders, seed)
        trains = {"lr_same_16000_rows": train16}
    trains["lr_all_25000_rows"] = full_train
    xs = lambda rows: [r["input"] for r in rows]          # noqa: E731
    ys = lambda rows: [r["label"] for r in rows]          # noqa: E731
    tests = {"eval_1000": (xs(ev1000), ys(ev1000)), "full_test": (xs(full_test), ys(full_test))}
    fits = {name: tfidf_logreg(xs(rows), ys(rows), tests, seed=seed) for name, rows in trains.items()}
    systems = []
    for name, fit in fits.items():
        for tname, t in fit["tests"].items():
            systems.append({"system": name, "test": tname, "chosen_C": fit["c"], "cv_accuracy_by_C": fit["cv"], "n_train": fit["n_train"], **classification_metrics(t["pred"], t["true"])})
    ref = tuned_reference(ledger, "imdb-distilgpt2")
    comparisons = []
    for r in ref:
        k_t, n_t = int(round(r["accuracy"] * r["n"])), r["n"]
        for s in systems:
            if s["test"] == "eval_1000" and r["n"] == s["n"]:
                k_b = int(round(s["accuracy"] * s["n"]))
                comparisons.append({"tuned_seed": r["seed"], "tuned_accuracy": r["accuracy"], "baseline": s["system"], "baseline_accuracy": s["accuracy"],
                                    "tuned_minus_baseline": newcombe_diff(k_t, n_t, k_b, s["n"]), "note": "same 1,000 rows; independent-sample interval, wider than a paired one"})
    paired = []
    for r in ref:
        saved = recorded_predictions(ledger, r["entry_id"])
        if not saved or [(x["input"], x["label"]) for x in saved] != [(x["input"], x["label"]) for x in ev1000]:
            continue                                                # that run kept no per-review predictions, or was scored on other rows
        for name, fit in fits.items():
            t = fit["tests"]["eval_1000"]
            paired.append({"tuned_seed": r["seed"], "baseline": name, **mcnemar([x["correct"] for x in saved], [p == y for p, y in zip(t["pred"], t["true"])])})
    return {"dataset": "stanfordnlp/imdb", "eval_rows_sha": __import__("infinitune.bench.tasks", fromlist=["x"]).rows_fingerprint(ev1000), "systems": systems, "tuned_reference": ref, "comparisons": comparisons, "paired": paired,
            "rows_source": "local copy; evaluation rows from the recorded predictions, fingerprint equal to the ledger's" if imdb_dir else "benchmark loader"}


def huffpost_baseline(data_dir: Path, *, seed: int = 42, per_year_eval: int = 600, probe_max_rows: int = 5760) -> Dict[str, Any]:
    """Per-year accuracy of TF-IDF + logistic regression trained on 2012 rows only (P1) and 2016 rows only (P2), on the held-out monitor rows, like the drift probe."""
    import random
    from infinitune.streaming import pools as P
    data_dir = Path(data_dir)
    train = P.read_jsonl(data_dir / "streams" / "train_clean.jsonl")
    mon = P.read_jsonl(data_dir / "eval_sets" / "monitor.jsonl")
    by_year = lambda rows, y: [r for r in rows if r["date"].startswith(str(y))]       # noqa: E731
    rng = random.Random(seed)
    n = min(len(by_year(train, 2012)), probe_max_rows)
    p1 = sorted(rng.sample(by_year(train, 2012), n), key=lambda r: (r["date"], r["id"]))
    r16 = by_year(train, 2016)
    if len(r16) < n:
        raise ValueError(f"only {len(r16)} training rows from 2016 for a probe of {n}")
    p2 = sorted(rng.sample(r16, n), key=lambda r: (r["date"], r["id"]))
    eval_rows: Dict[str, List[Dict[str, Any]]] = {}
    for y in range(2012, 2018):
        rows = sorted(by_year(mon, y), key=lambda r: r["id"])
        rng.shuffle(rows)
        eval_rows[str(y)] = rows[:per_year_eval]
    tests = {y: ([r["input"] for r in rows], [r["target"] for r in rows]) for y, rows in eval_rows.items()}
    out: Dict[str, Any] = {"train_rows_per_probe": n, "eval_rows_per_year": {y: len(r) for y, r in eval_rows.items()}, "probes": {}}
    for tag, rows in (("P1_trained_on_2012", p1), ("P2_trained_on_2016", p2)):
        fit = tfidf_logreg([r["input"] for r in rows], [r["target"] for r in rows], tests, seed=seed)
        out["probes"][tag] = {"chosen_C": fit["c"], "per_year": {y: classification_metrics(t["pred"], t["true"]) for y, t in fit["tests"].items()}}
    p1a, p2a = out["probes"]["P1_trained_on_2012"]["per_year"], out["probes"]["P2_trained_on_2016"]["per_year"]
    out["drop_2012_to_2017_points"] = 100 * (p1a["2012"]["accuracy"] - p1a["2017"]["accuracy"])
    out["gain_from_recent_data_on_2017_points"] = 100 * (p2a["2017"]["accuracy"] - p1a["2017"]["accuracy"])
    probe_json = data_dir.parent / "probe" / "probe_summary.json"
    if probe_json.is_file():
        pr = json.loads(probe_json.read_text(encoding="utf-8"))
        out["llm_probe_for_comparison"] = {"file": str(probe_json), "P1": pr["accuracy"]["P1"], "P2": pr["accuracy"]["P2"], "model": "the drift probe's model (Qwen2.5-0.5B-Instruct + LoRA)"}
    return out


def render(res: Dict[str, Any]) -> str:
    L = [f"# Baselines in the same harness ({res['status']})", "",
         "TF-IDF (1-2 grams) + logistic regression. The regularisation strength is picked by cross-validation on training rows only; test rows are never used to choose anything.", ""]
    im = res.get("imdb")
    if im:
        rows = [[s["system"], s["test"], s["n_train"], s["n"], fmt(s["accuracy"]), f"[{fmt(s['accuracy_ci95'][0])}, {fmt(s['accuracy_ci95'][1])}]" if s["accuracy_ci95"] else "-", fmt(s["macro_f1"]), fmt(s["mcc"])] for s in im["systems"]]
        L += ["## IMDb", "", md_table(["system", "scored on", "train rows", "n", "accuracy", "95% CI (Wilson)", "macro-F1", "MCC"], rows), ""]
        if im["comparisons"]:
            rows = [[c["tuned_seed"], fmt(c["tuned_accuracy"]), c["baseline"], fmt(c["baseline_accuracy"]), f"{100 * c['tuned_minus_baseline']['diff']:+.1f}",
                     f"[{100 * c['tuned_minus_baseline']['ci95'][0]:+.1f}, {100 * c['tuned_minus_baseline']['ci95'][1]:+.1f}]"] for c in im["comparisons"]]
            L += ["Recorded DistilGPT-2 + LoRA (ledger) against the baseline on the same 1,000 reviews, in points:", "",
                  md_table(["tuned seed", "tuned acc", "baseline", "baseline acc", "tuned minus baseline", "95% CI"], rows), "", im["comparisons"][0]["note"], ""]
        if im.get("paired"):
            rows = [[c["tuned_seed"], c["baseline"], f"{100 * c['diff']:+.1f}", f"[{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}]", c["only_first_right"], c["only_second_right"], f"{c['p_exact']:.3f}"] for c in im["paired"]]
            L += ["Paired, review by review (only the tuned seeds whose predictions were stored):", "",
                  md_table(["tuned seed", "baseline", "tuned minus baseline", "95% CI", "only tuned right", "only baseline right", "exact McNemar p"], rows), ""]
        if im.get("rows_source", "").startswith("local"):
            L += [f"Rows: {im['rows_source']}. The 16,000-row draws are random, not the rows the tuned runs trained on.", ""]
    hp = res.get("huffpost")
    if hp:
        years = sorted(hp["eval_rows_per_year"])
        rows = []
        for tag, pr in hp["probes"].items():
            rows.append([tag] + [f"{100 * pr['per_year'][y]['accuracy']:.1f}" for y in years])
        L += ["## HuffPost 2012 to 2017 (accuracy %, per year of held-out rows)", "", md_table(["probe"] + years, rows), "",
              f"Drop 2012 to 2017 for the model trained on 2012: {hp['drop_2012_to_2017_points']:.1f} points; gain on 2017 from training on 2016 instead: {hp['gain_from_recent_data_on_2017_points']:.1f} points.", ""]
        if hp.get("llm_probe_for_comparison"):
            lp = hp["llm_probe_for_comparison"]
            L += ["The language-model probe in the same data (accuracy %): trained on 2012: " + ", ".join(f"{y} {100 * lp['P1'][y]:.1f}" for y in years if y in lp["P1"]) +
                  "; trained on 2016: " + ", ".join(f"{y} {100 * lp['P2'][y]:.1f}" for y in lp["P2"]) + ".", ""]
    if res.get("not_run"):
        L += ["## Not run", ""] + [f"- {k}: {v}" for k, v in res["not_run"].items()] + [""]
    return "\n".join(L)


def summary_table(res: Dict[str, Any]) -> Dict[str, Any]:
    rows = []
    for s in (res.get("imdb") or {}).get("systems", []):
        rows.append([f"IMDb {s['system']} on {s['test']}", s["n"], fmt(s["accuracy"]), fmt(s["macro_f1"])])
    for tag, pr in ((res.get("huffpost") or {}).get("probes") or {}).items():
        for y in ("2012", "2017"):
            rows.append([f"HuffPost {tag} on {y}", pr["per_year"][y]["n"], fmt(pr["per_year"][y]["accuracy"]), fmt(pr["per_year"][y]["macro_f1"])])
    return {"columns": ["system and test set", "n", "accuracy", "macro-F1"], "rows": rows}


def run(out_dir: Path, *, imdb: bool = True, huffpost_data: Optional[Path] = None, seed: int = 42, loaders: Optional[Dict[str, Callable]] = None, ledger: Optional[Path] = None,
        imdb_dir: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.time()
    res = new_result(KIND, "baselines", config={"imdb": imdb, "huffpost_data": str(huffpost_data) if huffpost_data else None, "c_grid": list(C_GRID), "features": "tfidf 1-2 grams, min_df 2, sublinear tf"}, seed=seed)
    res["not_run"] = {}
    try:
        if imdb:
            res["imdb"] = imdb_baseline(seed=seed, loaders=loaders, ledger=ledger, imdb_dir=imdb_dir)
        else:
            res["not_run"]["imdb"] = "not requested"
        if huffpost_data:
            res["huffpost"] = huffpost_baseline(Path(huffpost_data), seed=seed)
        else:
            res["not_run"]["huffpost"] = "no prepared HuffPost data folder given (--huffpost-data <workdir>/data)"
        res["summary_table"] = summary_table(res)
        status = "ok" if (res.get("imdb") or res.get("huffpost")) else "not_run"
    except Exception as exc:                                        # noqa: BLE001 - recorded with the reason, never turned into a number
        res["error"] = f"{type(exc).__name__}: {exc}"
        status = "error"
    res["status"] = status                                          # before rendering: the report's title names it
    write_result(out_dir, FILENAME, res, render(res), status=status, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-imdb", action="store_true")
    ap.add_argument("--imdb-dir", help="local copy of the original IMDb folder (train|test)/(neg|pos)/*.txt instead of the Hub download")
    ap.add_argument("--huffpost-data", help="<workdir>/data of the gate-stream experiment (needs the prepared HuffPost files)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ledger", default="reports/ledger/runs.jsonl")
    a = ap.parse_args(argv)
    res = run(Path(a.out), imdb=not a.no_imdb, huffpost_data=Path(a.huffpost_data) if a.huffpost_data else None, seed=a.seed, ledger=Path(a.ledger), imdb_dir=Path(a.imdb_dir) if a.imdb_dir else None)
    print(render(res))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
