"""Test A of docs/ImplementationPlan/PREREG-laptop-overnight.md: does the continual LoRA of the clean-stream run beat CHEAP alternatives on the same test rows?

    python -m infinitune.credibility.baseline_race --workdir W --recorded R --out OUT

``W`` holds ``data/`` rebuilt by the project's prep code (streams and eval sets); ``R`` is the work folder of the recorded run (``checks.jsonl``, ``gate_decisions.jsonl`` and the
saved predictions per seed). Before anything is judged, the test rows are rebuilt from ``W`` and their labels must equal the labels stored with the recorded predictions, check by
check, so every method is scored on exactly the rows the LoRA model was scored on. A method at a check at step ``t`` sees the first ``16 t`` records of the seed's stream, nothing else.

Predictions are saved per seed and method as they finish, so a stopped run continues where it was.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from infinitune.credibility import common as K
from infinitune.streaming import analysis as A
from infinitune.streaming import pools as P

KIND = "baseline_race"
FILENAME = "baseline_race_result.json"
PREREG_DOC = "docs/ImplementationPlan/PREREG-laptop-overnight.md"
RECORDS_PER_STEP = 16
FREEZE_STEP = 800
TUNE_TRAIN_SHARE = 0.70
MAJORITY_WINDOW = 5000
MARGIN = 0.02                                   # rules A1 and A2
METRICS = ("plain", "equal")
CONTINUAL, FROZEN, YEARLY_PUSH = "A_no_gate", "S_frozen", "Y_yearly"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _say(msg: str) -> None:
    print(f"[race {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ metrics
def equal_category(pred: np.ndarray, true: np.ndarray) -> float:
    """Mean of the per-category recalls over the categories present."""
    return float(np.mean([(pred[true == k] == k).mean() for k in np.unique(true)]))


def check_metrics(preds: Sequence[np.ndarray], trues: Sequence[np.ndarray]) -> Dict[str, Any]:
    plain = [float((p == t).mean()) for p, t in zip(preds, trues)]
    equal = [equal_category(p, t) for p, t in zip(preds, trues)]
    return {"plain": float(np.mean(plain)), "equal": float(np.mean(equal)), "plain_by_check": plain, "equal_by_check": equal}


def paired_bootstrap(a: Sequence[np.ndarray], b: Sequence[np.ndarray], trues: Sequence[np.ndarray], metric: str, *, draws: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Mean over checks of metric(a) - metric(b), rows resampled within each check (test-sample noise only)."""
    rng = np.random.default_rng(seed)
    total = np.zeros(draws)
    for pa, pb, t in zip(a, b, trues):
        ha, hb = (pa == t).astype(float), (pb == t).astype(float)
        idx = rng.integers(0, t.size, size=(draws, t.size))
        if metric == "plain":
            total += (ha - hb)[idx].mean(axis=1)
            continue
        n_cat = int(t.max()) + 1
        flat = (t[idx] + n_cat * np.arange(draws)[:, None]).ravel()
        count = np.bincount(flat, minlength=n_cat * draws).reshape(draws, n_cat)
        diff = np.bincount(flat, weights=(ha - hb)[idx].ravel(), minlength=n_cat * draws).reshape(draws, n_cat)
        present = count > 0
        total += np.where(present, diff / np.maximum(count, 1), 0.0).sum(axis=1) / present.sum(axis=1)
    total /= len(trues)
    point = float(np.mean([(equal_category(x, t) - equal_category(y, t)) if metric == "equal" else float((x == t).mean() - (y == t).mean()) for x, y, t in zip(a, b, trues)]))
    return {"mean_diff": point, "lo": float(np.percentile(total, 2.5)), "hi": float(np.percentile(total, 97.5))}


# ------------------------------------------------------------------------------------------------ the study's rows
class Seed:
    """One seed's stream, its evaluation points and the recorded LoRA predictions on them."""

    def __init__(self, data_dir: Path, recorded: Path, seed: int) -> None:
        self.seed = seed
        self.labels: List[str] = json.loads((data_dir / "prep_manifest.json").read_text(encoding="utf-8"))["labels"]
        self.index = {lab: i for i, lab in enumerate(self.labels)}
        self.stream = P.read_jsonl(data_dir / "clean_streams" / f"clean_seed{seed}.jsonl")
        monitor = P.read_jsonl(data_dir / "eval_sets" / "monitor.jsonl")
        self.anchor = P.read_jsonl(data_dir / "eval_sets" / "anchor.jsonl")
        self.anchor_true = self.y(self.anchor)
        run = A.load_run(recorded / "runs" / f"seed_{seed}")
        served = {(d["policy"], d["step"]): d for d in run.decisions}
        self.points: List[Dict[str, Any]] = []
        self.recorded: Dict[str, Dict[str, List[np.ndarray]]] = {arm: {"monitor": [], "anchor": []} for arm in (CONTINUAL, FROZEN, YEARLY_PUSH)}
        for c in A._eval_checks(run):
            d = served.get((CONTINUAL, c["step"]))
            if not d or not d.get("served_monitor") or d["served_monitor"]["n"] < 100:
                continue
            rows = P.monitor_window(monitor, c["clock"])[0]
            true = self.y(rows)
            z = run.scores(c["step"])
            for arm, got in self.recorded.items():
                v = served[(arm, c["step"])]["served_after"]
                if not np.array_equal(z[f"{v}|monitor|true"], true):
                    raise SystemExit(f"seed {seed}, step {c['step']}: the rebuilt test rows differ from the recorded ones; nothing can be compared")
                got["monitor"].append(z[f"{v}|monitor|pred"])
                if f"{v}|anchor|pred" in z.files:
                    got["anchor"].append(z[f"{v}|anchor|pred"])
            self.points.append({"step": int(c["step"]), "clock": c["clock"], "n_records": int(c["step"]) * RECORDS_PER_STEP, "rows": rows, "true": true})
        if not self.points or self.points[-1]["n_records"] > len(self.stream):
            raise SystemExit(f"seed {seed}: no evaluation checks, or the stream is shorter than the recorded run")

    def y(self, rows: Sequence[Dict[str, Any]]) -> np.ndarray:
        return np.array([self.index[r["target"]] for r in rows], dtype=np.int16)

    @property
    def trues(self) -> List[np.ndarray]:
        return [p["true"] for p in self.points]


# ------------------------------------------------------------------------------------------------ classifiers: fit(rows, weights) -> predict(rows)
Model = Callable[[Sequence[Dict[str, Any]]], np.ndarray]


def _texts(rows: Sequence[Dict[str, Any]]) -> List[str]:
    return [r["input"] for r in rows]


def fit_tfidf(rows: Sequence[Dict[str, Any]], index: Dict[str, int], cfg: Dict[str, Any], weights: Optional[np.ndarray] = None) -> Model:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x = vec.fit_transform(_texts(rows))
    clf = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"], max_iter=300).fit(x, [index[r["target"]] for r in rows], sample_weight=weights)
    return lambda test: clf.predict(vec.transform(_texts(test))).astype(np.int16)


class Embedder:
    """Sentence embeddings, computed once per headline."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache: Dict[str, np.ndarray] = {}
        self.path = cache_dir / "embeddings.npz"
        if self.path.is_file():
            z = np.load(self.path, allow_pickle=False)
            self.cache = dict(zip(z["ids"].tolist(), z["vectors"]))

    def fill(self, rows: Sequence[Dict[str, Any]], batch: int = 128) -> None:
        todo = list({r["id"]: r for r in rows if r["id"] not in self.cache}.values())
        if not todo:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok, model = AutoTokenizer.from_pretrained(EMBED_MODEL), AutoModel.from_pretrained(EMBED_MODEL).eval()
        todo.sort(key=lambda r: len(r["input"]))
        _say(f"embedding {len(todo)} headlines with {EMBED_MODEL}")
        with torch.inference_mode():
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                enc = tok(_texts(chunk), padding=True, truncation=True, max_length=128, return_tensors="pt")
                hidden = model(**enc).last_hidden_state
                mask = enc["attention_mask"][..., None].float()
                vec = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1).numpy().astype(np.float32)
                self.cache.update(zip((r["id"] for r in chunk), vec))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ids = sorted(self.cache)
        np.savez(self.path, ids=np.array(ids), vectors=np.stack([self.cache[i] for i in ids]))

    def matrix(self, rows: Sequence[Dict[str, Any]]) -> np.ndarray:
        self.fill(rows)
        return np.stack([self.cache[r["id"]] for r in rows])


def fit_embed_logreg(rows, index, cfg, emb: Embedder) -> Model:
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=cfg["C"], class_weight=cfg["class_weight"], max_iter=300).fit(emb.matrix(rows), [index[r["target"]] for r in rows])
    return lambda test: clf.predict(emb.matrix(test)).astype(np.int16)


def fit_knn(rows, index, cfg, emb: Embedder) -> Model:
    """Similarity-weighted vote of the k nearest earlier headlines; ``balanced`` divides each category's vote by its frequency among them."""
    train = emb.matrix(rows)
    y = np.array([index[r["target"]] for r in rows])
    prior = np.bincount(y, minlength=len(index)) + 1.0

    def predict(test: Sequence[Dict[str, Any]]) -> np.ndarray:
        sim = emb.matrix(test) @ train.T
        k = min(cfg["k"], train.shape[0])
        near = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        votes = np.zeros((sim.shape[0], len(index)))
        for i in range(sim.shape[0]):
            np.add.at(votes[i], y[near[i]], np.maximum(sim[i, near[i]], 0.0) + 1e-6)
        if cfg["balanced"]:
            votes /= prior
        return votes.argmax(axis=1).astype(np.int16)
    return predict


class OnlineSGD:
    """One pass of logistic SGD over hashed word 1-2 grams, fed the stream in order, 16 records at a time."""

    def __init__(self, index: Dict[str, int], cfg: Dict[str, Any]) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer
        from sklearn.linear_model import SGDClassifier
        self.index, self.balanced, self.seen = index, cfg["balanced"], 0
        self.vec = HashingVectorizer(ngram_range=(1, 2), n_features=2 ** 20, alternate_sign=False, norm="l2")
        self.clf = SGDClassifier(loss="log_loss", alpha=cfg["alpha"], random_state=0)
        self.counts = np.zeros(len(index))

    def advance(self, stream: Sequence[Dict[str, Any]], n: int) -> None:
        classes = np.arange(len(self.index))
        while self.seen < n:
            rows = stream[self.seen:min(n, self.seen + RECORDS_PER_STEP)]
            y = np.array([self.index[r["target"]] for r in rows])
            np.add.at(self.counts, y, 1)
            w = self.counts.sum() / (len(self.index) * self.counts[y]) if self.balanced else None
            self.clf.partial_fit(self.vec.transform(_texts(rows)), y, classes=classes, sample_weight=w)
            self.seen += len(rows)

    def predict(self, test: Sequence[Dict[str, Any]]) -> np.ndarray:
        return self.clf.predict(self.vec.transform(_texts(test))).astype(np.int16)


# ------------------------------------------------------------------------------------------------ tuning (only records before the freeze check)
def _decay(n: int, half_life: float) -> np.ndarray:
    return 0.5 ** ((n - 1 - np.arange(n)) / half_life)


def grids() -> Dict[str, List[Dict[str, Any]]]:
    cs, cw = (0.3, 1.0, 3.0, 10.0), (None, "balanced")
    base = [{"C": c, "class_weight": w} for c in cs for w in cw]
    return {
        "tfidf": base,
        "tfidf_window": [{**b, "N": n} for b in base for n in (2000, 4000, 8000)],
        "tfidf_decay": [{**b, "H": h} for b in base for h in (2000, 5000, 20000)],
        "sgd_online": [{"alpha": a, "balanced": b} for a in (1e-7, 1e-6, 1e-5, 1e-4) for b in (False, True)],
        "embed_full": [{"C": c, "class_weight": w} for c in (1.0, 3.0, 10.0, 30.0) for w in cw],
        "embed_knn": [{"k": k, "balanced": b, "N": n} for k in (5, 15, 31, 63) for b in (False, True) for n in (2000, 5000, 0)],
    }


def tune(seed: Seed, emb: Embedder) -> Dict[str, Dict[str, Dict[str, Any]]]:
    rows = seed.stream[:FREEZE_STEP * RECORDS_PER_STEP]
    cut = int(TUNE_TRAIN_SHARE * len(rows))
    train, val = rows[:cut], rows[cut:]
    true = seed.y(val)
    chosen: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for name, grid in grids().items():
        t0 = time.time()
        scores: List[Tuple[Dict[str, Any], float, float]] = []
        for cfg in grid:
            if name == "tfidf":
                model = fit_tfidf(train, seed.index, cfg)
            elif name == "tfidf_window":
                model = fit_tfidf(train[-cfg["N"]:], seed.index, cfg)
            elif name == "tfidf_decay":
                model = fit_tfidf(train, seed.index, cfg, _decay(len(train), cfg["H"]))
            elif name == "sgd_online":
                sgd = OnlineSGD(seed.index, cfg)
                sgd.advance(train, len(train))
                model = sgd.predict
            elif name == "embed_full":
                model = fit_embed_logreg(train, seed.index, cfg, emb)
            else:
                model = fit_knn(train[-cfg["N"]:] if cfg["N"] else train, seed.index, cfg, emb)
            pred = model(val)
            scores.append((cfg, float((pred == true).mean()), equal_category(pred, true)))
        chosen[name] = {"plain": max(scores, key=lambda s: s[1])[0], "equal": max(scores, key=lambda s: s[2])[0]}
        chosen[name]["validation"] = {"plain": max(s[1] for s in scores), "equal": max(s[2] for s in scores), "settings_tried": len(grid)}
        _say(f"tuned {name}: plain {chosen[name]['plain']}, equal {chosen[name]['equal']} ({time.time() - t0:.0f} s)")
    return chosen


# ------------------------------------------------------------------------------------------------ the methods
METHODS = ("recent_majority", "tfidf_frozen", "tfidf_yearly", "tfidf_full", "tfidf_window", "tfidf_decay", "sgd_online", "embed_full", "embed_knn")
GRID_OF = {"tfidf_frozen": "tfidf", "tfidf_yearly": "tfidf", "tfidf_full": "tfidf"}


def run_method(name: str, cfg: Dict[str, Any], seed: Seed, emb: Embedder) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Predictions on every check's test rows and on the old-news rows, obeying the information rule."""
    monitor: List[np.ndarray] = []
    anchor: List[np.ndarray] = []
    model: Optional[Model] = None
    fitted_for: Any = None
    sgd = OnlineSGD(seed.index, cfg) if name == "sgd_online" else None
    for p in seed.points:
        n = p["n_records"]
        records = seed.stream[:n]
        key: Any = n
        if name == "tfidf_frozen":
            key = "frozen"
            records = seed.stream[:FREEZE_STEP * RECORDS_PER_STEP]
        elif name == "tfidf_yearly":
            key = p["clock"][:4]                                  # fitted at the first check of the year, on what had arrived by then
        if key != fitted_for:
            if name == "recent_majority":
                top = int(np.bincount(seed.y(records[-MAJORITY_WINDOW:])).argmax())
                model = lambda test, top=top: np.full(len(test), top, dtype=np.int16)          # noqa: E731
            elif name in ("tfidf_frozen", "tfidf_yearly", "tfidf_full"):
                model = fit_tfidf(records, seed.index, cfg)
            elif name == "tfidf_window":
                model = fit_tfidf(records[-cfg["N"]:], seed.index, cfg)
            elif name == "tfidf_decay":
                model = fit_tfidf(records, seed.index, cfg, _decay(len(records), cfg["H"]))
            elif name == "sgd_online":
                sgd.advance(seed.stream, n)
                model = sgd.predict
            elif name == "embed_full":
                model = fit_embed_logreg(records, seed.index, cfg, emb)
            elif name == "embed_knn":
                model = fit_knn(records[-cfg["N"]:] if cfg["N"] else records, seed.index, cfg, emb)
            else:
                raise ValueError(f"unknown method {name}")
            fitted_for = key
        monitor.append(model(p["rows"]))
        anchor.append(model(seed.anchor))
    return monitor, anchor


def _cached(path: Path, make: Callable[[], Tuple[List[np.ndarray], List[np.ndarray]]]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    if path.is_file():
        z = np.load(path)
        n = len(z.files) // 2
        return [z[f"m{i}"] for i in range(n)], [z[f"a{i}"] for i in range(n)]
    monitor, anchor = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{f"m{i}": m for i, m in enumerate(monitor)}, **{f"a{i}": a for i, a in enumerate(anchor)})
    tmp.replace(path)
    return monitor, anchor


def score(seed: Seed, monitor: List[np.ndarray], anchor: List[np.ndarray]) -> Dict[str, Any]:
    m = check_metrics(monitor, seed.trues)
    years: Dict[str, List[Tuple[float, float]]] = {}
    for p, a, b in zip(seed.points, m["plain_by_check"], m["equal_by_check"]):
        years.setdefault(p["clock"][:4], []).append((a, b))
    m["by_year"] = {y: {"plain": float(np.mean([v[0] for v in vs])), "equal": float(np.mean([v[1] for v in vs]))} for y, vs in sorted(years.items())}
    m["old_news"] = float(np.mean([(a == seed.anchor_true).mean() for a in anchor])) if anchor else None
    pred, true = np.concatenate(monitor), np.concatenate(seed.trues)
    m["recall_by_category"] = {seed.labels[k]: float((pred[true == k] == k).mean()) for k in np.unique(true)}
    return m


def judge(per_seed: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Rules A1 (equal-category) and A2 (plain): the recorded continual model beats the best alternative of that seed by MARGIN in every seed. Pure function of the numbers."""
    out: Dict[str, Any] = {}
    for rule, metric in (("A1", "equal"), ("A2", "plain")):
        rows = []
        for s, r in sorted(per_seed.items()):
            best = max(r["methods"], key=lambda name: r["methods"][name][metric][metric])
            diff = r["recorded"][CONTINUAL][metric] - r["methods"][best][metric][metric]
            rows.append({"seed": s, "best_alternative": best, "diff": diff, "interval": r.get("diff_vs_best", {}).get(metric)})
        out[rule] = {"metric": metric, "holds": bool(rows) and all(x["diff"] >= MARGIN for x in rows), "per_seed": rows,
                     "rule": f"continual LoRA beats the best cheap alternative by >= {MARGIN * 100:.0f} points of {'equal-category' if metric == 'equal' else 'plain'} accuracy in every seed"}
    return out


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def summary_table(per_seed: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    seeds = sorted(per_seed)
    rows: List[List[str]] = []

    def row(label: str, get: Callable[[int, str], Dict[str, Any]]) -> None:
        eq = [get(s, "equal")["equal"] for s in seeds]
        pl = [get(s, "plain")["plain"] for s in seeds]
        rows.append([label, " / ".join(map(_pct, eq)), _pct(float(np.mean(eq))), " / ".join(map(_pct, pl)), _pct(float(np.mean(pl))),
                     _pct(float(np.mean(old)) if (old := [v for s in seeds if (v := get(s, "equal")["old_news"]) is not None]) else None)])
    for arm, label in ((CONTINUAL, "LoRA, continual (recorded run)"), (YEARLY_PUSH, "LoRA, pushed yearly (recorded run)"), (FROZEN, "LoRA, frozen (recorded run)")):
        row(label, lambda s, m, arm=arm: per_seed[s]["recorded"][arm])
    for name in [m for m in METHODS if all(m in per_seed[s]["methods"] for s in seeds)]:
        row(name, lambda s, m, name=name: per_seed[s]["methods"][name][m])
    rows.sort(key=lambda r: -float(r[2]))
    return {"columns": ["method", "equal-category per seed", "mean", "plain per seed", "mean", "old news"], "rows": rows}


def render_report(res: Dict[str, Any]) -> str:
    L = ["# Cheap alternatives against the continual LoRA (HuffPost 2014-2017, same test rows)", "",
         f"Seeds {res['config']['seeds']}. Rules fixed before any of these numbers existed: {PREREG_DOC}. The LoRA rows are re-read from the recorded run's saved predictions.", ""]
    for k, h in res["hypotheses"].items():
        L.append(f"- **{k}** {'HOLDS' if h['holds'] else 'DOES NOT HOLD'}: {h['rule']}. Per seed: " + "; ".join(
            f"{x['seed']}: {100 * x['diff']:+.1f} against {x['best_alternative']}" + (f" [{100 * x['interval']['lo']:+.1f}, {100 * x['interval']['hi']:+.1f}]" if x.get("interval") else "")
            for x in h["per_seed"]))
    t = res["summary_table"]
    L += ["", "## Accuracy, mean over the checks (%)", "", K.md_table(t["columns"], t["rows"]), "",
          "Equal-category accuracy is the mean of the per-category recalls, check by check. Old news is accuracy on the fixed early rows (higher means less forgotten). "
          "Each alternative is scored on a metric with the settings tuned for that metric (on 2012-2013 records of one seed). The intervals cover test-sample noise only."]
    return "\n".join(L)


def run(work: Path, recorded: Path, out: Path, seeds: Sequence[int], *, methods: Sequence[str] = METHODS, draws: int = 2000) -> Dict[str, Any]:
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    emb = Embedder(out)
    loaded = {s: Seed(work / "data", recorded, s) for s in seeds}
    first = loaded[seeds[0]]
    emb.fill(list(first.stream) + list(first.anchor) + [r for p in first.points for r in p["rows"]])
    tuned_path = out / "tuned.json"
    if tuned_path.is_file():
        tuned = json.loads(tuned_path.read_text(encoding="utf-8"))
    else:
        tuned = tune(first, emb)
        tuned_path.write_text(json.dumps(tuned, indent=2), encoding="utf-8")
    res = K.new_result(KIND, "baseline_race_huffpost", config={"seeds": list(seeds), "methods": list(methods), "prereg_doc": PREREG_DOC, "tuned": tuned, "margin": MARGIN,
                                                               "recorded_prereg_sha256": A.load_prereg(recorded / "prereg.json").get("sha256")}, seed=None)
    per_seed: Dict[int, Dict[str, Any]] = {}
    for s, seed in loaded.items():
        r: Dict[str, Any] = {"recorded": {arm: score(seed, got["monitor"], got["anchor"]) for arm, got in seed.recorded.items()}, "methods": {}}
        preds: Dict[Tuple[str, str], List[np.ndarray]] = {}
        for name in methods:
            r["methods"][name] = {}
            for metric in METRICS:
                cfg = {} if name == "recent_majority" else tuned[GRID_OF.get(name, name)][metric]
                t1 = time.time()
                tag = "_".join(f"{k}-{v}" for k, v in sorted(cfg.items())) or "default"
                monitor, anchor = _cached(out / "preds" / f"seed{s}__{name}__{tag}.npz", lambda: run_method(name, cfg, seed, emb))
                preds[(name, metric)] = monitor
                r["methods"][name][metric] = {**score(seed, monitor, anchor), "settings": cfg}
                _say(f"seed {s} {name} ({metric}-tuned): equal {_pct(r['methods'][name][metric]['equal'])}, plain {_pct(r['methods'][name][metric]['plain'])} ({time.time() - t1:.0f} s)")
        r["diff_vs_best"] = {}
        for metric in METRICS:
            best = max(r["methods"], key=lambda name: r["methods"][name][metric][metric])
            r["diff_vs_best"][metric] = paired_bootstrap(seed.recorded[CONTINUAL]["monitor"], preds[(best, metric)], seed.trues, metric, draws=draws, seed=s)
        r["n_checks"], r["n_rows_scored"] = len(seed.points), int(sum(t.size for t in seed.trues))
        per_seed[s] = r
        (out / f"seed_{s}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    res["per_seed"] = per_seed
    res["hypotheses"] = judge(per_seed)
    res["summary_table"] = summary_table(per_seed)
    res["verdict"] = "; ".join(f"{k} {'HOLDS' if h['holds'] else 'DOES NOT HOLD'}" for k, h in res["hypotheses"].items())
    K.write_result(out, FILENAME, res, render_report(res), status=K.STATUS_OK, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workdir", required=True, help="folder with data/ from the prep code")
    ap.add_argument("--recorded", required=True, help="work folder of the recorded clean-stream run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[51, 52, 53])
    a = ap.parse_args(argv)
    res = run(Path(a.workdir), Path(a.recorded), Path(a.out), a.seeds)
    print(render_report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
