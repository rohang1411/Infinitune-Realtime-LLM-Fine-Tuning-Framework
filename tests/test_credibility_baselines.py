"""Test 2a (TF-IDF baselines) on small synthetic data: the fit uses training rows only, the numbers come from the rows, and the files are written."""
import json
import random
from pathlib import Path

import pytest

from infinitune.credibility import baselines as B
from infinitune.credibility.common import newcombe_diff

POS = ["great", "wonderful", "loved", "brilliant", "superb"]
NEG = ["awful", "boring", "hated", "dreadful", "weak"]
FILLER = ["the", "film", "plot", "actor", "scene", "story", "really", "very", "movie", "was"]


def _review(rng, label):
    words = [rng.choice(FILLER) for _ in range(12)] + [rng.choice(POS if label == "positive" else NEG) for _ in range(3)]
    rng.shuffle(words)
    return " ".join(words)


def _rows(n, seed):
    rng = random.Random(seed)
    return [{"input": _review(rng, lab), "label": lab} for lab in (rng.choice(["positive", "negative"]) for _ in range(n))]


def _loaders():
    def task(p, n_train, n_eval, seed):
        return _rows(n_train, seed)[:400], _rows(n_eval, 99)[:100]
    return {"imdb": task, "imdb_full": lambda: (_rows(600, 5), _rows(300, 6))}


def test_tfidf_picks_c_on_training_rows_and_scores_tests():
    tr = _rows(300, 1)
    te = _rows(100, 2)
    fit = B.tfidf_logreg([r["input"] for r in tr], [r["label"] for r in tr], {"t": ([r["input"] for r in te], [r["label"] for r in te])}, seed=0)
    assert fit["c"] in B.C_GRID and set(fit["cv"]) == {str(c) for c in B.C_GRID} and fit["n_train"] == 300
    m = B.classification_metrics(fit["tests"]["t"]["pred"], fit["tests"]["t"]["true"])
    assert m["n"] == 100 and m["accuracy"] > 0.9 and m["accuracy_ci95"][0] < m["accuracy"] <= m["accuracy_ci95"][1] + 1e-9


def test_newcombe_matches_a_hand_value_and_is_antisymmetric():
    a = newcombe_diff(918, 1000, 880, 1000)
    b = newcombe_diff(880, 1000, 918, 1000)
    assert a["diff"] == pytest.approx(0.038) and a["ci95"][0] < 0.038 < a["ci95"][1]
    assert b["ci95"][0] == pytest.approx(-a["ci95"][1], abs=1e-9)
    assert newcombe_diff(5, 0, 1, 2) is None


def test_tuned_reference_reads_only_core_and_seed_runs(tmp_path):
    def entry(i, seed, tags, quick=False, acc=0.9):
        return {"entry_id": f"e{i}", "preset": "imdb-distilgpt2", "seed": seed, "tags": tags, "quick": quick, "status": "ok", "n_eval_rows": 1000,
                "metrics_tuned": {"accuracy": {"value": acc}}}
    led = tmp_path / "runs.jsonl"
    led.write_text("\n".join(json.dumps(e) for e in [entry(1, 42, ["colab-t4", "first-run"]), entry(2, 42, ["protocol-v2", "core"], acc=0.919), entry(3, 43, ["protocol-v2", "seeds"], acc=0.918),
                                                      entry(4, 42, ["protocol-v2", "ablations"], acc=0.5), entry(5, 42, ["protocol-v2", "core"], quick=True)]) + "\n")
    ref = B.tuned_reference(led, "imdb-distilgpt2")
    assert [r["entry_id"] for r in ref] == ["e2", "e3"]
    assert B.tuned_reference(tmp_path / "missing.jsonl", "imdb-distilgpt2") == []


def _huffpost_dir(tmp_path):
    rng = random.Random(0)
    labels = ["POLITICS", "SPORTS", "TECH"]
    vocab = [[f"topic{t}word{i}" for i in range(6)] for t in range(3)]
    def mk(i, year):                          # the words say the topic; which label a topic carries changes with the year (the drift)
        topic = i % 3
        return {"id": f"{year}-{i}", "date": f"{year}-0{1 + i % 9}-1{i % 9}", "input": " ".join(rng.choice(vocab[topic]) for _ in range(6)), "target": labels[(topic + year // 2) % 3]}
    d = tmp_path / "data"
    (d / "streams").mkdir(parents=True)
    (d / "eval_sets").mkdir()
    (d / "streams" / "train_clean.jsonl").write_text("".join(json.dumps(mk(i, y)) + "\n" for y in range(2012, 2018) for i in range(90)))
    (d / "eval_sets" / "monitor.jsonl").write_text("".join(json.dumps(mk(1000 + i, y)) + "\n" for y in range(2012, 2018) for i in range(40)))
    return d


def test_huffpost_baseline_shows_drift_on_synthetic_data(tmp_path):
    out = B.huffpost_baseline(_huffpost_dir(tmp_path), per_year_eval=30)
    p1 = out["probes"]["P1_trained_on_2012"]["per_year"]
    assert p1["2012"]["accuracy"] >= 0.9 and p1["2012"]["n"] == 30
    assert out["drop_2012_to_2017_points"] > 3 and out["gain_from_recent_data_on_2017_points"] > 1      # labels rotate with the year in this fixture


def test_run_writes_result_report_and_summary(tmp_path):
    res = B.run(tmp_path / "out", imdb=True, huffpost_data=_huffpost_dir(tmp_path), loaders=_loaders(), ledger=tmp_path / "none.jsonl")
    assert res["status"] == "ok"
    assert (tmp_path / "out" / B.FILENAME).is_file() and "IMDb" in (tmp_path / "out" / "report.md").read_text()
    assert len(res["imdb"]["systems"]) == 4 and res["summary_table"]["rows"]
    on_eval = [s for s in res["imdb"]["systems"] if s["test"] == "eval_1000"]
    assert all(s["n"] == 100 for s in on_eval)


def test_run_without_imdb_or_huffpost_is_not_run(tmp_path):
    res = B.run(tmp_path / "o", imdb=False, huffpost_data=None)
    assert res["status"] == "not_run" and "imdb" in res["not_run"] and "huffpost" in res["not_run"]


def test_a_failure_is_recorded_as_error_not_a_number(tmp_path):
    res = B.run(tmp_path / "o", imdb=True, loaders={"imdb": lambda *a: (_ for _ in ()).throw(RuntimeError("no data"))})
    assert res["status"] == "error" and "no data" in res["error"] and "imdb" not in res
