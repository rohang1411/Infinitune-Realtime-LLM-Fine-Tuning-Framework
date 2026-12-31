"""The cheap-alternatives race: the metrics, the rules, the information rule (no method sees records it should not) and one end-to-end run on a toy news stream."""
import json
import random

import numpy as np
import pytest

from infinitune.bench import studies
from infinitune.credibility import baseline_race as B

LABELS = ["SPORTS", "TECH", "TRAVEL"]
WORDS = {"SPORTS": ["match", "goal", "coach"], "TECH": ["phone", "software", "chip"], "TRAVEL": ["beach", "flight", "hotel"]}


def test_equal_category_ignores_how_big_a_category_is():
    true = np.array([0] * 9 + [1])
    always_big = np.zeros(10, dtype=np.int16)
    assert (always_big == true).mean() == pytest.approx(0.9)
    assert B.equal_category(always_big, true) == pytest.approx(0.5)


def test_bootstrap_of_a_method_against_itself_is_zero_and_the_point_value_matches():
    rng = np.random.default_rng(0)
    trues = [rng.integers(0, 3, 60) for _ in range(3)]
    a = [np.where(rng.random(60) < 0.8, t, (t + 1) % 3) for t in trues]
    b = [np.where(rng.random(60) < 0.4, t, (t + 1) % 3) for t in trues]
    for metric in B.METRICS:
        same = B.paired_bootstrap(a, a, trues, metric, draws=200)
        assert same == {"mean_diff": 0.0, "lo": 0.0, "hi": 0.0}
        d = B.paired_bootstrap(a, b, trues, metric, draws=500)
        assert d["mean_diff"] == pytest.approx(B.check_metrics(a, trues)[metric] - B.check_metrics(b, trues)[metric])
        assert 0 < d["lo"] <= d["mean_diff"] <= d["hi"]


def _fake(rec_equal, alt_equal):
    return {"recorded": {B.CONTINUAL: {"equal": rec_equal, "plain": rec_equal}},
            "methods": {"m": {"equal": {"equal": alt_equal}, "plain": {"plain": alt_equal}}, "worse": {"equal": {"equal": 0.1}, "plain": {"plain": 0.1}}}}


def test_the_rule_needs_the_margin_in_every_seed_against_the_best_alternative():
    assert B.judge({1: _fake(0.70, 0.67), 2: _fake(0.70, 0.60)})["A1"]["holds"] is True
    out = B.judge({1: _fake(0.70, 0.60), 2: _fake(0.70, 0.69)})
    assert out["A1"]["holds"] is False and out["A1"]["per_seed"][1]["best_alternative"] == "m"
    assert B.judge({})["A1"]["holds"] is False


# ------------------------------------------------------------------------------------------------ a toy run
def _row(i, label, date):
    r = random.Random(i)
    return {"id": f"r{i}", "date": date, "target": label, "input": " ".join(r.sample(WORDS[label], 2)) + f" story{i % 7}"}


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture()
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "FREEZE_STEP", 10)
    monkeypatch.setattr(B, "grids", lambda: {"tfidf": [{"C": 1.0, "class_weight": None}], "tfidf_window": [{"C": 1.0, "class_weight": None, "N": 100}],
                                             "tfidf_decay": [{"C": 1.0, "class_weight": None, "H": 50}], "sgd_online": [{"alpha": 1e-5, "balanced": False}]})
    work, rec = tmp_path / "work", tmp_path / "recorded"
    stream = [_row(i, LABELS[i % 3], f"2013-{1 + i // 40:02d}-01") for i in range(480)]
    _write(work / "data" / "clean_streams" / "clean_seed1.jsonl", stream)
    monitor = [_row(10_000 + i, LABELS[i % 3], f"2014-{1 + i % 12:02d}-15") for i in range(600)]
    _write(work / "data" / "eval_sets" / "monitor.jsonl", monitor)
    _write(work / "data" / "eval_sets" / "anchor.jsonl", [_row(20_000 + i, LABELS[i % 3], "2012-01-01") for i in range(30)])
    (work / "data" / "prep_manifest.json").write_text(json.dumps({"labels": LABELS}), encoding="utf-8")
    gate = rec / "runs" / "seed_1" / "gate"
    (gate / "scores").mkdir(parents=True)
    checks, decisions = [], []
    index = {lab: i for i, lab in enumerate(LABELS)}
    for step, clock in ((20, "2014-01-01"), (30, "2014-06-01")):
        rows = B.P.monitor_window(monitor, clock)[0]
        true = np.array([index[r["target"]] for r in rows], dtype=np.int16)
        np.savez(gate / "scores" / f"check_{step:07d}.npz", **{f"step_{step}|monitor|pred": true, f"step_{step}|monitor|true": true})
        checks.append({"step": step, "clock": clock, "records_consumed": step * 16, "error": None, "wall_s": 1.0, "version": f"step_{step}"})
        for arm in (B.CONTINUAL, B.FROZEN, B.YEARLY_PUSH):
            decisions.append({"policy": arm, "step": step, "served_after": f"step_{step}", "served_monitor": {"n": len(rows)}})
    _write(gate / "checks.jsonl", checks)
    _write(gate / "gate_decisions.jsonl", decisions)
    B.A.freeze_prereg(rec / "prereg.json", {"note": "toy"})
    return work, rec, tmp_path / "out"


METHODS = ("recent_majority", "tfidf_frozen", "tfidf_yearly", "tfidf_full", "tfidf_window", "tfidf_decay", "sgd_online")


def test_toy_run_scores_every_method_and_is_resumable(toy):
    work, rec, out = toy
    res = B.run(work, rec, out, [1], methods=METHODS, draws=100)
    r = res["per_seed"][1]
    assert res["status"] == "ok" and r["n_checks"] == 2
    assert r["methods"]["tfidf_full"]["plain"]["plain"] > 0.95 and r["methods"]["recent_majority"]["plain"]["plain"] < 0.5
    assert r["recorded"][B.CONTINUAL]["equal"] == 1.0
    assert (out / B.FILENAME).is_file() and "A1" in (out / "report.md").read_text(encoding="utf-8")
    entry = studies.ingest_studies(out, work.parent / "studies", label="toy")
    assert entry["added"] and "DOES NOT HOLD" in (work.parent / "studies" / "index.jsonl").read_text(encoding="utf-8")
    again = B.run(work, rec, out, [1], methods=METHODS, draws=100)                       # predictions come from disk
    assert again["per_seed"][1]["methods"]["tfidf_window"]["equal"]["equal"] == r["methods"]["tfidf_window"]["equal"]["equal"]


def test_no_method_is_fitted_on_records_after_its_check(toy, monkeypatch):
    work, rec, out = toy
    seed = B.Seed(work / "data", rec, 1)
    fitted = []

    def spy(rows, index, cfg, weights=None):
        fitted.append(len(rows))
        return lambda test: np.zeros(len(test), dtype=np.int16)
    monkeypatch.setattr(B, "fit_tfidf", spy)
    cfg = {"C": 1.0, "class_weight": None, "N": 1000, "H": 50}
    B.run_method("tfidf_full", cfg, seed, None)
    assert fitted == [320, 480]
    fitted.clear()
    B.run_method("tfidf_frozen", cfg, seed, None)
    assert fitted == [160]                                                              # FREEZE_STEP x 16, once
    fitted.clear()
    B.run_method("tfidf_window", cfg, seed, None)
    assert fitted == [320, 480]


def test_rebuilt_rows_that_differ_from_the_recorded_ones_stop_the_run(toy):
    work, rec, _ = toy
    path = work / "data" / "eval_sets" / "monitor.jsonl"
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
    rows[5]["target"] = "TECH" if rows[5]["target"] != "TECH" else "SPORTS"
    _write(path, rows)
    with pytest.raises(SystemExit, match="differ from the recorded"):
        B.Seed(work / "data", rec, 1)
