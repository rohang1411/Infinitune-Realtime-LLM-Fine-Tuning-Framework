"""Test 4 logic: the curve table, the 50% crossing, the pass rules, and the orchestration with the (expensive) cycle runner replaced by a stub."""
import json
from pathlib import Path

import pytest

from infinitune.bench import gate_cycles as G
from infinitune.credibility import gate_curve as C


def _summary(rates, reps=10):
    out = []
    for lv, r in zip(C.CURVE_LEVELS, rates):
        k = round(r * reps)
        out.append({"level": lv.id, "damage": lv.describe(), "cycles": reps, "promoted": k, "refused": reps - k, "promote_rate": k / reps, "promote_rate_ci95": [max(0, k / reps - .2), min(1, k / reps + .2)],
                    "mean_delta": -0.4 * (lv.value if lv.kind == "flip" else 0) + (0.01 if lv.kind == "clean" else 0), "min_delta": -0.1, "max_delta": 0.02, "failed_cycles": 0})
    return out


GOOD = [0.9, 0.9, 0.8, 0.5, 0.2, 0.0, 0.0]


def test_crossing_interpolates_and_is_none_without_a_fall():
    rows = C.curve_rows(_summary(GOOD))
    x = C.crossing_50(rows)
    assert abs(x - 0.10) < 1e-9                       # the rate is exactly 0.5 at 10% and 0.2 at 15%: the fall through 0.5 starts at 10%
    assert C.crossing_50(C.curve_rows(_summary([1, 1, 1, 1, 1, 1, 1]))) is None
    assert C.max_rise(C.curve_rows(_summary([0.9, 0.5, 0.8, 0.1, 0.0, 0.0, 0.0]))) == pytest.approx(0.3)


def test_rules_met_and_each_failure_is_named():
    ok = C.evaluate_rules({"imdb": C.curve_rows(_summary(GOOD)), "yelp": C.curve_rows(_summary(GOOD))})
    assert all(v["met"] for v in ok.values()), {k: v["per_dataset"] for k, v in ok.items()}
    leaky = C.evaluate_rules({"imdb": C.curve_rows(_summary([0.9, 0.9, 0.8, 0.5, 0.2, 0.1, 0.0]))})
    assert leaky["R2"]["met"] is False and leaky["R1"]["met"] is True
    flat = C.evaluate_rules({"imdb": C.curve_rows(_summary([0.5, 0.5, 0.4, 0.3, 0.2, 0.0, 0.0]))})
    assert flat["R1"]["met"] is False
    bumpy = C.evaluate_rules({"imdb": C.curve_rows(_summary([0.9, 0.2, 0.9, 0.5, 0.2, 0.0, 0.0]))})
    assert bumpy["R3"]["met"] is False


def _stub_runner(rates_by_preset, status="ok", calls=None):
    def runner(root, **kw):
        if calls is not None:
            calls.append(kw)
        return {"status": status, "summary": _summary(rates_by_preset[kw["preset_id"]]), "config": {"pool_reused": kw["preset_id"].startswith("imdb"), "eval_rows_removed_as_seen_before": 17},
                "v1": {"promoted": True}}
    return runner


def test_run_passes_the_design_to_the_runner_and_writes_the_files(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(C, "previous_trusted_rows", lambda loaders=None: [{"input": "seen before", "label": "positive"}])
    res = C.run(tmp_path, runner=_stub_runner({"imdb-distilgpt2": GOOD, "yelp-distilgpt2": GOOD}, calls=calls))
    assert res["status"] == "ok" and all(v["met"] for v in res["rules"].values())
    imdb, yelp = calls
    assert imdb["margin"] == 0.03 and imdb["eval_seed"] == 2026 and imdb["seed"] == 7 and imdb["n_eval"] == 2000 and imdb["min_first_score"] == 0.75 and imdb["reps"] == 10 and imdb["exclude_eval_rows"] == [{"input": "seen before", "label": "positive"}]
    assert yelp["preset_id"] == "yelp-distilgpt2" and yelp["exclude_eval_rows"] is None and yelp["max_pool_rows"] > imdb["max_pool_rows"]
    assert [lv["id"] for lv in res["config"]["levels"]] == ["clean", "flip2", "flip5", "flip10", "flip15", "flip25", "flip40"]
    assert (tmp_path / C.FILENAME).is_file() and "Pass rules" in (tmp_path / "report.md").read_text() and res["summary_table"]["rows"]


def test_an_unfinished_dataset_means_no_verdict_and_a_dataset_that_fails_is_not_a_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "previous_trusted_rows", lambda loaders=None: [])
    res = C.run(tmp_path / "a", datasets=("imdb",), runner=_stub_runner({"imdb-distilgpt2": GOOD}, status="incomplete"))
    assert res["status"] == "incomplete" and res["rules"] == {} and "rules" in res["not_run"]
    def broken(root, **kw):
        return {"status": "error", "summary": [], "reason": "the first model was not promoted", "config": {}}
    res2 = C.run(tmp_path / "b", datasets=("yelp",), runner=broken)
    assert res2["status"] == "not_run" and "first model" in res2["not_run"]["yelp"] and not res2["curves"]


def test_budget_is_passed_down_and_a_spent_budget_skips_the_next_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "previous_trusted_rows", lambda loaders=None: [])
    seen = []
    res = C.run(tmp_path, budget_minutes=0.0, runner=_stub_runner({"imdb-distilgpt2": GOOD, "yelp-distilgpt2": GOOD}, calls=seen))
    assert seen == [] and set(res["not_run"]) >= {"imdb", "yelp"} and res["status"] == "not_run"


def _yelp_like(p, n_train, n_eval, seed):
    import random
    rng = random.Random(seed)
    pos, neg = ["great", "superb", "wonderful", "brilliant"], ["awful", "dreadful", "boring", "terrible"]

    def row(i):
        lab = rng.choice(["positive", "negative"])
        return {"input": f"This was a {rng.choice(pos if lab == 'positive' else neg)} place number {i}", "label": lab}
    return [row(i) for i in range(n_train)], [row(10_000 + i) for i in range(n_eval)]


def test_the_real_cycle_runner_takes_a_new_preset_unseen_eval_rows_and_a_pool_cap(tmp_path, monkeypatch):
    pytest.importorskip("peft")
    from dataclasses import replace
    from infinitune.bench import presets as PR
    from infinitune.testing import save_tiny_model
    from transformers import AutoTokenizer
    corpus = ["Review: this place was great. Sentiment: positive", "Review: awful and boring. Sentiment: negative", "positive negative great superb wonderful brilliant awful dreadful boring terrible place number 0123456789"] * 6
    d = save_tiny_model(tmp_path / "m", corpus=corpus, n_layer=2, n_embd=32, n_positions=128)
    monkeypatch.setitem(PR.PRESETS, "yelp-distilgpt2", replace(PR.PRESETS["yelp-distilgpt2"], model=str(d), max_seq_length=48))
    tok = AutoTokenizer.from_pretrained(str(d))
    seen = _yelp_like(None, 480, 100, 42)[1][:2]                   # 480 = 3 chunks of 160 rows, 100 = the 40 wanted plus the 60 extra asked for when rows are excluded
    levels = (G.Level("clean", "clean"), G.Level("flip25", "flip", 0.25))
    res = G.run_gate_cycles(tmp_path / "run", device="cpu", precision="fp32", reps=1, levels=levels, steps=20, n_eval=40, loaders={"yelp": _yelp_like}, tokenizer=tok, preset_id="yelp-distilgpt2",
                            eval_seed=5, exclude_eval_rows=seen, max_pool_rows=500, name="curve_test")
    assert res["config"]["preset"] == "yelp-distilgpt2" and "fancyzhx/yelp_polarity" in res["config"]["dataset"] and res["config"]["n_eval"] == 40 and res["config"]["eval_seed"] == 5
    assert res["config"]["eval_rows_removed_as_seen_before"] == 2                 # the two earlier reviews were in the loader's evaluation rows and were dropped
    assert res["cycles"][0]["cycle"] == "v1" and res["cycles"][0]["status"] == "ok"        # the toy model is too small to learn in 20 steps, so v1 may be refused: the plumbing is what is checked here
    assert res["status"] in ("ok", "error") and (res["status"] == "error") == (not res["cycles"][0]["promoted"])


def test_a_first_model_that_does_not_work_stops_the_study_instead_of_becoming_the_yardstick(tmp_path, monkeypatch):
    """It is promoted, because it beats an untuned model that scores 0; that says nothing."""
    from types import SimpleNamespace as NS
    from infinitune.bench import guards as GD
    monkeypatch.setattr(C, "previous_trusted_rows", lambda loaders=None: [])
    ran = []

    def cycle(store, registry, cfg, *, records, eval_records, **k):
        ran.append(len(records))
        n = len(eval_records)
        good = int(0.6 * n)
        return NS(ok=True, promoted=True, reason="", run_id=None, version="v1", incumbent="base", candidate_score=good / n, incumbent_score=0.0, decision=NS(promote=True, delta=0.6, ci95=[0.5, 0.7], p_value=0.0, n=n, reasons=[]),
                  eval_sha="x", candidate_scores=[1.0] * good + [0.0] * (n - good), incumbent_scores=[0.0] * n)
    monkeypatch.setattr("infinitune.train.cycle.run_cycle", cycle)
    res = C.run(tmp_path, datasets=("yelp", "imdb"), loaders={"yelp": _yelp_like, "imdb": _yelp_like}, steps=2, n_eval=200, device="cpu", precision="fp32")
    assert res["status"] == GD.STATUS_ALARM and "gate/first_model" in res["error"] and len(ran) == 1 and not res["curves"]       # no damaged cycle, and not the other dataset
