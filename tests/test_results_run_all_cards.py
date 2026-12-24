"""The cards of the three tests the run-all notebook runs last: graded label damage, the published-result check and the load test.
The result files here are made up, in the shape those tests write (marked ``made-up``, never shipped)."""

from __future__ import annotations

import json
import re

import pytest

from infinitune.results import build_bundle
from infinitune.results.tests_view import build_tests

BANNED = re.compile(r"\b(gate|arm|incumbent|candidate|adapter|seed|seeds|CI|p-value|McNemar|ROUGE(?!-L, overlap)|tokens?)\b", re.I)
LEVELS = [("clean", 0.0), ("flip2", 0.02), ("flip5", 0.05), ("flip10", 0.10), ("flip15", 0.15), ("flip25", 0.25), ("flip40", 0.40)]


def curve(accepted, failed=(), quick=False):
    from infinitune.credibility.gate_curve import curve_rows, crossing_50, evaluate_rules
    summary = [{"level": lv, "cycles": 10, "promoted": k, "promote_rate": k / 10, "promote_rate_ci95": [0.0, 1.0], "mean_delta": -x, "min_delta": -x, "max_delta": -x, "failed_cycles": 0}
               for (lv, x), k in zip(LEVELS, accepted)]
    curves = {ds: curve_rows(summary) for ds in ("imdb", "yelp")}
    rules = evaluate_rules(curves)
    assert [k for k, v in rules.items() if not v["met"]] == list(failed)
    return {"kind": "gate_curve", "status": "ok", "quick": quick, "name": "made-up", "config": {"n_eval": 2000, "reps": 10, "margin": 0.03}, "curves": curves,
            "crossings": {ds: crossing_50(c) for ds, c in curves.items()}, "rules": rules}


def curve_cycles():
    return {"kind": "gate_cycles", "status": "ok", "name": "curve_imdb", "config": {"preset": "imdb-distilgpt2", "gate": {"noninferiority_margin": 0.03}, "levels": [{"id": "clean"}]},
            "cycles": [{"cycle": "clean_rep1", "level": "clean", "promoted": True, "delta": 0.0}], "summary": [{"level": "clean", "cycles": 10, "promoted": 10, "promote_rate": 1.0}]}


def repro(scores, verdicts):
    runs = [{"seed": 42 + i, "status": "ok", "n_eval_mrs": 630, "tuned": {"bleu_multi_ref": b}, "base": {"bleu_multi_ref": 4.2}, "verdict": {"label": v}} for i, (b, v) in enumerate(zip(scores, verdicts))]
    return {"kind": "e2e_repro", "status": "ok", "quick": False, "name": "made-up", "runs": runs,
            "config": {"paper": {"bleu": 70.4}, "rules": {"reproduced_within": 2.0, "close_within": 5.0}, "deviations": ["batch size 16 instead of 8"]}}


def sweep(qps, saturated=True):
    levels = [{"qps": q, "achieved_qps": q, "latency_ms": {"p50": 500, "p95": 900}, "error_rate": 0.0, "slo": {"verdict": "pass"}} for q in (1, qps) if q]
    return {"levels": levels, "max_qps_at_slo": qps, "saturated": saturated, "infeasible": None if qps else "too slow"}


def loadtest(*, qps=(16.0, 18.0), rules=(True, True, True, True), swap_status="ok", vllm_status="ok", saturated=True):
    swap = {"status": "error", "reason": "made-up failure"} if swap_status != "ok" else {
        "status": "ok", "spec": {"qps": 9.0}, "analysis": {"latency_p95_ms": {"steady": 700.0, "during_swaps": 760.0}, "load_ms": {"n": 11, "p50": 40.0, "p95": 90.0}, "failed_requests": 0,
                                                            "requests": {"swapping": 1000}, "passed": all(rules), "rules": {f"S{i + 1}": {"met": m, "value": 1.0} for i, m in enumerate(rules)}}}
    vllm = {"engine": "vllm", "status": "ok", "version": "0.35.0", "paths": {"via_infinitune": sweep(qps[0], saturated), "direct": sweep(qps[1], saturated)}, "swap": swap} \
        if vllm_status == "ok" else {"engine": "vllm", "status": "error", "reason": "made-up: vLLM did not start"}
    peft = {"engine": "peft", "status": "ok", "paths": {"via_infinitune": {"levels": [], "max_qps_at_slo": None, "saturated": None, "infeasible": "too slow", "unloaded_latency_ms": 8100.0}}}
    return {"kind": "loadtest", "status": "ok", "quick": False, "name": "made-up", "config": {"slo_p95_ms": 2000.0, "max_tokens": 128}, "engines": [peft, vllm]}


def cards(tmp_path, **files):
    for name, data in files.items():
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        (d / ("gate_result.json" if name.startswith("cycles") else f"{name}_result.json")).write_text(json.dumps(data))
    bundle = build_bundle([str(tmp_path)])
    tests = build_tests({name: t["rows"] for name, t in bundle["tables"].items()}, bundle["registry"], strict=True)
    for t in tests:
        assert len(t["summary"].split()) <= 45 and len(t["points"]) <= 3, t["id"]
        for text in [t["summary"], t["verdict"]["label"], t["question"] or ""] + [b["label"] for b in t["bars"]] + [p[k] for p in t["points"] for k in ("title", "text")]:
            assert not BANNED.search(text), (t["id"], text)
    return {t["id"]: t for t in tests}, bundle


@pytest.mark.parametrize("accepted, failed, verdict", [
    ((10, 9, 7, 3, 1, 0, 0), (), "checks_passed"),
    ((10, 9, 2, 7, 1, 0, 0), ("R3",), "below_target"),
    ((10, 10, 10, 10, 10, 6, 0), ("R2", "R4"), "clear_loss"),
])
def test_the_damage_study_decides_the_safety_check_card_by_its_own_rules(tmp_path, accepted, failed, verdict):
    tests, _ = cards(tmp_path, gate_curve=curve(accepted, failed))
    card = tests["gate"]
    assert card["verdict"]["key"] == verdict and card["kind"] == "gate" and card["dataset"] == "Safety check on IMDb and Yelp"
    assert [b["text"] for b in card["bars"]] == [f"{2 * accepted[0]} of 20", f"{2 * sum(accepted[1:5])} of 80", f"{2 * sum(accepted[5:])} of 40"]


def test_cycles_of_the_damage_study_are_not_pooled_with_the_earlier_studies(tmp_path):
    _, bundle = cards(tmp_path, cycles=curve_cycles(), gate_curve=curve((10, 9, 7, 3, 1, 0, 0)))
    assert "gate_levels" not in bundle["tables"] and "gate_cycles" not in bundle["tables"]
    assert len(bundle["tables"]["curve_cycles"]["rows"]) == 1


def test_a_rehearsal_of_the_damage_study_changes_no_card(tmp_path):
    tests, bundle = cards(tmp_path, gate_curve=curve((10, 9, 7, 3, 1, 0, 0), quick=True))
    assert "curve_levels" not in bundle["tables"] and tests["gate"]["verdict"]["key"] == "not_measured"


@pytest.mark.parametrize("scores, verdicts, key, label", [
    ((69.0, 69.5, 70.1), ["REPRODUCED"] * 3, "reproduced", "Matched the paper"),
    ((66.0, 67.0, 66.5), ["CLOSE"] * 3, "close", "Close to the paper"),
    ((51.0, 52.0, 50.0), ["NOT REPRODUCED"] * 3, "not_reproduced", "Below the paper"),
    ((69.0, 67.0, 69.0), ["REPRODUCED", "CLOSE", "REPRODUCED"], "mixed", "Runs disagree"),
])
def test_the_published_result_card(tmp_path, scores, verdicts, key, label):
    tests, _ = cards(tmp_path, e2e_repro=repro(scores, verdicts))
    card = tests["repro"]
    assert card["verdict"]["key"] == key and card["verdict"]["label"] == label and "70.4" in card["summary"]
    assert card["bars"][2]["value"] == pytest.approx(sum(scores) / 3)


@pytest.mark.parametrize("kw, key", [
    ({}, "checks_passed"),
    ({"rules": (True, False, True, True)}, "swaps_failed"),
    ({"swap_status": "error"}, "measured"),
    ({"qps": (None, None)}, "clear_loss"),
])
def test_the_load_test_card(tmp_path, kw, key):
    tests, _ = cards(tmp_path, loadtest=loadtest(**kw))
    card = tests["serving"]
    assert card["verdict"]["key"] == key
    assert card["bars"][-1]["text"] == "cannot meet the limit"                        # the built-in server is shown, never counted
    if key == "swaps_failed":
        assert any("Responses stay about as fast" in p["text"] for p in card["points"])


def test_a_server_that_was_never_saturated_is_reported_as_a_lower_bound(tmp_path):
    tests, _ = cards(tmp_path, loadtest=loadtest(saturated=False))
    assert "at least 16 requests" in tests["serving"]["summary"]


def test_planned_cards_stay_off_the_page_until_a_result_is_loaded(tmp_path):
    tests, _ = cards(tmp_path, loadtest=loadtest(vllm_status="error"))
    assert "serving" not in tests and "repro" not in tests
