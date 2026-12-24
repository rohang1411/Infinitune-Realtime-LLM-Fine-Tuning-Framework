"""bundle["tests"]: one verdict and summary per test. The repository's own results must give the documented verdicts and numbers;
every other verdict is exercised with small made-up tables (marked ``fixture`` in their names, never shipped)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from infinitune.results import build_bundle
from infinitune.results.bundle import load_registry
from infinitune.results.tests_view import build_tests, fill, fmt, fmt_diff

REPO = Path(__file__).resolve().parents[1]
EXPECTED = {"imdb": "matched_by_simple", "e2e": "clear_gain", "gsm8k": "no_clear_change", "alpaca": "clear_loss",
            "gate": "checks_passed", "drift": "below_target", "stream": "design_not_supported", "delivery": "checks_passed", "speed": "about_equal"}
# docs/ImplementationPlan/09_Results_Dashboard/03_metrics_and_data_spec.md, section 6: tuned and prompted score for seeds 42, 43, 44
KNOWN = {"imdb": ([.919, .918, .916], [.565, .505, .524]), "e2e": ([.5138, .5167, .5164], [.3153, .3905, .3606]),
         "gsm8k": ([.3433, .3767, .3733], [.3400, .3567, .3333]), "alpaca": ([1.3715, 1.3815, 1.3759], [1.5521, 1.5512, 1.5512])}       # seed 42 was run again by the run-all notebook (2026-12-24); the newer run counts
BANNED = re.compile(r"\b(gate|arm|incumbent|candidate|adapter|seed|seeds|CI|p-value|McNemar|ROUGE(?!-L, overlap)|tokens?)\b", re.I)


@pytest.fixture(scope="module")
def bundle():
    return build_bundle([str(REPO / "reports")])


@pytest.fixture(scope="module")
def registry():
    return load_registry()


def by_id(tests):
    return {t["id"]: t for t in tests}


def test_the_repository_gives_the_expected_verdicts(bundle, registry):
    tables = {name: t["rows"] for name, t in bundle["tables"].items()}
    tests = by_id(build_tests(tables, bundle["registry"], strict=True))      # strict: a mistyped placeholder raises
    assert {k: tests[k]["verdict"]["key"] for k in EXPECTED} == EXPECTED
    assert tests["gate"]["verdict"]["label"] == "Works on one test run"
    assert tests["delivery"]["verdict"]["label"] == "All checks passed"
    assert tests["alpaca"]["verdict"]["label"] == "Answers judged worse, one run"
    for t in tests.values():
        assert t["summary"] and t["bars"] and t["src"], t["id"]
    assert by_id(bundle["tests"]).keys() == tests.keys() and bundle["schema_version"] == 2


@pytest.mark.parametrize("task", sorted(KNOWN))
def test_known_numbers(bundle, task):
    test = by_id(bundle["tests"])[task]
    runs = {r["seed"]: r for k, r in test["runs"].items() if k in next(c for c in test["configs"] if c["key"] == "default")["runs"]}
    tuned, prompted = KNOWN[task]
    base = "zero_shot" if task == "alpaca" else "prompted"
    assert [runs[s]["tuned"][0] for s in (42, 43, 44)] == pytest.approx(tuned, abs=.0005)
    assert [runs[s][base][0] for s in (42, 43, 44)] == pytest.approx(prompted, abs=.0005)
    bars = {b["role"]: b["value"] for b in test["bars"]}
    if test["judged"]:          # the judge's choices decide this test; the loss is still carried run by run above
        assert bars == {"tuned": pytest.approx(54 / 134), "prompt": pytest.approx(80 / 134)}
        return
    assert bars["tuned"] == pytest.approx(sum(tuned) / 3, abs=.0005) and bars["prompt"] == pytest.approx(sum(prompted) / 3, abs=.0005)


def test_stream_and_damage_numbers(bundle):
    tests = by_id(bundle["tests"])
    assert [round(b["value"] * 100, 1) for b in tests["stream"]["bars"]] == [64.9, 67.2, 71.5]
    assert [b["text"] for b in tests["gate"]["bars"]] == ["4 of 5", "1 of 5", "0 of 15"]
    assert tests["imdb"]["configs"][0]["key"] == "default" and len(tests["imdb"]["configs"]) == 6
    assert tests["imdb"]["runs"][tests["imdb"]["configs"][0]["runs"][0]]["config"]["lora_r"] == 16


# ------------------------------------------------------------------------------------------------ every verdict, on made-up tables

def fixture_run(seed, tuned, base, delta, task="imdb", **extra):
    lo, hi = delta
    return {"task": task, "entry_id": f"fixture-{task}-{seed}-{extra.get('config_key', 'default')}", "config_key": "default", "config_diff": {}, "seed": seed, "quick": False,
            "protocol": "v2", "eval_sha": "fixture-sha", "scorer_version": 2, "tuned": tuned, "base_fewshot": base, "base": base, "delta_fewshot_lo": lo,
            "delta_fewshot_hi": hi, "delta_base_lo": lo, "delta_base_hi": hi, "n": 100, "metric": "accuracy", "higher_is_better": True, "_src": 0,
            "settings": {"few_shot_k": 4}, **extra}


def fixture_simple(delta_lo):
    return {"classical_baselines": [{"dataset": "IMDb", "system": "fixture_lr", "test_set": "eval_1000", "train_rows": 16000, "accuracy": .8, "_src": 0}],
            "classical_vs_tuned": [{"dataset": "IMDb", "tuned_seed": 1, "baseline": "fixture_lr", "delta_lo": delta_lo, "_src": 0}]}


def verdict(registry, tables, test_id):
    return by_id(build_tests(tables, registry, strict=True))[test_id]["verdict"]


@pytest.mark.parametrize("delta,simple_lo,expected", [
    ((.1, .2), None, "clear_gain"), ((.1, .2), .01, "clear_gain"), ((.1, .2), -.01, "matched_by_simple"),
    ((-.01, .02), None, "no_clear_change"), ((-.2, -.1), None, "clear_loss"), ((None, None), None, "not_measured")])
def test_eval_verdict_branches(registry, delta, simple_lo, expected):
    tables = {"finetune_runs": [fixture_run(1, .9, .5, delta)], **(fixture_simple(simple_lo) if simple_lo is not None else {})}
    v = verdict(registry, tables, "imdb")
    assert v["key"] == expected
    assert v["one_run"] is (expected != "not_measured")


def test_one_clear_loss_among_gains_is_no_clear_change(registry):
    tables = {"finetune_runs": [fixture_run(1, .9, .5, (.1, .2)), fixture_run(2, .3, .5, (-.3, -.1))]}
    assert verdict(registry, tables, "imdb")["key"] == "no_clear_change"


def test_proxy_metric_and_unknown_task(registry):
    tables = {"finetune_runs": [fixture_run(1, 1.3, 1.5, (.1, .2), task="alpaca"), fixture_run(1, .9, .5, (.1, .2), task="fixture_task", dataset="Fixture set")]}
    tests = by_id(build_tests(tables, registry, strict=True))
    assert tests["alpaca"]["verdict"]["key"] == "proxy_only" and "fell from 1.50 to 1.30" in tests["alpaca"]["summary"]
    generic = tests["fixture_task"]
    assert generic["name"] == "fixture_task" and generic["verdict"]["key"] == "clear_gain" and "from 50.0% to 90.0%" in generic["summary"]
    assert tests["e2e"]["verdict"]["key"] == "not_measured" and tests["e2e"]["summary"].startswith("Not measured yet")


def test_runs_scored_on_other_items_are_left_out(registry):
    old = fixture_run(2, .1, .1, (-.1, .1), eval_sha="fixture-other", ingested_at="2026-01-01")
    new = fixture_run(1, .9, .5, (.1, .2), ingested_at="2026-02-01")
    test = by_id(build_tests({"finetune_runs": [old, new]}, registry))["imdb"]
    assert list(test["runs"]) == [new["entry_id"]] and test["verdict"]["key"] == "clear_gain"


def fixture_level(level, promoted, cycles=5, margin=.03):
    return {"study": "fixture-study", "level": level, "promoted": promoted, "cycles": cycles, "margin": margin, "quick": False, "_src": 0}


@pytest.mark.parametrize("clean,heavy,margin,expected", [(4, 0, .03, "checks_passed"), (2, 0, .03, "no_clear_change"), (5, 1, .03, "no_clear_change"), (4, 0, 0.0, "not_measured")])
def test_gate_verdict_branches(registry, clean, heavy, margin, expected):
    tables = {"gate_levels": [fixture_level("clean", clean, margin=margin), fixture_level("flip25", heavy, margin=margin)]}
    assert verdict(registry, tables, "gate")["key"] == expected


@pytest.mark.parametrize("holds,expected", [((False, False), "design_not_supported"), ((True, False), "no_clear_change"), ((True, True), "clear_gain"), ((None, None), "not_measured")])
def test_stream_verdict_branches(registry, holds, expected):
    arms = [{"experiment": "fixture", "run": "main_run", "transport": "in-process", "seed": 1, "arm_id": a, "served_acc": v, "harmful_promoted": 0, "harmful_total": 3,
             "good_refused": 1, "good_total": 2, "_src": 0} for a, v in (("A", .6), ("C", .7), ("D", .65))]
    hyps = [{"experiment": "fixture", "id": f"H{i}", "holds": h, "_src": 0} for i, h in enumerate(holds)]
    test = by_id(build_tests({"stream_arms": arms, "stream_hypotheses": hyps}, registry, strict=True))["stream"]
    assert test["verdict"]["key"] == expected
    assert "The simple check did best." not in [p["title"] for p in test["points"]]      # here the strict one is ahead


@pytest.mark.parametrize("passed,expected", [(10, "checks_passed"), (9, "clear_loss")])
def test_delivery_verdict_branches(registry, passed, expected):
    run = {"run": "fixture", "evidence": "single seed", "passed": passed == 10, "checks_passed": passed, "checks_total": 10, "answers": 50, "failed_answers": 0, "approved": 2, "_src": 0}
    toy = {**run, "evidence": "toy", "passed": False, "checks_passed": 0}
    test = by_id(build_tests({"live_runs": [run, toy]}, registry, strict=True))["delivery"]
    assert test["verdict"]["key"] == expected and "50 requests" in test["summary"]
    assert not any("one model swap" in p["text"] for p in test["points"])      # two swaps here


@pytest.mark.parametrize("ratios,expected,label", [((1.0, 1.1), "about_equal", "About the same"), ((1.2, 1.3), "clear_gain", "Faster"), ((.8, 1.3), "clear_loss", "Slower")])
def test_speed_verdict_branches(registry, ratios, expected, label):
    rows = [{"study": "fixture", "preset": f"p{i}", "system": "infinitune_autocast", "speed_ratio": x, "rounds": 3, "memory_ratio": 1.0, "tokens_per_s": 100 * x, "_src": 0}
            for i, x in enumerate(ratios)]
    v = verdict(registry, {"throughput": rows}, "speed")
    assert (v["key"], v["label"]) == (expected, label)


def test_removing_any_table_never_raises(bundle):
    tables = {name: t["rows"] for name, t in bundle["tables"].items()}
    primary = {"finetune_runs": ["imdb", "e2e", "gsm8k", "alpaca"], "gate_levels": ["gate"], "stream_arms": ["stream"], "stream_hypotheses": ["stream"],
               "drift_arms": ["drift"], "drift_hypotheses": ["drift"], "live_runs": ["delivery"], "throughput": ["speed"]}
    for name in tables:
        gone = {name, "propagation"} if name == "live_runs" else {name}      # the delivery-timing result is a live run of its own
        tests = by_id(build_tests({k: v for k, v in tables.items() if k not in gone}, bundle["registry"], strict=True))
        for test_id in primary.get(name, []):
            assert tests[test_id]["verdict"]["key"] == "not_measured", (name, test_id)
    assert {t["verdict"]["key"] for t in build_tests({}, bundle["registry"], strict=True)} == {"not_measured"}


def test_a_user_registry_adds_and_overrides_tests(tmp_path):
    (tmp_path / "results_registry.yaml").write_text("tests:\n  - {id: speed, name: Fixture speed name}\n", encoding="utf-8")
    test = by_id(build_bundle([str(REPO / "reports" / "ledger"), str(tmp_path)])["tests"])
    assert test["speed"]["name"] == "Fixture speed name" and test["speed"]["kind"] == "speed"
    assert test["imdb"]["verdict"]["key"] == "clear_gain"      # no baseline study loaded, so nothing to be matched by


def drift_tables(a_over_s=(.06, .08), k1=False, lows=(.05, .07)):
    arms = [{"prereg": "fixture", "seed": i, "arm": a, "served_acc": v, "_src": 0} for i, d in enumerate(a_over_s)
            for a, v in (("A_no_gate", .7 + d), ("S_frozen", .7), ("C_two_set", .7), ("D_fresh_only", .69 + d), ("Y_yearly", .71))]
    diffs = [{"prereg": "fixture", "seed": i, "pair": "A_no_gate-S_frozen", "diff": d, "lo": lo, "_src": 0} for i, (d, lo) in enumerate(zip(a_over_s, lows))]
    hyps = [{"prereg": "fixture", "id": "K1", "rule": "A - S >= 10 points", "holds": k1, "primary": True, "_src": 0}]
    return {"drift_arms": arms, "drift_diffs": diffs, "drift_hypotheses": hyps}


@pytest.mark.parametrize("kw,expected", [({}, "below_target"), ({"k1": True}, "clear_gain"), ({"lows": (-.01, .07)}, "no_clear_change")])
def test_clean_stream_verdict_branches(registry, kw, expected):
    test = by_id(build_tests(drift_tables(**kw), registry, strict=True))["drift"]
    assert test["verdict"]["key"] == expected
    assert "Much of the lead is a change of topics." not in [p["title"] for p in test["points"]]      # nothing computed it, so nothing is claimed


def test_the_headline_resampled_interval_decides_over_the_narrower_one(registry):
    """The report's interval treats overlapping windows as independent: when the post-hoc one reaches zero, the lead is not called clear."""
    tables = drift_tables()
    tables["drift_posthoc"] = [{"prereg": "fixture", "seed": i, "pair": "A_no_gate-S_frozen", "lo": lo, "hi": .1, "diff_categories_equal": .05,
                                "old_news_first": .8, "old_news_last": .8, "_src": 0} for i, lo in enumerate((-.001, .06))]
    assert verdict(registry, tables, "drift")["key"] == "no_clear_change"


def judged_row(**kw):
    return {"preset": "alpaca-qwen0.5b", "seed": 1, "reliable": True, "verdict": "TUNED BETTER", "tuned_wins": 70, "base_wins": 30, "decisive": 100,
            "inconsistent": 5, "prompts": 120, "lo": .6, "hi": .78, "_src": 0, **kw}


@pytest.mark.parametrize("row,expected", [(judged_row(), "clear_gain"), (judged_row(verdict="NO DIFFERENCE"), "no_clear_change"),
                                          (judged_row(reliable=False), "proxy_only"), (judged_row(seed=9), "proxy_only"), (judged_row(preset="other"), "proxy_only")])
def test_a_judge_decides_the_instructions_test_only_when_it_is_reliable_and_about_these_runs(registry, row, expected):
    run = fixture_run(1, 1.2, 1.5, (.2, .4), task="alpaca", preset="alpaca-qwen0.5b")
    assert verdict(registry, {"finetune_runs": [run], "judged_answers": [row]}, "alpaca")["key"] == expected


def test_a_larger_model_is_reported_beside_the_test_and_never_averaged_into_it(registry):
    small = fixture_run(1, .30, .30, (-.05, .05), task="gsm8k", preset="gsm8k-qwen0.5b")
    big = fixture_run(1, .60, .70, (-.2, -.05), task="gsm8k", preset="gsm8k-big", ingested_at="2026-12-31", model_label="Big model")
    test = by_id(build_tests({"finetune_runs": [small, big]}, registry, strict=True))["gsm8k"]
    assert [round(b["value"], 2) for b in test["bars"]] == [.30, .30] and list(test["runs"]) == [small["entry_id"]]
    assert any(p["title"] == "Larger models did not gain either." and "Big model scored 70.0% prompted and 60.0% fine-tuned" in p["text"] for p in test["points"])
    big["delta_fewshot_lo"] = .01                                                                  # it did gain: the sentence would be false, so it goes
    test = by_id(build_tests({"finetune_runs": [small, big]}, registry, strict=True))["gsm8k"]
    assert not any("Larger models" in p["title"] for p in test["points"])


def test_one_delivery_run_saved_twice_is_counted_once(registry):
    run = {"run": "live", "served_versions": "v0, step_1", "decisions_compared": 4, "digests_compared": 4, "evidence": "single seed", "passed": True,
           "checks_passed": 10, "checks_total": 10, "answers": 50, "failed_answers": 0, "approved": 2, "_src": 0}
    copy = {**run, "run": "seed_1", "answers": None, "failed_answers": None}
    timing = {"swaps": 30, "p50_s": 10.1, "p95_s": 10.4, "send_p50_s": 8.7, "requests": 50, "failed": 0, "checks_passed": 10, "checks_total": 10, "passed": True, "_src": 0}
    test = by_id(build_tests({"live_runs": [copy, run], "propagation": [timing]}, registry, strict=True))["delivery"]
    assert "Of 50 requests" in test["summary"] and "10 of 10" in test["summary"]
    assert any("Over 30 swaps" in p["text"] and "10.1 seconds" in p["text"] for p in test["points"])


# ------------------------------------------------------------------------------------------------ the words

def sentences(registry):
    out = list(registry["generic_summary"].values())
    for t in registry["tests"] + [t["curve"] for t in registry["tests"] if t.get("curve")]:
        out += [t.get("question") or ""] + list((t.get("summary") or {}).values()) + list(t.get("limits") or [])
        out += [p[k] for p in t.get("points") or [] for k in ("title", "text")]
    return out


def test_no_number_is_typed_into_a_sentence(registry):
    for s in sentences(registry):
        bare = re.sub(r"\{[a-z0-9_]+\}", "", s)
        for name in ("GSM8K", "GPT-2", "E2E", "LoRA rank"):
            bare = bare.replace(name, "")
        assert not re.search(r"\d", bare), s


def test_quick_sentences_are_short_and_plain(bundle):
    for t in bundle["tests"]:
        assert len(t["summary"].split()) <= 45, (t["id"], len(t["summary"].split()))
        assert len(t["points"]) <= 3
        quick = [t["summary"], t["caption"], t["verdict"]["label"], t["name"], t["question"] or ""] + [b["label"] for b in t["bars"]] + [p[k] for p in t["points"] for k in ("title", "text")]
        for text in quick:
            assert not BANNED.search(text), (t["id"], text)


def test_formatting():
    assert (fmt(.9177, "percent"), fmt(.516, "dec3"), fmt(2808.4, "int"), fmt(None, "dec2")) == ("91.8%", "0.516", "2,808", None)
    assert (fmt_diff(-.021, "percent", signed=True), fmt_diff(.126, "dec3")) == ("−2.1 points", "0.126")
    assert fill("{a} and {b}", {"a": "1", "b": None}) is None and fill("{a}", {"a": "x"}) == "x"
    with pytest.raises(KeyError):
        fill("{typo}", {}, strict=True)
    assert fill("{typo}", {}) is None


def test_a_configuration_scored_differently_is_shown_but_marked(registry):
    base = fixture_run(1, .9, .5, (.1, .2))
    other = fixture_run(1, .7, .5, (.1, .2), config_key="lora_r=4", config_diff={"lora_r": 4}, eval_sha="fixture-other")
    test = by_id(build_tests({"finetune_runs": [base, other]}, registry))["imdb"]
    assert [(c["key"], c["differs"]) for c in test["configs"]] == [("default", None), ("lora_r=4", "test items")]
    assert test["verdict"]["key"] == "clear_gain"
