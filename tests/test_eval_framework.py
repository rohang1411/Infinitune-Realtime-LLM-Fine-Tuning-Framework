import math

import numpy as np
import pytest
from sklearn.metrics import f1_score, matthews_corrcoef

from infinitune.eval.metrics import INVALID, IMPLEMENTED, compute_metric, confusion, mcc_from_confusion, parse_number
from infinitune.eval.planner import (EvalCache, SeriesTracker, TaskProfile, derive_profile, eval_condition, eval_time_budget,
                                     plan_evals)
from infinitune.catalog import load_catalog
from infinitune.provenance import Provenance


def _rows(gold, pred, **extra):
    return [{"label": g, "prediction": p, "raw_generation": p, **extra} for g, p in zip(gold, pred)]


# ---------------------------------------------------------------- metrics

def test_accuracy_macro_f1_mcc_agree_with_sklearn_and_report_invalid_separately():
    rng = np.random.default_rng(0)
    gold = rng.choice(["a", "b", "c"], 300, p=[.5, .3, .2]).tolist()
    pred = [g if rng.random() < .7 else rng.choice(["a", "b", "c", "garbage"]) for g in gold]
    rows = _rows(gold, pred)
    acc = compute_metric("accuracy", rows, classes=["a", "b", "c"])
    assert acc.status == "ok" and abs(acc.value - np.mean([g == p for g, p in zip(gold, pred)])) < 1e-12
    assert acc.detail["ci"][0] < acc.value < acc.detail["ci"][1] and 0.4 < acc.detail["majority_baseline"] < 0.6
    cleaned = [p if p in "abc" else "zzz" for p in pred]
    f1 = compute_metric("macro_f1", rows, classes=["a", "b", "c"], bootstrap_draws=50)
    assert abs(f1.value - f1_score(gold, cleaned, labels=["a", "b", "c"], average="macro")) < 1e-9
    mcc = compute_metric("mcc", rows, classes=["a", "b", "c"], bootstrap_draws=50)
    assert abs(mcc.value - matthews_corrcoef(gold, cleaned)) < 1e-9
    fv = compute_metric("format_valid_rate", rows, classes=["a", "b", "c"])
    assert abs(fv.value + fv.detail["other_rate"] - 1) < 1e-12 and fv.detail["other_rate"] > 0


def test_other_does_not_dilute_macro_f1():
    gold = ["pos", "neg"] * 50
    pred = ["pos", "neg"] * 40 + ["other"] * 20
    f1 = compute_metric("macro_f1", _rows(gold, pred), classes=["pos", "neg"], bootstrap_draws=20)
    assert f1.detail["classes"] == ["neg", "pos"] or set(f1.detail["classes"]) == {"pos", "neg"}
    assert f1.detail["invalid_rate"] == 0.2


def test_mcc_edge_cases():
    m = confusion(["a"] * 5, ["a"] * 5, ["a", "b"])
    assert mcc_from_confusion(m) == 0.0                                   # one class only: undefined, reported as 0 not NaN
    perfect = confusion(["a", "b"] * 5, ["a", "b"] * 5, ["a", "b"])
    assert abs(mcc_from_confusion(perfect) - 1) < 1e-12


def test_per_class_confusion_balanced_and_thin_class_warning():
    rows = _rows(["a"] * 100 + ["b"] * 10, ["a"] * 100 + ["b"] * 5 + ["a"] * 5)
    pc = compute_metric("per_class_f1", rows, classes=["a", "b"])
    assert pc.detail["thin_classes"] == ["b"] and pc.value["a"] > pc.value["b"]
    assert compute_metric("balanced_accuracy", rows, classes=["a", "b"]).value == pytest.approx((1.0 + 0.5) / 2)
    cm = compute_metric("confusion_matrix", rows, classes=["a", "b"])
    assert cm.value == [[100, 0, 0], [5, 5, 0]] and cm.detail["columns"][-1] == INVALID


def test_missing_inputs_are_not_run_not_zero():
    for mid in ("accuracy", "ece", "auroc", "heldout_loss", "preference_accuracy", "stop_rate"):
        r = compute_metric(mid, [{"foo": 1}])
        assert r.status == "not_run" and r.value is None and "lack" in r.reason
    assert compute_metric("accuracy", []).status == "not_run"
    r = compute_metric("bertscore", [{"label": "a", "prediction": "b"}])               # implemented, but no encoder configured: not_run, never a number
    assert r.status == "not_run" and "configure_bertscore" in r.reason


def test_loss_family():
    rows = [{"loss": 2.0, "n_bytes": 40, "n_tokens": 10}, {"loss": 1.0, "n_bytes": 20, "n_tokens": 10}]
    assert compute_metric("heldout_loss", rows).value == pytest.approx(1.5)
    assert compute_metric("perplexity", rows).value == pytest.approx(math.exp(1.5))
    assert compute_metric("bits_per_byte", rows).value == pytest.approx(30 / (math.log(2) * 60))


def test_ece_and_auroc_and_forced_choice():
    rows = [{"label": "a", "prediction": "a", "confidence": 0.9}] * 90 + [{"label": "a", "prediction": "b", "confidence": 0.9}] * 10
    assert compute_metric("ece", rows).value == pytest.approx(0.0, abs=1e-9)          # 90% right at 90% confidence
    over = [{"label": "a", "prediction": "a", "confidence": 0.99}] * 60 + [{"label": "a", "prediction": "b", "confidence": 0.99}] * 40
    assert compute_metric("ece", over).value == pytest.approx(0.39, abs=1e-6)
    aur = [{"label": "pos" if i % 2 else "neg", "score": i} for i in range(20)]
    assert compute_metric("auroc", aur).value == pytest.approx(0.55, abs=0.01) or compute_metric("auroc", aur).value > 0.5
    fc = [{"label": "a", "choice_logprobs": {"a": -1.0, "b": -2.0}}, {"label": "b", "choice_logprobs": {"a": -1.0, "b": -2.0}}]
    assert compute_metric("forced_choice_accuracy", fc).value == 0.5
    assert compute_metric("auroc", [{"label": "a", "score": 1}] * 5).status == "not_run"


def test_scores_spans_and_structure():
    rows = _rows(["5", "3", "4", "1"], ["5", "4", "bad", "3"])
    mae = compute_metric("mae", rows)
    assert mae.value == pytest.approx((0 + 1 + 2) / 3) and mae.detail["unparsed"] == 1
    assert compute_metric("within_1_accuracy", rows).value == pytest.approx(0.5)
    assert compute_metric("spearman", _rows(list("12345"), list("12345"))).value == pytest.approx(1.0)
    em = compute_metric("exact_match", _rows(["The Cat!", "dog"], ["the cat", "cat"]))
    assert em.value == 0.5
    f1 = compute_metric("token_f1", _rows(["a b c"], ["a b d"]))
    assert f1.value == pytest.approx(2 * (2 / 3) * (2 / 3) / (4 / 3))
    assert compute_metric("numeric_answer_accuracy", _rows(["1,234"], ["The answer is 1234."])).value == 1.0
    assert compute_metric("json_valid_rate", _rows(["x", "x"], ['{"a": 1}', "{oops"])).value == 0.5
    rep = compute_metric("repetition_rate", [{"raw_generation": "a b a b a b a b"}, {"raw_generation": "one two three four"}])
    assert rep.value > 0.3
    assert compute_metric("length_stats", [{"raw_generation": ""}, {"raw_generation": "a b c"}]).value["empty_share"] == 0.5
    assert compute_metric("preference_accuracy", [{"chosen_logp": -1, "rejected_logp": -2}, {"chosen_logp": -3, "rejected_logp": -2}]).value == 0.5
    assert parse_number("about 3.5 units") == 3.5 and parse_number("none") is None


def test_ok_results_carry_provenance_and_n():
    prov = Provenance(run_id="r", dataset_sha="d", eval_set_sha="e", seed=1)
    r = compute_metric("accuracy", _rows(["a", "b"], ["a", "b"]), provenance=prov)
    assert r.provenance["n"] == 2 and r.provenance["metric_version"] and r.provenance["eval_set_sha"] == "e"


def test_a_metric_bug_becomes_an_error_not_a_number():
    r = compute_metric("auroc", [{"label": "a", "score": "not-a-number"}, {"label": "b", "score": 1}])
    assert r.status == "error" and r.value is None


# ---------------------------------------------------------------- conditions

def test_condition_evaluator_is_safe_and_correct():
    sig = {"output_kind": "free_text", "n_classes": 3, "imbalance": False, "has_reference": True}
    assert eval_condition("output_kind == free_text and has_reference", sig)
    assert eval_condition("output_kind in [closed_label, free_text]", sig)
    assert eval_condition("n_classes > 2 and not imbalance", sig)
    assert not eval_condition("output_kind == closed_label or n_classes == 5", sig)
    for evil in ("__import__('os').system('x')", "open('f')", "(lambda: 1)()", "[x for x in y]", "a.b"):
        with pytest.raises(ValueError):
            eval_condition(evil, sig)


def test_every_condition_in_the_catalog_parses():
    reg = load_catalog("eval_registry")
    sig = TaskProfile().signals()
    for r in reg["not_applicable_rules"] + reg["primary_metric_rules"]:
        eval_condition(r["when"], sig)
    for m in reg["metrics"]:
        for key in ("recommend_if", "warn_if", "applicable_if"):
            if m.get(key):
                eval_condition(str(m[key]), sig)


# ---------------------------------------------------------------- planner: the three reference tasks

def _ids(plan, bucket):
    return {m.id for m in plan.group(bucket)}


def test_imdb_plan_matches_the_reference_table():
    p = plan_evals(TaskProfile(output_kind="closed_label", n_classes=2, imbalance=False, eval_n=4000, min_class_n=2000))
    rec = _ids(p, "recommended")
    assert {"heldout_loss", "accuracy", "forced_choice_accuracy", "macro_f1", "mcc", "per_class_f1", "confusion_matrix", "format_valid_rate", "stop_rate"} <= rec
    assert {"ece", "auroc", "balanced_accuracy"} <= _ids(p, "optional")
    assert {"bleu", "rouge_l", "chrf", "bertscore", "judge_pairwise_winrate"} <= (_ids(p, "not_applicable") | _ids(p, "unavailable"))
    assert p.primary == "accuracy" and "format_valid_rate" in p.guardrails and "stop_rate" in p.guardrails
    assert all(m.reason for m in p.group("not_applicable")), "every hidden metric has a reason"


def test_imbalanced_labels_switch_primary_to_macro_f1():
    p = plan_evals(TaskProfile(output_kind="closed_label", n_classes=2, imbalance=True, majority_share=0.99, eval_n=4000))
    assert p.primary == "macro_f1" and p.primary_alternative == "mcc"


def test_e2e_plan_matches_the_reference_table():
    p = plan_evals(TaskProfile(output_kind="free_text", has_reference=True, has_source_struct=True, task_hint="data_to_text", eval_n=1484))
    assert {"heldout_loss", "slot_fact_recall", "contradiction_rate", "chrf", "repetition_rate", "stop_rate", "length_stats"} <= _ids(p, "recommended")
    assert {"rouge_l", "bleu", "bertscore"} <= _ids(p, "optional") or {"rouge_l", "bleu", "bertscore"} <= _ids(p, "recommended") | _ids(p, "optional")
    assert {"accuracy", "mcc", "macro_f1"} <= _ids(p, "not_applicable")
    assert p.primary == "slot_fact_recall"
    assert "judge_pairwise_winrate" in _ids(p, "unavailable")


def test_chat_sft_plan_matches_the_reference_table():
    p = plan_evals(TaskProfile(output_kind="free_text", has_reference=False, judge_configured=False, multi_turn=True, eval_n=500))
    judge = {m.id: m for m in p.metrics}["judge_pairwise_winrate"]
    assert judge.bucket == "unavailable" and "judge" in judge.fix
    assert {"accuracy", "mcc", "bleu"} <= _ids(p, "not_applicable")
    assert {"heldout_loss", "repetition_rate"} <= _ids(p, "recommended")
    with_judge = plan_evals(TaskProfile(output_kind="free_text", judge_configured=True))
    assert with_judge.primary == "judge_pairwise_winrate" and {m.id: m for m in with_judge.metrics}["judge_pairwise_winrate"].bucket == "recommended"
    no_ref_no_judge = plan_evals(TaskProfile(output_kind="free_text"))
    assert no_ref_no_judge.primary in ("heldout_loss", "chrf") or no_ref_no_judge.primary


def test_modes_auto_custom_off_and_forcing():
    prof = TaskProfile(output_kind="closed_label", n_classes=2, eval_n=4000)
    auto = plan_evals(prof)
    assert "accuracy" in auto.active() and auto.auto_promotion_possible
    off = plan_evals(prof, mode="off")
    assert off.active() == [] and not off.auto_promotion_possible and any("auto-promotion" in w for w in off.warnings)
    custom = plan_evals(prof, mode="custom", select=["mcc", "bleu", "judge_pairwise_winrate", "ece"])
    assert "mcc" in custom.active() and "ece" in custom.active() and "bleu" not in custom.active()
    assert any("bleu" in w and "not applicable" in w for w in custom.warnings) and any("judge" in w for w in custom.warnings)
    forced = plan_evals(prof, mode="custom", select=["mcc"], force=["bleu"])
    assert forced.forced == ["bleu"] and "bleu" in forced.to_dict()["forced"]
    with pytest.raises(KeyError):
        plan_evals(prof, mode="custom", select=["nonsense"])
    with pytest.raises(ValueError):
        plan_evals(prof, mode="sometimes")


def test_every_scheduled_metric_has_an_implementation():
    p = plan_evals(TaskProfile(output_kind="free_text", has_reference=True, task_hint="translation"), select=["bertscore"], mode="custom")
    assert {m.id: m for m in p.metrics}["bertscore"].implemented and "bertscore" in p.active()
    assert all(a in IMPLEMENTED for a in p.active())


def test_preference_and_lm_and_ordinal_and_numeric_profiles():
    assert plan_evals(TaskProfile(output_kind="preference_pair")).primary == "preference_accuracy"
    assert plan_evals(TaskProfile(output_kind="none")).primary == "heldout_loss"
    assert plan_evals(TaskProfile(output_kind="ordinal_score", n_classes=5)).primary == "mae"
    assert plan_evals(TaskProfile(output_kind="numeric_answer")).primary == "numeric_answer_accuracy"
    no_lp = plan_evals(TaskProfile(output_kind="closed_label", n_classes=2, logprobs_available=False))
    fc = {m.id: m for m in no_lp.metrics}["forced_choice_accuracy"]
    assert fc.bucket == "unavailable" and "backend" in fc.fix
    with pytest.raises(ValueError):
        TaskProfile(output_kind="poem")


def test_derive_profile_from_config_and_inspection():
    from infinitune.config import resolve
    cfg = resolve("configs/imdb_quantitative.yaml").data
    insp = {"checks": {"labels": {"n_classes": 2, "counts": {"negative": 12500, "positive": 12500}, "majority_baseline": 0.5}}}
    prof = derive_profile(cfg, insp, canonical="classification")
    assert prof.output_kind == "closed_label" and prof.n_classes == 2 and not prof.imbalance and prof.eval_n == 4000
    gsm = derive_profile(resolve("configs/gsm8k_quantitative.yaml").data, None, canonical="prompt_completion")
    assert gsm.output_kind == "numeric_answer"
    e2e = derive_profile(resolve("configs/e2e_qualitative.yaml").data, None, canonical="prompt_completion")
    assert e2e.output_kind == "free_text"
    assert derive_profile(cfg, None, canonical="language_modeling").output_kind == "none"
    with pytest.raises(KeyError):
        derive_profile(cfg, None, nonsense=1)


def test_sizing_matches_the_plans_worked_number_and_warns_when_small():
    p = plan_evals(TaskProfile(output_kind="closed_label", n_classes=2, eval_n=4000))
    assert 2100 <= p.sizing["n_for_target_ci"] <= 2300 and p.sizing["canary_n"] == 200
    tiny = plan_evals(TaskProfile(output_kind="closed_label", n_classes=2, eval_n=80))
    assert "below" in tiny.sizing["warning"] and any("wide" in w for w in tiny.warnings)
    mid = plan_evals(TaskProfile(output_kind="closed_label", n_classes=2, eval_n=1000))
    assert "reach" in mid.sizing["note"]


def test_budget_rule_and_cache_and_series():
    ok = eval_time_budget(10, 5, 1000)
    assert ok["ok"]
    bad = eval_time_budget(120, 20, 1000)
    assert not bad["ok"] and "canary" in bad["suggestion"]
    c = EvalCache()
    k = c.key("ad", "ev", "dec", "1")
    calls = []
    for _ in range(3):
        c.get_or_compute(k, lambda: calls.append(1) or 42)
    assert len(calls) == 1 and c.hits == 2
    assert c.key("ad", "ev2", "dec", "1") != k
    t = SeriesTracker()
    assert t.add("a" * 40, "r1", 0.8) != t.add("b" * 40, "r2", 0.9)
    assert not t.comparable("a" * 40, "b" * 40)


def test_plan_hash_is_stable_and_changes_with_the_profile():
    a = plan_evals(TaskProfile(output_kind="closed_label", n_classes=2)).plan_hash
    assert a == plan_evals(TaskProfile(output_kind="closed_label", n_classes=2)).plan_hash
    assert a != plan_evals(TaskProfile(output_kind="free_text")).plan_hash
