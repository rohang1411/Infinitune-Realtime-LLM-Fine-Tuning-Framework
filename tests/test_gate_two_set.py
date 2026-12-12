"""Two-set promotion gate (fresh window + anchor): decisions on fixtures."""

import json

import numpy as np
import pytest

from infinitune.eval.gate import GateConfig, SetScores, TwoSetGateConfig, evaluate_gate, evaluate_two_set_gate, promote_from_pvalues
from infinitune.eval.stats import holm_correct


def _paired(n, p_inc, p_cand, seed=0):
    rng = np.random.default_rng(seed)
    inc = (rng.random(n) < p_inc).astype(int)
    up = (rng.random(n) < max(p_cand - p_inc, 0) / max(1 - p_inc, 1e-9)) & (inc == 0)
    dn = (rng.random(n) < max(p_inc - p_cand, 0) / max(p_inc, 1e-9)) & (inc == 1)
    return inc, np.where(up, 1, np.where(dn, 0, inc))


def _set(name, inc, cand, sha=None):
    sha = sha or f"{name}-sha"
    return SetScores(name, list(map(float, cand)), list(map(float, inc)), sha, sha)


def _cfg(**kw):
    base = dict(m_f=0.03, m_a=0.03, alpha=0.05, min_n_fresh=500, min_n_anchor=500, draws=2000, seed=1)
    base.update(kw)
    return TwoSetGateConfig(**base)


def test_promotes_when_both_sets_are_non_inferior():
    f_inc, f_cand = _paired(800, 0.70, 0.74, seed=1)
    a_inc, a_cand = _paired(600, 0.70, 0.70, seed=2)
    d = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg())
    assert d.promote and d.status == "promoted" and d.reason_codes == ["ok"]
    assert {c["check"] for c in d.checks if "p_raw" in c} == {"fresh", "anchor"}


def test_refuses_when_fresh_is_clearly_worse_even_if_anchor_is_fine():
    f_inc, f_cand = _paired(800, 0.75, 0.62, seed=3)
    a_inc, a_cand = _paired(600, 0.70, 0.70, seed=4)
    d = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg())
    assert not d.promote and d.status == "refused" and "fresh_inferior" in d.reason_codes and "anchor_inferior" not in d.reason_codes


def test_refuses_when_anchor_is_clearly_worse_even_if_fresh_improves():
    f_inc, f_cand = _paired(800, 0.65, 0.72, seed=5)
    a_inc, a_cand = _paired(600, 0.75, 0.62, seed=6)
    d = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg())
    assert not d.promote and d.status == "refused" and "anchor_inferior" in d.reason_codes and "fresh_inferior" not in d.reason_codes


def test_hash_mismatch_is_an_error_not_a_decision():
    f_inc, f_cand = _paired(800, 0.7, 0.8, seed=7)
    a_inc, a_cand = _paired(600, 0.7, 0.8, seed=8)
    bad = SetScores("fresh", list(map(float, f_cand)), list(map(float, f_inc)), "sha-A", "sha-B")
    d = evaluate_two_set_gate(bad, _set("anchor", a_inc, a_cand), _cfg())
    assert not d.promote and d.status == "error" and "hash_mismatch" in d.reason_codes
    assert not any("p_raw" in c for c in d.checks)           # no statistics were computed on unpaired data


def test_row_count_mismatch_nan_and_empty_are_errors():
    f_inc, f_cand = _paired(800, 0.7, 0.8, seed=9)
    a_inc, a_cand = _paired(600, 0.7, 0.8, seed=10)
    short = SetScores("fresh", list(map(float, f_cand))[:-1], list(map(float, f_inc)), "s", "s")
    assert evaluate_two_set_gate(short, _set("anchor", a_inc, a_cand), _cfg()).status == "error"
    nan = list(map(float, f_cand)); nan[3] = float("nan")
    assert evaluate_two_set_gate(SetScores("fresh", nan, list(map(float, f_inc)), "s", "s"), _set("anchor", a_inc, a_cand), _cfg()).status == "error"
    assert evaluate_two_set_gate(SetScores("fresh", [], [], "s", "s"), _set("anchor", a_inc, a_cand), _cfg()).status == "error"


def test_too_few_rows_refuses_and_says_how_many():
    f_inc, f_cand = _paired(300, 0.7, 0.9, seed=11)
    a_inc, a_cand = _paired(600, 0.7, 0.9, seed=12)
    d = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg())
    assert not d.promote and d.status == "refused" and "insufficient_rows" in d.reason_codes
    assert any("300" in r and "500" in r for r in d.reasons)


def test_unavailable_set_refuses_with_its_reason():
    f_inc, f_cand = _paired(800, 0.7, 0.8, seed=13)
    d = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), None, _cfg(), unavailable={"anchor": "anchor_not_ready"})
    assert not d.promote and d.status == "refused" and "anchor_not_ready" in d.reason_codes


def test_holm_adjusts_both_pvalues_and_is_stricter_than_none():
    ok, adj = promote_from_pvalues({"fresh": 0.03, "anchor": 0.04}, alpha=0.05, multiplicity="holm")
    assert adj == pytest.approx(dict(zip(["fresh", "anchor"], holm_correct([0.03, 0.04]))))
    assert not ok                                              # 0.03 * 2 = 0.06 >= 0.05
    ok_none, adj_none = promote_from_pvalues({"fresh": 0.03, "anchor": 0.04}, alpha=0.05, multiplicity="none")
    assert ok_none and adj_none == {"fresh": 0.03, "anchor": 0.04}
    ok2, _ = promote_from_pvalues({"fresh": 0.01, "anchor": 0.04}, alpha=0.05, multiplicity="holm")
    assert ok2
    with pytest.raises(ValueError):
        promote_from_pvalues({"fresh": 0.01}, alpha=0.05, multiplicity="bonferroni?")


def test_margin_decides_whether_a_tie_is_promotable():
    f_inc, f_cand = _paired(800, 0.70, 0.70, seed=14)
    a_inc, a_cand = _paired(600, 0.70, 0.70, seed=15)
    tie_loose = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg(m_f=0.04, m_a=0.04))
    tie_zero = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg(m_f=0.0, m_a=0.0))
    assert tie_loose.promote
    assert not tie_zero.promote                                # a tie cannot be shown to be no worse at margin 0


def test_exact_mcnemar_is_recorded_and_is_the_test_at_margin_zero():
    f_inc, f_cand = _paired(800, 0.65, 0.75, seed=16)
    a_inc, a_cand = _paired(600, 0.65, 0.70, seed=17)
    d = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg(m_f=0.0, m_a=0.0))
    by = {c["check"]: c for c in d.checks if "p_raw" in c}
    assert by["fresh"]["test"] == "exact one-sided McNemar" and by["fresh"]["mcnemar_p_superiority"] is not None
    d2 = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg())
    assert {c["check"]: c for c in d2.checks if "p_raw" in c}["fresh"]["test"] == "paired bootstrap"
    assert {c["check"]: c for c in d2.checks if "p_raw" in c}["fresh"]["mcnemar_p_superiority"] is not None


def test_policy_anchor_only_ignores_fresh_and_fresh_only_ignores_anchor():
    f_inc, f_cand = _paired(800, 0.75, 0.55, seed=18)           # fresh is terrible
    a_inc, a_cand = _paired(600, 0.70, 0.71, seed=19)
    anchor_only = evaluate_two_set_gate(None, _set("anchor", a_inc, a_cand), _cfg(use_fresh=False))
    assert anchor_only.promote                                  # blind to the fresh damage, by design
    fresh_only = evaluate_two_set_gate(_set("fresh", f_inc, f_cand), None, _cfg(use_anchor=False))
    assert not fresh_only.promote and "fresh_inferior" in fresh_only.reason_codes
    with pytest.raises(ValueError):
        evaluate_two_set_gate(None, None, _cfg(use_fresh=False, use_anchor=False))


def test_missing_required_set_is_an_error():
    a_inc, a_cand = _paired(600, 0.7, 0.8, seed=20)
    d = evaluate_two_set_gate(None, _set("anchor", a_inc, a_cand), _cfg())
    assert d.status == "error" and not d.promote


def test_decision_is_json_serialisable_complete_and_deterministic():
    f_inc, f_cand = _paired(800, 0.70, 0.73, seed=21)
    a_inc, a_cand = _paired(600, 0.70, 0.70, seed=22)
    args = (_set("fresh", f_inc, f_cand), _set("anchor", a_inc, a_cand), _cfg())
    d1, d2 = evaluate_two_set_gate(*args), evaluate_two_set_gate(*args)
    blob = json.dumps(d1.to_dict())
    assert json.loads(blob)["status"] == d1.status
    assert d1.to_dict() == d2.to_dict()
    for c in (c for c in d1.checks if "p_raw" in c):
        assert {"check", "n", "delta", "ci95", "p_raw", "p_adjusted", "margin", "test", "eval_sha", "passed"} <= set(c)


def test_existing_single_set_gate_is_unchanged():
    f_inc, f_cand = _paired(2000, 0.80, 0.86)
    d = evaluate_gate(f_cand, f_inc, GateConfig("accuracy", require_improvement=True), candidate_eval_sha="e", incumbent_eval_sha="e")
    assert d.promote and "status" not in d.to_dict()
