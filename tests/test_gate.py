import time

import numpy as np
import pytest

from infinitune.eval.gate import GateConfig, ModelRegistry, evaluate_gate


def _scores(n, p, seed):
    return (np.random.default_rng(seed).random(n) < p).astype(int)


def _paired(n, p_inc, p_cand, seed=0):
    rng = np.random.default_rng(seed)
    inc = (rng.random(n) < p_inc).astype(int)
    # candidate agrees with incumbent except on a random subset, giving a paired improvement of about p_cand-p_inc
    flip_up = (rng.random(n) < max(p_cand - p_inc, 0) / max(1 - p_inc, 1e-9)) & (inc == 0)
    flip_dn = (rng.random(n) < max(p_inc - p_cand, 0) / max(p_inc, 1e-9)) & (inc == 1)
    return inc, np.where(flip_up, 1, np.where(flip_dn, 0, inc))


def test_clear_improvement_is_promoted_with_an_explanation():
    inc, cand = _paired(2000, 0.80, 0.86)
    d = evaluate_gate(cand, inc, GateConfig("accuracy", require_improvement=True), candidate_eval_sha="e", incumbent_eval_sha="e")
    assert d.promote and d.delta > 0.03 and d.ci95[0] > 0 and any("primary accuracy" in r for r in d.reasons)


def test_label_flip_poisoning_is_blocked():
    """5% of training labels flipped lowers accuracy; the gate must refuse (plan WP-1.1 acceptance, simulated scores)."""
    inc, cand = _paired(2000, 0.85, 0.70)
    d = evaluate_gate(cand, inc, GateConfig("accuracy", noninferiority_margin=0.01), candidate_eval_sha="e", incumbent_eval_sha="e")
    assert not d.promote and d.delta < 0 and "does not reject" in d.reasons[0]


def test_noise_level_change_is_not_promoted_when_improvement_required():
    rng = np.random.default_rng(3)
    inc = (rng.random(1000) < 0.8).astype(int)
    flip = rng.random(1000) < 0.03                              # symmetric disagreement: pure noise
    cand = np.where(flip, 1 - inc, inc)
    d = evaluate_gate(cand, inc, GateConfig("accuracy", require_improvement=True), candidate_eval_sha="e", incumbent_eval_sha="e")
    assert not d.promote


def test_noninferior_candidate_passes_when_only_equivalence_is_required():
    inc, cand = _paired(3000, 0.80, 0.80, seed=4)
    d = evaluate_gate(cand, inc, GateConfig("accuracy", noninferiority_margin=0.03), candidate_eval_sha="e", incumbent_eval_sha="e")
    assert d.promote


def test_different_eval_sets_or_rows_or_tiny_n_are_refused():
    inc, cand = _paired(500, 0.8, 0.9)
    assert "hash mismatch" in evaluate_gate(cand, inc, GateConfig("a"), candidate_eval_sha="x", incumbent_eval_sha="y").reasons[0]
    assert not evaluate_gate(cand[:-1], inc, GateConfig("a"), candidate_eval_sha="e", incumbent_eval_sha="e").promote
    assert "not enough evidence" in evaluate_gate(cand[:50], inc[:50], GateConfig("a"), candidate_eval_sha="e", incumbent_eval_sha="e").reasons[0]
    assert not evaluate_gate([], [], GateConfig("a"), candidate_eval_sha="e", incumbent_eval_sha="e").promote


def test_guardrails_block_and_unmeasured_guardrails_cannot_be_waived():
    inc, cand = _paired(2000, 0.8, 0.88)
    cfg = GateConfig("accuracy", require_improvement=True, guardrail_tolerance={"format_valid_rate": 0.01, "stop_rate": 0.02})
    ok = evaluate_gate(cand, inc, cfg, candidate_eval_sha="e", incumbent_eval_sha="e",
                       guardrail_values={"format_valid_rate": {"candidate": 0.99, "incumbent": 0.99}, "stop_rate": {"candidate": 0.97, "incumbent": 0.98}})
    assert ok.promote
    bad = evaluate_gate(cand, inc, cfg, candidate_eval_sha="e", incumbent_eval_sha="e",
                        guardrail_values={"format_valid_rate": {"candidate": 0.90, "incumbent": 0.99}, "stop_rate": {"candidate": 0.98, "incumbent": 0.98}})
    assert not bad.promote and any("format_valid_rate regressed" in r for r in bad.reasons)
    missing = evaluate_gate(cand, inc, cfg, candidate_eval_sha="e", incumbent_eval_sha="e", guardrail_values={})
    assert not missing.promote and any("not measured" in r for r in missing.reasons)


def test_lower_is_better_metrics_flip_the_sign():
    rng = np.random.default_rng(0)
    inc = rng.normal(2.0, 0.3, 1000)
    cand = inc - 0.15 + rng.normal(0, 0.05, 1000)
    d = evaluate_gate(cand, inc, GateConfig("heldout_loss", higher_is_better=False, require_improvement=True), candidate_eval_sha="e", incumbent_eval_sha="e")
    assert d.promote and d.delta > 0.1                       # reported in 'better' units


def test_registry_promote_requires_gate_unless_manual_and_rollback_is_instant():
    reg = ModelRegistry()
    for v in ("v1", "v2", "v3"):
        reg.register(v, adapter_sha=v * 8, template_hash="t", base_model="m")
    inc, cand = _paired(1000, 0.8, 0.9)
    good = evaluate_gate(cand, inc, GateConfig("a", require_improvement=True), candidate_eval_sha="e", incumbent_eval_sha="e")
    reg.promote("v1", None, manual=True, actor="rohan")
    reg.promote("v2", good)
    bad = evaluate_gate(inc, cand, GateConfig("a", require_improvement=True), candidate_eval_sha="e", incumbent_eval_sha="e")
    with pytest.raises(PermissionError):
        reg.promote("v3", bad)
    with pytest.raises(PermissionError):
        reg.promote("v3", None)
    assert reg.promoted == "v2"
    t0 = time.perf_counter()
    assert reg.rollback("regression seen online") == "v1"
    assert time.perf_counter() - t0 < 0.1 and reg.promoted == "v1"
    assert [h["action"] for h in reg.history] == ["promote", "promote", "rollback"]
    with pytest.raises(RuntimeError):
        reg.rollback()


def test_registry_refuses_incompatible_adapters_and_duplicates():
    reg = ModelRegistry()
    reg.register("a", adapter_sha="1", template_hash="t1", base_model="m")
    reg.register("b", adapter_sha="2", template_hash="t2", base_model="m")
    reg.promote("a", None, manual=True)
    with pytest.raises(PermissionError):
        reg.promote("b", None, manual=True)
    with pytest.raises(ValueError):
        reg.register("a", adapter_sha="9", template_hash="t", base_model="m")
    with pytest.raises(KeyError):
        reg.promote("zzz", None, manual=True)


# ------------------------------------------------------------------------------------------------ refuse only when proven worse
def _pair(n, gained, lost):
    """0/1 scores where the candidate wins ``gained`` rows the incumbent missed and loses ``lost`` rows it had."""
    inc = [1.0] * (n // 2) + [0.0] * (n - n // 2)
    cand = [0.0] * lost + [1.0] * (n // 2 - lost) + [1.0] * gained + [0.0] * (n - n // 2 - gained)
    return cand, inc


def test_an_unproven_difference_is_promoted_only_under_the_worse_rule():
    from infinitune.eval.gate import GateConfig, evaluate_gate
    cand, inc = _pair(200, 10, 12)                                                    # one point down, far from conclusive either way
    kw = {"candidate_eval_sha": "a", "incumbent_eval_sha": "a"}
    assert evaluate_gate(cand, inc, GateConfig(primary="accuracy"), **kw).promote is False
    out = evaluate_gate(cand, inc, GateConfig(primary="accuracy", refuse_only_if_worse=True), **kw)
    assert out.promote is True and out.p_value > 0.05
    bad, inc = _pair(400, 2, 60)
    refused = evaluate_gate(bad, inc, GateConfig(primary="accuracy", refuse_only_if_worse=True), **kw)
    assert refused.promote is False and "proven worse" in refused.reasons[0]
    with pytest.raises(ValueError, match="opposite"):
        evaluate_gate(cand, inc, GateConfig(primary="accuracy", refuse_only_if_worse=True, require_improvement=True), **kw)


def test_two_set_worse_rule_blocks_only_the_set_that_is_proven_worse():
    from infinitune.eval.gate import SetScores, TwoSetGateConfig, evaluate_two_set_gate
    ok_c, ok_i = _pair(600, 20, 22)
    bad_c, bad_i = _pair(600, 2, 80)
    cfg = TwoSetGateConfig(refuse_only_if_worse=True, m_f=0.01, m_a=0.01, draws=1000)
    fine = evaluate_two_set_gate(SetScores("fresh", ok_c, ok_i, "f", "f"), SetScores("anchor", ok_c, ok_i, "a", "a"), cfg)
    assert fine.promote and fine.status == "promoted" and fine.reason_codes == ["ok"]
    out = evaluate_two_set_gate(SetScores("fresh", ok_c, ok_i, "f", "f"), SetScores("anchor", bad_c, bad_i, "a", "a"), cfg)
    assert not out.promote and out.reason_codes == ["anchor_worse"]
    short = evaluate_two_set_gate(SetScores("fresh", ok_c[:100], ok_i[:100], "f", "f"), SetScores("anchor", ok_c, ok_i, "a", "a"), cfg)
    assert not short.promote and short.reason_codes == ["insufficient_rows"]           # too little evidence still refuses
