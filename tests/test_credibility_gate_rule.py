"""The post hoc re-judging of recorded candidates under both burdens of proof."""
import numpy as np

from infinitune.credibility import gate_rule as G


def _sets(gained, lost, n=600):
    inc = np.r_[np.ones(n // 2), np.zeros(n - n // 2)]
    cand = np.r_[np.zeros(lost), np.ones(n // 2 - lost), np.ones(gained), np.zeros(n - n // 2 - gained)]
    return {"fresh": (cand, inc)}


def test_the_two_rules_differ_only_on_unproven_changes():
    small, clear_loss, clear_gain = _sets(12, 10), _sets(2, 60), _sets(60, 2)
    for rule, want in (("prove_ok", [False, False, True]), ("refuse_worse", [True, False, True])):
        assert [G.decide(s, rule, 0.0, draws=500, seed=0) for s in (small, clear_loss, clear_gain)] == want


def test_counts_separate_good_harmful_and_damage_levels():
    pairs = [{"delta": 0.02, "sets": _sets(12, 10)}, {"delta": -0.05, "sets": _sets(2, 60)}]
    cycles = [{"level": "clean", "sets": _sets(12, 10)}, {"level": "flip50", "sets": _sets(2, 60)}]
    res = G.rejudge(pairs, cycles, draws=500)
    row = {(r["rule"], r["margin"]): r for r in res["stream"]}
    assert row["prove_ok", 0.0]["good_refused"] == 1 and row["refuse_worse", 0.0]["good_refused"] == 0 and row["refuse_worse", 0.0]["harmful_promoted"] == 0
    levels = {(d["rule"], d["margin"]): d["promoted_by_level"] for d in res["damage"]}
    assert levels["refuse_worse", 0.0] == {"clean": [1, 1], "flip50": [0, 1]} and levels["prove_ok", 0.0] == {"clean": [0, 1], "flip50": [0, 1]}
    assert "post hoc" in G.render(res)
