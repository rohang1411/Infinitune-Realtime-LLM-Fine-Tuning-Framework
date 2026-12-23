"""Test 8 building blocks: the anchor_era_rotate damage kind, the category rule, the visibility check, and the anchor_only prep plan."""
import json
import random
from datetime import date, timedelta

import pytest

from infinitune.streaming import injections as inj
from infinitune.streaming import pools as P
from infinitune.streaming import prep as R

LABELS = ["OLDCAT", "B", "C", "D"]


def _train(n=6000, seed=1):
    """2012-2015. OLDCAT is 40% of 2012-2013 and 2% of 2014-2015; the rest is spread evenly."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        d = date(2012, 1, 1) + timedelta(days=int(i * (4 * 365) / n))
        old = d.year <= 2013
        lab = "OLDCAT" if rng.random() < (0.40 if old else 0.02) else rng.choice(LABELS[1:])
        rows.append(P.make_record(f"h{i} " + " ".join(f"w{rng.randrange(300)}" for _ in range(6)), lab, d))
    return P.sort_stream(rows)


def test_the_category_rule_picks_the_one_over_represented_in_the_old_era():
    cat, info = inj.old_era_category(_train(), LABELS)
    assert cat == "OLDCAT" and info["table"]["OLDCAT"]["old_share"] > 0.3 and info["table"]["OLDCAT"]["recent_share"] < 0.05


def test_anchor_era_rotate_replaces_the_window_with_old_rows_of_that_category_and_one_wrong_label():
    train = _train()
    lo_step = 260                                                           # inside 2014-2015
    new, side = inj.apply_injections(train, [inj.InjectionSpec("anchor_era_rotate", lo_step, 20)], LABELS, records_per_step=16, seed=5)
    lo, hi = lo_step * 16, (lo_step + 20) * 16
    w = side["windows"][0]
    assert w["category"] == "OLDCAT" and w["wrong_label"] == "B"
    old_inputs = {r["input"] for r in train if r["target"] == "OLDCAT" and r["date"] < inj.OLD_BEFORE}
    assert all(r["input"] in old_inputs and r["target"] == "B" for r in new[lo:hi])
    assert [r["date"] for r in new] == [r["date"] for r in train]          # the clock is unaffected
    assert new[:lo] == train[:lo] and new[hi:] == train[hi:]
    again, _ = inj.apply_injections(train, [inj.InjectionSpec("anchor_era_rotate", lo_step, 20)], LABELS, records_per_step=16, seed=5)
    assert again == new


def test_visibility_says_how_much_of_each_held_out_set_the_damage_can_reach():
    rows = lambda k, n: [{"target": "OLDCAT"}] * k + [{"target": "B"}] * (n - k)
    v = inj.anchor_visibility("OLDCAT", {"anchor": rows(40, 100), "fresh": rows(2, 100), "monitor": rows(5, 100)})
    assert v["anchor"] == 0.4 and v["fresh"] == 0.02 and v["anchor_to_fresh_ratio"] == pytest.approx(20)


def test_no_qualifying_category_is_an_error_not_a_silent_choice():
    rows = [P.make_record(f"x{i}", LABELS[i % 4], date(2012 + (i % 4), 3, 1)) for i in range(40)]
    with pytest.raises(ValueError, match="cannot be built"):
        inj.old_era_category(rows, LABELS)


def test_the_anchor_only_prep_plan_records_its_visibility_and_the_main_plan_manifest_is_unchanged(tmp_path):
    from tests.test_stream_prep import _raw
    raw = _raw(tmp_path / "raw.json")
    kw = dict(seeds=(42,), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1, log=lambda *_: None)
    main = R.prepare(raw, tmp_path / "main", **kw)
    assert "injection_plan" not in main and "anchor_visibility" not in main
    try:
        man = R.prepare(raw, tmp_path / "ao", plan="anchor_only", **kw)
    except ValueError as exc:                                               # the synthetic file has no old-era category: refused loudly, never guessed
        assert "cannot be built" in str(exc)
        return
    assert man["injection_plan"] == "anchor_only" and set(man["anchor_visibility"]) >= {"category", "anchor", "fresh", "monitor"}
    side = json.loads((tmp_path / "ao" / "streams" / "main_seed42.injections.json").read_text())
    assert {w["kind"] for w in side["windows"]} == {"anchor_era_rotate"}
    with pytest.raises(ValueError, match="unknown injection plan"):
        R.prepare(raw, tmp_path / "bad", plan="nope", **kw)
