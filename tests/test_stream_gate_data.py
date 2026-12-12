"""Held-out pools, windows, leak guard and injections for the streaming gate."""

import json
import random
from datetime import date, timedelta

import pytest

from infinitune.streaming import injections as inj
from infinitune.streaming import pools as P

LABELS = ["A", "B", "C", "D"]
WORDS = "market music storm vote game star trade court school budget rocket planet river coffee garden bridge senate camera".split()


def _headline(i, rng):
    return f"{' '.join(rng.choice(WORDS) for _ in range(6))} number {i}"


def _corpus(n=6000, start=date(2012, 1, 1), days=6 * 365, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        d = start + timedelta(days=int(i * days / n))
        out.append(P.make_record(_headline(i, rng), rng.choice(LABELS), d))
    return out


def test_normalization_makes_cosmetic_variants_one_row():
    assert P.record_id("  Hello   World!! ") == P.record_id("hello world")
    assert P.record_id("Hello, World") != P.record_id("hello world")      # internal punctuation is kept on purpose
    assert P.record_id("hello world") != P.record_id("hello there")
    assert P.normalize_text("Café  NEWS...") == "café news"


def test_pools_are_disjoint_exhaustive_and_stable():
    recs = P.dedupe(_corpus())[0]
    rules = P.PoolRules()
    pools = P.split_pools(recs, rules)
    ids = [r["id"] for p in P.POOLS for r in pools[p]]
    assert len(ids) == len(set(ids)) == len(recs)                     # disjoint and nothing lost
    assert set(ids) == {r["id"] for r in recs}
    again = P.split_pools(list(reversed(recs)), rules)
    assert {p: [r["id"] for r in pools[p]] for p in P.POOLS} == {p: [r["id"] for r in again[p]] for p in P.POOLS}   # order-independent
    n = len(recs)
    assert 0.06 < len(pools["fresh"]) / n < 0.10 and 0.10 < len(pools["monitor"]) / n < 0.14


def test_anchor_comes_from_early_years_only():
    pools = P.split_pools(P.dedupe(_corpus())[0], P.PoolRules())
    assert pools["anchor"] and all(P.parse_date(r["date"]).year <= 2013 for r in pools["anchor"])


def test_dedupe_drops_same_text_and_conflicting_labels():
    a = P.make_record("Same story today", "A", "2012-01-02")
    a2 = P.make_record("same story today!", "A", "2012-03-04")
    c1 = P.make_record("Conflicted headline", "A", "2012-01-02")
    c2 = P.make_record("conflicted headline", "B", "2012-01-05")
    blank = P.make_record("  ...  ", "A", "2012-01-02")
    kept, rep = P.dedupe([a2, a, c1, c2, blank])
    assert [r["date"] for r in kept] == ["2012-01-02"] and kept[0]["input"] == "Same story today"
    assert rep["dropped_same_label_duplicates"] == 1 and rep["dropped_conflicting_label_rows"] == 2 and rep["dropped_empty"] == 1


def test_near_duplicates_are_removed_from_train_only():
    base = "senate votes on the new budget plan after a long debate in washington today"
    held = [P.make_record(base, "A", "2013-02-01")]
    train = [P.make_record(base + " again", "A", "2013-02-02"),                 # near-duplicate of a held-out row
             P.make_record("a completely different story about rivers and rockets in the garden", "B", "2013-02-03")]
    kept, rep = P.drop_near_duplicates(train, held, threshold=0.6)
    assert [r["input"] for r in kept] == [train[1]["input"]] and rep["train_dropped_near_duplicate"] == 1 and rep["heldout"] == 1


def test_stream_is_sorted_by_date_then_id():
    recs = list(reversed(_corpus(300)))
    s = P.sort_stream(recs)
    assert [(r["date"], r["id"]) for r in s] == sorted((r["date"], r["id"]) for r in s)


def test_fresh_window_never_contains_rows_after_the_clock():
    pools = P.split_pools(P.dedupe(_corpus(20000))[0], P.PoolRules())
    for clock in ("2012-08-01", "2013-06-15", "2015-12-31"):
        rows, info = P.fresh_window(pools["fresh"], clock, n_fresh=50, n_fresh_max=400)
        assert rows and max(r["date"] for r in rows) <= clock
        assert info["n"] == len(rows) <= 400


def test_fresh_window_grows_backward_then_flags_insufficient():
    rows = [P.make_record(f"row {i}", "A", date(2014, 1, 1) + timedelta(days=i)) for i in range(0, 200, 2)]    # 100 rows over 200 days
    got, info = P.fresh_window(rows, "2014-07-19", window_days=60, max_window_days=120, n_fresh=90)
    assert info["window_days"] == 120 and not info["sufficient"] and len(got) < 90
    got2, info2 = P.fresh_window(rows, "2014-07-19", window_days=60, max_window_days=365, n_fresh=90)
    assert info2["sufficient"] and info2["window_days"] > 60


def test_fresh_window_cap_keeps_the_most_recent_rows():
    rows = [P.make_record(f"row {i}", "A", date(2014, 1, 1) + timedelta(days=i)) for i in range(300)]
    got, info = P.fresh_window(rows, "2014-10-27", window_days=365, n_fresh=10, n_fresh_max=50)
    assert len(got) == 50 and info["n_before_cap"] > 50 and got[-1]["date"] == "2014-10-27"


def test_anchor_is_not_usable_before_its_newest_row():
    anchor = [P.make_record("old a", "A", "2012-05-01"), P.make_record("old b", "A", "2013-11-20")]
    assert P.anchor_ready_after(anchor) == "2013-11-20"
    assert not P.anchor_usable(anchor, "2013-11-19") and P.anchor_usable(anchor, "2013-11-20")
    assert not P.anchor_usable([], "2020-01-01")


def test_monitor_window_is_strictly_in_the_future_of_the_clock():
    rows = [P.make_record(f"m {i}", "A", date(2014, 1, 1) + timedelta(days=i)) for i in range(400)]
    got, info = P.monitor_window(rows, "2014-03-01", horizon_days=100)
    assert got and min(r["date"] for r in got) > "2014-03-01" and max(r["date"] for r in got) <= "2014-06-09"


def test_runtime_leak_guard_flags_a_heldout_row_in_training():
    pools = P.split_pools(P.dedupe(_corpus(3000))[0], P.PoolRules())
    held = [r["id"] for p in ("fresh", "monitor", "anchor") for r in pools[p]]
    guard = P.LeakGuard(held)
    assert not any(guard.is_leak(r["input"]) for r in pools["train"])
    leaked = pools["fresh"][0]
    assert guard.is_leak(leaked["input"]) and guard.leaks == [leaked["id"]]
    assert guard.is_leak(pools["monitor"][0]["id"], is_id=True)


def test_manifest_verification_detects_a_changed_file(tmp_path):
    rows = P.dedupe(_corpus(200))[0]
    sha = P.write_jsonl(tmp_path / "fresh.jsonl", rows)
    (tmp_path / "manifest.json").write_text(json.dumps({"files": {"fresh.jsonl": {"sha256": sha}}}), encoding="utf-8")
    assert P.verify_pool_manifest(tmp_path)["files"]["fresh.jsonl"]["sha256"] == sha
    (tmp_path / "fresh.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        P.verify_pool_manifest(tmp_path)


# ------------------------------------------------------------------ injections
def _train(n=4000, seed=1):
    rng = random.Random(seed)
    return P.sort_stream([P.make_record(_headline(i, rng), LABELS[i % len(LABELS)], date(2014, 1, 1) + timedelta(days=i // 4)) for i in range(n)])


def test_injections_change_only_their_windows_and_match_the_sidecar():
    train = _train()
    specs = [inj.InjectionSpec("rotate60", 40, 20), inj.InjectionSpec("single_shuffled", 120, 20)]
    new, side = inj.apply_injections(train, specs, LABELS, records_per_step=16, seed=7)
    assert len(new) == len(train)
    changed_idx = {c["index"] for c in side["changed"]}
    for i, (a, b) in enumerate(zip(train, new)):
        if i not in changed_idx:
            assert a == b
        else:
            assert 40 * 16 <= i < 60 * 16 or 120 * 16 <= i < 140 * 16
    w = side["windows"][0]
    rate = sum(1 for c in side["changed"] if w["start_index"] <= c["index"] < w["end_index"]) / (w["end_index"] - w["start_index"])
    assert 0.5 < rate < 0.7                                               # about 60%
    assert all(c["new_target"] == LABELS[(LABELS.index(c["orig_target"]) + 1) % 4] for c in side["changed"] if c["index"] < 60 * 16)


def test_single_shuffled_window_uses_one_category_and_random_labels_and_keeps_dates():
    train = _train()
    new, side = inj.apply_injections(train, [inj.InjectionSpec("single_shuffled", 50, 10)], LABELS, records_per_step=16, seed=3)
    lo, hi = 50 * 16, 60 * 16
    cat = side["windows"][0]["category"]
    src_inputs = {r["input"] for r in train if r["target"] == cat}
    assert all(r["input"] in src_inputs for r in new[lo:hi])
    assert len({r["target"] for r in new[lo:hi]}) > 1                      # shuffled labels
    assert [r["date"] for r in new] == [r["date"] for r in train]          # the clock is unaffected


def test_injections_are_deterministic_per_seed_and_differ_across_seeds():
    train = _train()
    specs = [inj.InjectionSpec("rotate60", 40, 20)]
    a, _ = inj.apply_injections(train, specs, LABELS, records_per_step=16, seed=1)
    b, _ = inj.apply_injections(train, specs, LABELS, records_per_step=16, seed=1)
    c, _ = inj.apply_injections(train, specs, LABELS, records_per_step=16, seed=2)
    assert a == b and a != c


def test_injection_window_past_the_stream_or_overlapping_is_refused():
    with pytest.raises(ValueError, match="past the end"):
        inj.apply_injections(_train(100), [inj.InjectionSpec("rotate60", 40, 20)], LABELS, records_per_step=16, seed=1)
    with pytest.raises(ValueError, match="overlap"):
        inj.default_schedule(0, 100, 50, plan=(("rotate60", 0.5), ("rotate60", 0.6)))
    with pytest.raises(ValueError, match="unknown injection kind"):
        inj.apply_injections(_train(2000), [inj.InjectionSpec("zap", 1, 1)], LABELS, records_per_step=16, seed=1)


def test_default_schedule_is_aligned_to_checks():
    sch = inj.default_schedule(eval_start_step=700, n_eval_steps=2200, every_k_steps=100)
    assert [s.kind for s in sch] == ["rotate60", "single_shuffled", "rotate60"]
    assert all(s.start_step % 100 == 0 and s.n_steps == 200 for s in sch)


def test_shuffle_within_day_keeps_day_order():
    train = _train(800)
    sh = inj.shuffle_within_day(train, seed=5)
    assert [r["date"] for r in sh] == [r["date"] for r in train] and sh != train
    assert sorted(r["id"] for r in sh) == sorted(r["id"] for r in train)


def test_a_late_window_is_moved_earlier_instead_of_running_off_the_stream():
    sch = inj.default_schedule(0, 788, 100, plan=(("rotate60", 0.22), ("single_shuffled", 0.58)))
    assert [x.start_step for x in sch] == [200, 500] and all(x.start_step + x.n_steps <= 788 for x in sch)
    late = inj.default_schedule(0, 788, 100, plan=(("rotate60", 0.2), ("single_shuffled", 0.95)))
    assert late[1].start_step + late[1].n_steps <= 788 and late[1].start_step % 100 == 0
    main = inj.default_schedule(800, 2150, 100)
    assert [x.start_step for x in main] == [1200, 1900, 2500] and main[-1].start_step + 200 <= 800 + 2150
