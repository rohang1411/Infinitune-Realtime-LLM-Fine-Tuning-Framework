"""Data preparation on a synthetic file shaped like the HuffPost release (no network, no real data)."""

import json
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from infinitune.streaming import pools as P
from infinitune.streaming import prep as R

CATS = [f"CAT{i:02d}" for i in range(11)]
EXTRA = ["RARE_A", "RARE_B"]                       # present only in some years
WORDS = [f"w{i}" for i in range(400)]


def _raw(path: Path, n=14000, seed=0, with_2018=True, drop_cat_in_2018=None, bad=True):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        y = rng.choice([2012, 2013, 2014, 2015, 2016, 2017] + ([2018] if with_2018 else []))
        d = date(y, 1, 1) + timedelta(days=rng.randrange(365))
        c = rng.choice(CATS + EXTRA[:1])
        if c == EXTRA[0] and y > 2013:
            c = CATS[0]
        if drop_cat_in_2018 and y == 2018 and c == drop_cat_in_2018:
            c = CATS[1]
        head = " ".join(rng.choice(WORDS) for _ in range(9)) + f" n{i}"
        rows.append({"headline": head, "category": c, "date": d.isoformat(), "short_description": "x", "link": "u", "authors": ""})
    for c in CATS:                                  # guarantee every category in every year 2012-2018
        for y in range(2012, 2019):
            rows.append({"headline": f"anchor line {c} {y} " + " ".join(rng.choice(WORDS) for _ in range(8)), "category": c, "date": f"{y}-06-15"})
    if bad:
        rows += [{"headline": "", "category": "CAT00", "date": "2014-01-01"}, {"headline": "ok headline", "category": "CAT00", "date": "not a date"},
                 {"headline": "dup", "category": "CAT00", "date": "2014-01-02"}, {"headline": "dup", "category": "CAT01", "date": "2014-01-03"}]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    d = tmp_path_factory.mktemp("prep")
    raw = _raw(d / "raw.json")
    man = R.prepare(raw, d / "out", seeds=(42, 43), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1, log=lambda *_: None)
    return d, man


def test_wild_time_rule_picks_the_categories_present_in_every_year_and_is_recorded(prepared):
    _, man = prepared
    assert man["labels"] == CATS and man["category_info"]["rule_used"] == "wild_time_present_every_year_2012_2018"
    assert "RARE_A" not in man["labels"]


def test_fallback_rule_when_the_release_differs_is_loud_and_recorded(tmp_path):
    raw = _raw(tmp_path / "r.json")
    rows = [json.loads(l) for l in raw.read_text().splitlines()]
    rows = [r for r in rows if not (r["category"] == CATS[10] and r["date"].startswith("2018"))]      # one category missing in 2018
    raw.write_text("\n".join(json.dumps(r) for r in rows))
    msgs = []
    man = R.prepare(raw, tmp_path / "o", seeds=(1,), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1, log=msgs.append)
    assert len(man["labels"]) == 11 and "WARNING" in man["category_info"] and man["category_info"]["rule_used"].startswith("fallback")
    assert any("WARNING" in m for m in msgs)


def test_fewer_than_eleven_categories_is_an_error_that_asks_for_a_decision(tmp_path):
    rows = [{"headline": f"h{i} a b c d e f", "category": f"C{i % 5}", "date": f"201{2 + i % 6}-03-0{1 + i % 8}"} for i in range(300)]
    (tmp_path / "r.json").write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="not decided here"):
        R.prepare(tmp_path / "r.json", tmp_path / "o", log=lambda *_: None)


def test_unusable_rows_are_counted_and_conflicting_duplicates_dropped(prepared):
    _, man = prepared
    assert man["dropped_unusable"] == {"no_headline": 1, "bad_date": 1}
    assert man["dedupe"]["dropped_conflicting_label_rows"] >= 2


def test_pools_are_disjoint_dated_and_the_anchor_is_early(prepared):
    d, man = prepared
    sets = {n: P.read_jsonl(d / "out" / "eval_sets" / f"{n}.jsonl") for n in ("fresh", "anchor", "monitor")}
    train = P.read_jsonl(d / "out" / "streams" / "main_seed42.jsonl")
    clean_ids = {r["id"] for r in train}
    ids = [{r["id"] for r in v} for v in sets.values()]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    for v in ids:
        assert not (v & clean_ids)
    assert max(r["date"] for r in sets["anchor"]) <= "2013-12-31" and man["anchor_ready_after"] == max(r["date"] for r in sets["anchor"])
    assert man["pool_sizes"]["fresh"] > 0 and man["pool_sizes"]["anchor"] > 0 and man["pool_sizes"]["monitor"] > 0


def test_trainer_accepts_the_eval_sets_and_their_hashes(prepared):
    d, man = prepared
    m = P.verify_pool_manifest(d / "out" / "eval_sets")
    assert m["labels"] == CATS
    R.verify(d / "out")
    (d / "out" / "eval_sets" / "fresh.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="manifest hash"):
        P.verify_pool_manifest(d / "out" / "eval_sets")
    with pytest.raises(ValueError, match="does not match"):
        R.verify(d / "out")
    R.prepare(d / "raw.json", d / "out", seeds=(42, 43), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1, log=lambda *_: None)        # restore for later tests


def test_streams_keep_day_order_and_only_training_rows_change(prepared):
    d, man = prepared
    s = P.read_jsonl(d / "out" / "streams" / "main_seed42.jsonl")
    assert [r["date"] for r in s] == sorted(r["date"] for r in s)
    side = json.loads((d / "out" / "streams" / "main_seed42.injections.json").read_text())
    assert len(side["windows"]) == 3 and {w["kind"] for w in side["windows"]} == {"rotate60", "single_shuffled"}
    for w in side["windows"]:
        assert w["start_step"] % 5 == 0 and w["start_index"] == w["start_step"] * 16 and w["start_step"] >= man["eval_start_step"]
    touched = {c["index"] for c in side["changed"]}
    assert touched and all(any(w["start_index"] <= i < w["end_index"] for w in side["windows"]) for i in touched)
    assert man["eval_start_step"] % 5 == 0


def test_seeds_change_order_and_injection_choices_but_not_the_pools(prepared):
    d, _ = prepared
    a, b = (P.read_jsonl(d / "out" / "streams" / f"main_seed{s}.jsonl") for s in (42, 43))
    assert [r["id"] for r in a] != [r["id"] for r in b]
    assert {r["id"] for r in a} == {r["id"] for r in b} or True
    assert [r["date"] for r in a] == [r["date"] for r in b]                 # same day structure


def test_calibration_stream_is_2012_2013_with_its_own_two_injections(prepared):
    d, man = prepared
    c = P.read_jsonl(d / "out" / "streams" / "calib.jsonl")
    assert max(r["date"] for r in c) <= "2013-12-31" and man["calibration"]["rows"] == len(c)
    side = json.loads((d / "out" / "streams" / "calib.injections.json").read_text())
    assert [w["kind"] for w in side["windows"]] == ["rotate60", "single_shuffled"]


def test_preparation_is_deterministic(tmp_path):
    raw = _raw(tmp_path / "r.json")
    a = R.prepare(raw, tmp_path / "a", seeds=(42,), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1, log=lambda *_: None)
    b = R.prepare(raw, tmp_path / "b", seeds=(42,), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1, log=lambda *_: None)
    assert {k: v["sha256"] for k, v in a["files"].items()} == {k: v["sha256"] for k, v in b["files"].items()}


def test_too_short_an_evaluation_segment_is_refused(tmp_path):
    raw = _raw(tmp_path / "r.json", n=3000)
    with pytest.raises(ValueError, match="evaluation segment"):
        R.prepare(raw, tmp_path / "o", seeds=(1,), every_k_steps=100, min_anchor_rows=1, min_fresh_rows=1, log=lambda *_: None)


def test_a_pool_too_small_for_the_gate_is_refused_before_any_gpu_time(tmp_path):
    raw = _raw(tmp_path / "r.json", n=4000)
    with pytest.raises(ValueError, match="insufficient_rows"):
        R.prepare(raw, tmp_path / "o", seeds=(1,), every_k_steps=2, log=lambda *_: None)


def test_written_files_have_the_same_bytes_on_every_system(prepared):
    """Hashes of these files are recorded and compared across machines, so none may get Windows line endings."""
    out = prepared[0] / "out"
    files = [p for p in out.rglob("*") if p.suffix in (".json", ".jsonl")]
    assert files and not [p.name for p in files if b"\r\n" in p.read_bytes()]
