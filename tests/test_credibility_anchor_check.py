"""Test 8 step 1: the visibility check runs on a HuffPost-shaped file, records the shares and applies the rule written in advance."""
import json

import pytest

from infinitune.credibility import anchor_check as AC
from tests.test_stream_prep import _raw


@pytest.mark.parametrize("vis,verdict", [({"anchor": 0.30, "anchor_to_fresh_ratio": 6.0}, "POSSIBLE"), ({"anchor": 0.30, "anchor_to_fresh_ratio": 2.0}, "NOT POSSIBLE ON THIS DATA"),
                                         ({"anchor": 0.05, "anchor_to_fresh_ratio": 9.0}, "NOT POSSIBLE ON THIS DATA"), ({"anchor": 0.2, "anchor_to_fresh_ratio": None}, "POSSIBLE"),
                                         ({"anchor": None}, "NOT RUN")])
def test_the_rule(vis, verdict):
    assert AC.decide(vis) == verdict


def test_end_to_end_on_a_synthetic_release(tmp_path):
    raw = _raw(tmp_path / "raw.json")
    res = AC.run(tmp_path / "out", raw=raw, prep_kw=dict(seeds=(42,), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1), log=lambda *_: None)
    assert res["status"] == "ok" and res["verdict"] in ("POSSIBLE", "NOT POSSIBLE ON THIS DATA")
    assert set(res["visibility"]) >= {"category", "anchor", "fresh", "monitor", "anchor_to_fresh_ratio"} and res["category_choice"]["table"]
    assert json.loads((tmp_path / "out" / AC.FILENAME).read_text())["summary_table"]["columns"][0] == "damaged category"


def test_a_missing_file_is_not_run_never_a_verdict(tmp_path):
    res = AC.run(tmp_path / "out", raw=tmp_path / "nope.json", log=lambda *_: None)
    assert res["status"] == "error" and res["verdict"] == "NOT RUN"


def test_registered_for_studies():
    from infinitune.bench import studies
    assert studies.KINDS[AC.KIND] == AC.FILENAME and AC.KIND in studies.CREDIBILITY_TITLES


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """What a results zip holds: prep_manifest.json and eval_sets/, here from a main-plan prep of the synthetic release, plus the same data prepared with the anchor_only plan."""
    from infinitune.streaming import prep as R
    d = tmp_path_factory.mktemp("saved")
    raw = _raw(d / "raw.json")
    kw = dict(seeds=(42,), every_k_steps=5, min_anchor_rows=1, min_fresh_rows=1, log=lambda *_: None)
    R.prepare(raw, d / "main", **kw)
    return d / "main", R.prepare(raw, d / "ao", plan="anchor_only", **kw)


def test_saved_held_out_sets_give_the_same_answer_as_the_raw_file(saved, tmp_path):
    data, full = saved
    res = AC.run_saved(tmp_path / "out", data)
    assert res["status"] == "ok" and res["visibility"] == full["anchor_visibility"] and res["window_shares"] is None


def test_window_shares_are_reported_but_do_not_change_the_verdict(saved, tmp_path):
    data, full = saved
    man = json.loads((data / "prep_manifest.json").read_text())
    every, last = man["every_k_steps"], man["eval_start_step"] + man["n_eval_steps"]
    checks = tmp_path / "checks.jsonl"
    checks.write_text("".join(json.dumps({"step": s, "clock": "2016-06-30"}) + "\n" for s in range(every, last + every, every)))
    res = AC.run_saved(tmp_path / "out", data, checks=checks)
    assert res["verdict"] == AC.decide(full["anchor_visibility"])
    assert len(res["window_shares"]) == 4 and all(0 <= w["fresh_window"] <= 1 and w["n_fresh_window"] for w in res["window_shares"])
    assert "does not change the verdict" in (tmp_path / "out" / "report.md").read_text()


def test_saved_sets_that_do_not_match_the_manifest_are_refused(saved, tmp_path):
    import shutil
    shutil.copytree(saved[0], tmp_path / "data")
    f = tmp_path / "data" / "eval_sets" / "anchor.jsonl"
    f.write_text("".join(f.read_text().splitlines(keepends=True)[1:]))
    res = AC.run_saved(tmp_path / "out", tmp_path / "data")
    assert res["verdict"] == "NOT RUN" and "does not match the hash" in res["reason"]
