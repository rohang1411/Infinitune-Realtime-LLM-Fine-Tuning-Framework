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
