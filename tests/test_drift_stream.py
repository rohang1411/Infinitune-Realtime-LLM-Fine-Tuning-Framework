import json
import random

import pytest

from benchmarks.drift_stream import correctness_from_predictions, drift_report


def bern(p, n, seed):
    r = random.Random(seed)
    return [int(r.random() < p) for _ in range(n)]


def test_real_degradation_after_boundary_is_detected_with_a_delay():
    rep = drift_report([("a", bern(0.9, 600, 1)), ("b", bern(0.4, 600, 2))])
    assert rep["status"] == "ok"
    b = rep["boundaries"]["b"]
    assert b["first_detection"] is not None and b["first_detection"] >= 600
    assert 0 <= b["delay_examples"] <= 300
    assert rep["false_alarms"] == 0


def test_no_degradation_means_not_detected_not_invented():
    rep = drift_report([("a", bern(0.85, 300, 3)), ("b", bern(0.85, 300, 4))])
    assert rep["boundaries"]["b"]["first_detection"] is None
    assert rep["boundaries"]["b"]["delay_examples"] is None


def test_degradation_inside_the_first_segment_is_a_false_alarm():
    rep = drift_report([("a", bern(0.95, 150, 5) + bern(0.4, 150, 6)), ("b", bern(0.4, 150, 7))])
    assert rep["false_alarms"] >= 1


def test_weak_shift_with_a_small_window_is_honestly_not_detected():
    # a real property of ADWIN at delta=0.002 with a 200-wide cap: a 0.9 -> 0.5 drop is below its bound
    rep = drift_report([("a", bern(0.9, 300, 1)), ("b", bern(0.5, 300, 2))], max_window_size=200)
    assert rep["boundaries"]["b"]["first_detection"] is None


def test_short_segments_are_flagged_underpowered():
    assert drift_report([("a", [1] * 12), ("b", [0] * 12)])["underpowered"] is True


def test_needs_two_real_segments_and_valid_values():
    assert drift_report([("a", [1, 0, 1])])["status"] == "not_run"
    assert drift_report([("a", [1]), ("b", [])])["status"] == "not_run"
    with pytest.raises(ValueError):
        drift_report([("a", [1, 2]), ("b", [1, 0])])


def test_correctness_reads_real_prediction_files(tmp_path):
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"id": 1, "label": 1, "prediction": "positive"}, {"id": 2, "label": 0, "prediction": "positive"},
        {"id": 3, "label": 0, "prediction": "other"}]), encoding="utf-8")
    assert correctness_from_predictions(p) == [1, 0, 0]
