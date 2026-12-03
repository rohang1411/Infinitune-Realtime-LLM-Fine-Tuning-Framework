"""The ablation suite trains and scores real adapters; nothing is drawn from a distribution."""

import json

import pytest

from benchmarks.ablation import (
    ARMS, run_ablation, run_ablation_suite, train_and_score_arm,
)
from infinitune.testing import imdb_like_rows, tiny_peft_loader


@pytest.fixture(scope="module")
def loader():
    return tiny_peft_loader()


def test_arm_is_deterministic_and_really_trains(loader):
    train, ev = imdb_like_rows(24, 1), imdb_like_rows(8, 2)
    a1 = train_and_score_arm(ARMS[0], 7, train, ev, model_loader=loader, steps=4, max_seq_length=48)
    a2 = train_and_score_arm(ARMS[0], 7, train, ev, model_loader=loader, steps=4, max_seq_length=48)
    assert a1["first_step_loss"] == a2["first_step_loss"]
    assert a1["accuracy"] == a2["accuracy"] and a1["_correct"] == a2["_correct"]
    assert a1["norm_max"] > 0 and a1["steps"] == 4
    # more steps change the weights, so the (real) loss path must differ from the 4-step run
    a3 = train_and_score_arm(ARMS[0], 7, train, ev, model_loader=loader, steps=8, max_seq_length=48)
    assert a3["mean_train_loss"] != a1["mean_train_loss"]


def test_arms_differ_for_the_reasons_they_claim(loader):
    train, ev = imdb_like_rows(24, 1), imdb_like_rows(8, 2)
    out = {a["name"]: train_and_score_arm(a, 3, train, ev, model_loader=loader, steps=4, max_seq_length=48)
           for a in ARMS}
    # no masking also trains on the prompt, so its first-step loss is over different tokens
    assert out["arm_b_no_masking"]["first_step_loss"] != out["arm_a_all_on"]["first_step_loss"]
    # an unclipped arm reports a gradient norm it did not clip; clipped arms report the pre-clip norm too
    assert out["arm_c_no_clipping"]["norm_max"] > 0
    assert out["arm_a_all_on"]["response_truncated_share"] == 0.0


def test_right_truncation_cuts_responses_when_prompt_is_too_long(loader):
    long_rows = [{"id": i, "text": "word " * 80, "label": i % 2} for i in range(8)]
    ev = imdb_like_rows(4, 5)
    right = train_and_score_arm(ARMS[3], 1, long_rows, ev, model_loader=loader, steps=2, max_seq_length=32)
    left = train_and_score_arm(ARMS[0], 1, long_rows, ev, model_loader=loader, steps=2, max_seq_length=32)
    assert right["response_truncated_share"] == 1.0
    assert left["response_truncated_share"] == 0.0


def test_summary_needs_two_seeds_before_it_calls_a_winner(loader, tmp_path):
    train, ev = imdb_like_rows(24, 1), imdb_like_rows(8, 2)
    one = run_ablation(train, ev, model_loader=loader, seeds=[1], steps=2, max_seq_length=48, out_dir=tmp_path / "one")
    assert one["status"] == "ok"
    assert all(c["conclusion"] == "inconclusive" for c in one["comparisons"].values())
    two = run_ablation(train, ev, model_loader=loader, seeds=[1, 2], steps=2, max_seq_length=48, out_dir=tmp_path / "two")
    for c in two["comparisons"].values():
        assert c["seeds_paired"] == 2 and c["conclusion"] in {"better", "worse", "inconclusive"}
    raw = (tmp_path / "two" / "raw.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(raw) == 8 and "_correct" not in json.loads(raw[0])
    assert two["provenance"]["metric_version"] == "ablation/2" and two["provenance"]["n"] == 8


def test_failure_is_reported_not_replaced(tmp_path):
    def broken(seed):
        raise OSError("cannot load model")

    s = run_ablation(imdb_like_rows(8), imdb_like_rows(4), model_loader=broken, seeds=[1], steps=1,
                     out_dir=tmp_path)
    assert s["status"] == "error" and "cannot load" in s["reason"]
    assert "arms" not in s and "comparisons" not in s


def test_suite_without_data_is_not_run(tmp_path, monkeypatch):
    class Run:
        directory = tmp_path

    class Args:
        profile = "smoke"
        offline = True
        data_dir = str(tmp_path / "empty")

    s = run_ablation_suite(Run(), Args())
    assert s["status"] == "not_run" and "arms" not in s
