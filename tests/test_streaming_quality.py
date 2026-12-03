"""
Unit tests for WP-20: Streaming quality suite and offline parity bounds verification.
"""

from pathlib import Path
import json
import pytest

from benchmarks.streaming_quality import (
    wilson_score_interval,
    percentile_bootstrap_ci,
    compute_streaming_metrics,
    check_parity_bounds,
    run_streaming_quality_suite,
    RUN10_FINAL_ACCURACY,
)

ROOT = Path(__file__).resolve().parents[1]


def test_wilson_score_interval():
    low, high = wilson_score_interval(3306, 4000)
    assert 0.81 <= low <= 0.82
    assert 0.83 <= high <= 0.84
    # no rows: there is no interval, and none is invented
    assert wilson_score_interval(0, 0) is None


def test_compute_streaming_metrics():
    preds = []
    for i in range(80):
        preds.append({"id": f"p{i}", "gold": "positive", "pred": "positive", "raw": "positive", "correct": True})
    for i in range(80):
        preds.append({"id": f"n{i}", "gold": "negative", "pred": "negative", "raw": "negative", "correct": True})
    for i in range(20):
        preds.append({"id": f"pw{i}", "gold": "positive", "pred": "negative", "raw": "negative", "correct": False})
    for i in range(20):
        preds.append({"id": f"po{i}", "gold": "negative", "pred": "other", "raw": "unrelated", "correct": False})
    m = compute_streaming_metrics(preds)
    assert m["total"] == 200 and m["correct"] == 160
    assert m["accuracy"] == 0.8000 and m["other_rate"] == 0.1000
    assert m["f1_macro"] > m["f1_with_other"]
    assert m["dilution_pct"] > 0.0 and m["mcc"] > 0.5


def test_parity_is_non_inferiority_so_a_better_model_passes():
    assert check_parity_bounds(RUN10_FINAL_ACCURACY) is True
    assert check_parity_bounds(0.8200) is True
    assert check_parity_bounds(0.9000) is True          # better than the reference must not fail
    assert check_parity_bounds(0.7500) is False
    assert check_parity_bounds(0.9000, mode="equivalent") is False
    with pytest.raises(ValueError):
        check_parity_bounds(0.8, mode="nope")


class _Args:
    profile = "smoke"
    live_config = str(ROOT / "configs" / "imdb_quantitative.yaml")


class _Run:
    def __init__(self, d):
        self.directory = d


def test_no_checkpoints_means_not_run_and_no_numbers(tmp_path, monkeypatch):
    import benchmarks.streaming_quality as sq

    class NoCkpts:
        def __init__(self, cfg):
            pass

        def list_checkpoints(self):
            return []

    monkeypatch.setattr(sq, "CheckpointManager", NoCkpts)
    summary = run_streaming_quality_suite(_Run(tmp_path), _Args())
    assert summary["status"] == "not_run"
    assert "final_accuracy" not in summary and "curve" not in summary
    assert not (tmp_path / "streaming_quality" / "curve.csv").exists()
    assert json.loads((tmp_path / "streaming_quality" / "summary.json").read_text())["status"] == "not_run"


def test_checkpoints_are_scored_by_a_real_model_pass(tmp_path, monkeypatch):
    """Scores a real (tiny) adapter-less checkpoint directory through the shared evaluator path."""
    import benchmarks.repro_eval as repro
    import benchmarks.streaming_quality as sq
    from infinitune.testing import build_tiny_lm, build_tiny_tokenizer, imdb_like_rows

    tok = build_tiny_tokenizer()
    tok.pad_token = tok.eos_token
    monkeypatch.setattr(repro, "load_model",
                        lambda *a, **k: (build_tiny_lm(len(tok)).eval(), tok, "cpu"))
    ck = tmp_path / "ck" / "run_a" / "step_000050"
    ck.mkdir(parents=True)

    class Fake:
        def __init__(self, cfg):
            pass

        def list_checkpoints(self):
            return [{"name": "step_000050", "step": 50, "path": str(ck), "run": "run_a"}]

    monkeypatch.setattr(sq, "CheckpointManager", Fake)
    summary = run_streaming_quality_suite(_Run(tmp_path / "out"), _Args(), rows=imdb_like_rows(8))
    assert summary["kafka_verified"] is False
    assert summary["steps_scored"] == 2            # base + the checkpoint, both really generated
    assert summary["status"] == "ok"
    assert (tmp_path / "out" / "streaming_quality" / "curve.csv").exists()
