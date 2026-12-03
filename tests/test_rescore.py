import json
import os
import torch
import pytest
from benchmarks.rescore_run import (
    EvalDataUnavailable,
    ReproductionGateError,
    wilson_score_interval,
    percentile_bootstrap_ci,
    compute_step_mcc,
    compute_f1_pair,
    rescore_run,
    run_rescore_suite,
)


def test_wilson_score_interval_properties():
    # Symmetric 50%
    low, high = wilson_score_interval(50, 100)
    assert 0.40 <= low < 0.50
    assert 0.50 < high <= 0.60
    assert round((low + high) / 2.0, 2) == 0.50

    # Boundary 0% and 100%
    low_0, high_0 = wilson_score_interval(0, 100)
    assert low_0 == 0.0
    assert high_0 > 0.0

    low_1, high_1 = wilson_score_interval(100, 100)
    assert low_1 < 1.0
    assert high_1 == 1.0


def test_percentile_bootstrap_ci_properties():
    y_true = ["positive"] * 50 + ["negative"] * 50
    # 80% accuracy
    y_pred = ["positive"] * 40 + ["negative"] * 10 + ["negative"] * 40 + ["positive"] * 10
    
    low, high = percentile_bootstrap_ci(
        y_true, y_pred,
        lambda yt, yp: sum(1 for a, b in zip(yt, yp) if a == b) / float(len(yt)),
        draws=500, seed=42,
    )
    assert 0.70 <= low <= 0.80
    assert 0.80 <= high <= 0.90


def test_dilution_and_mcc_properties():
    y_true = ["positive", "positive", "negative", "negative"]
    y_pred = ["positive", "other", "negative", "negative"]

    mcc = compute_step_mcc(y_true, y_pred)
    assert -1.0 <= mcc <= 1.0

    f1_macro, f1_with_other, dilution = compute_f1_pair(y_true, y_pred)
    assert f1_macro > 0
    assert f1_with_other < f1_macro  # 'other' dilutes F1
    assert dilution > 0


def _tiny_loader(tmp_path):
    """A load_model replacement returning a real (tiny, random) causal LM and BPE tokenizer."""
    from infinitune.testing import build_tiny_lm, build_tiny_tokenizer

    tok = build_tiny_tokenizer()
    tok.pad_token = tok.eos_token

    def loader(model_name, adapter=None, train=False, device=None):
        model = build_tiny_lm(len(tok))
        model.eval()
        return model, tok, "cpu"

    return loader


def test_rescore_real_path_generates_and_scores(tmp_path, monkeypatch):
    from infinitune.testing import imdb_like_rows
    import benchmarks.repro_eval as repro

    monkeypatch.setattr(repro, "load_model", _tiny_loader(tmp_path))
    rows = imdb_like_rows(12)
    out = tmp_path / "out"
    summary = rescore_run(
        checkpoint_root=str(tmp_path / "none"), config_path=None, offline_metrics_path=None,
        out_dir=str(out), include_base=True, enforce_gate=False, rows=rows, model_name="distilgpt2",
        max_seq_length=64, bootstrap_draws=50,
    )
    assert summary["status"] == "ok"
    preds = (out / "predictions" / "step_000000.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(preds) == 12
    first = json.loads(preds[0])
    assert {"id", "label", "prediction", "raw_generation"} <= set(first)
    cur = summary["curve"][0]
    assert cur["status"] == "ok" and 0.0 <= cur["accuracy"] <= 1.0
    # a random tiny model almost never emits a label word: other_rate must be measured, not assumed
    assert cur["other_rate"] > 0.5
    assert summary["reproduction_gate"]["status"] == "not_evaluated"
    assert summary["calibration"]["status"] == "not_run"
    assert summary["provenance"]["dataset_sha"] and summary["provenance"]["n"] == 12


def test_forced_model_failure_yields_error_and_no_prediction_file(tmp_path, monkeypatch):
    import benchmarks.repro_eval as repro
    from infinitune.testing import imdb_like_rows

    def broken(*a, **k):
        raise OSError("simulated: weights could not be loaded")

    monkeypatch.setattr(repro, "load_model", broken)
    out = tmp_path / "out"
    summary = rescore_run(
        checkpoint_root=str(tmp_path / "none"), config_path=None, offline_metrics_path=None,
        out_dir=str(out), include_base=True, enforce_gate=False, rows=imdb_like_rows(6),
        model_name="distilgpt2", max_seq_length=32,
    )
    assert summary["status"] == "error"
    assert "simulated" in summary["reason"]
    assert not list((out / "predictions").glob("*.jsonl"))
    rec = summary["curve"][0]
    assert rec["status"] == "error" and "accuracy" not in rec and "mcc" not in rec
    assert "final_accuracy" not in summary and summary["aauc_trapezoidal"] is None


def test_eval_pool_is_never_synthesised(tmp_path, monkeypatch):
    import benchmarks.rescore_run as rr

    def no_network(*a, **k):
        raise ConnectionError("offline")

    monkeypatch.setattr("datasets.load_dataset", no_network)
    with pytest.raises(EvalDataUnavailable):
        rr.rescore_run(checkpoint_root=str(tmp_path), config_path=None, offline_metrics_path=None,
                       out_dir=str(tmp_path / "o"), enforce_gate=False)


def _stub_evaluator(accuracy_by_checkpoint):
    """Writes predictions with a controlled hit rate (a test double, never used outside tests)."""
    def evaluator(rows, pred_file, model_name, adapter, max_seq_length):
        name = "base" if adapter is None else os.path.basename(adapter.rstrip("/\\"))
        acc = accuracy_by_checkpoint[name]
        hits = int(round(acc * len(rows)))
        with open(pred_file, "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                gold = ("negative", "positive")[r["label"]]
                pred = gold if i < hits else ("positive" if gold == "negative" else "negative")
                f.write(json.dumps({"id": r["id"], "label": r["label"], "prediction": pred,
                                    "raw_generation": pred}) + "\n")
    return evaluator


def test_reproduction_gate_is_computed_from_measurements(tmp_path):
    rows = [{"id": i, "text": "x", "label": i % 2} for i in range(4000)]
    ck = tmp_path / "ck"
    (ck / "step_000100").mkdir(parents=True)
    csv_path = tmp_path / "offline.csv"
    csv_path.write_text("step,accuracy\n100,0.70\n", encoding="utf-8")
    common = dict(checkpoint_root=str(ck), config_path=None, offline_metrics_path=str(csv_path),
                  include_base=False, rows=rows, model_name="distilgpt2", bootstrap_draws=20)

    ok = rescore_run(out_dir=str(tmp_path / "ok"), enforce_gate=True,
                     evaluator=_stub_evaluator({"step_000100": 0.70}), **common)
    assert ok["reproduction_gate"]["status"] == "passed"

    with pytest.raises(ReproductionGateError):
        rescore_run(out_dir=str(tmp_path / "bad"), enforce_gate=True,
                    evaluator=_stub_evaluator({"step_000100": 0.60}), **common)

    soft = rescore_run(out_dir=str(tmp_path / "soft"), enforce_gate=False,
                       evaluator=_stub_evaluator({"step_000100": 0.60}), **common)
    assert soft["reproduction_gate"]["status"] == "failed"
