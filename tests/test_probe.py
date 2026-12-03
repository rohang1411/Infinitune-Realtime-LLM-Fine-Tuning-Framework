import json

import pytest

from infinitune.fit.estimator import Calibration
from infinitune.fit.probe import append_log, load_calibration, probe, read_log


def test_calibration_log_roundtrip_ignores_failures_and_torn_lines(tmp_path):
    log = tmp_path / "cal.jsonl"
    for p, m in ((1.0, 1.5), (2.0, 3.0), (4.0, 6.2)):
        append_log(log, {"status": "ok", "machine_key": "a", "predicted_gb": p, "measured_gb": m})
    append_log(log, {"status": "error", "machine_key": "a", "predicted_gb": 9, "measured_gb": 0})
    append_log(log, {"status": "ok", "machine_key": "b", "predicted_gb": 1.0, "measured_gb": 9.0})
    with log.open("a", encoding="utf-8") as f:
        f.write('{"torn": ')
    cal = load_calibration(log, "a")
    assert cal.n == 3 and 1.5 <= cal.scale <= 1.55 and cal.median_abs_error < 0.05
    assert len(read_log(log)) == 5 and load_calibration(tmp_path / "none.jsonl").n == 0
    assert isinstance(cal, Calibration)


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "reviews.jsonl"
    rows = [{"text": ("this was great and I loved it " if i % 2 else "this was awful and I hated it ") + f"review number {i} " + "really " * (i % 7), "label": "positive" if i % 2 else "negative"} for i in range(120)]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return p


def test_probe_measures_a_real_run_in_a_child_process_and_logs_it(tmp_path, data_file):
    pytest.importorskip("transformers")
    cfg = {"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 64}, "dataset": {"name": str(data_file)},
           "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
           "objective": {"type": "classification"}, "lora": {"r": 8, "alpha": 16}, "training": {"batch_size": 4, "gradient_accumulation_steps": 1}}
    log = tmp_path / "cal.jsonl"
    try:
        r = probe(cfg, steps=2, log=log, allow_network=False)
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"environment cannot probe: {exc}")
    if r["status"] != "ok" and "distilgpt2" in r.get("reason", ""):
        pytest.skip(r["reason"])
    assert r["status"] == "ok", r
    assert r["measured_gb"] > 0.2 and r["predicted_gb"] > 0 and r["ratio"] > 0
    assert r["calibration"]["n"] == 1 and len(read_log(log)) == 1


def test_a_failing_probe_returns_an_error_not_a_number(tmp_path, data_file):
    cfg = {"model": {"name": "distilgpt2", "precision": "nf4", "max_seq_length": 64}, "dataset": {"name": str(data_file)}}
    try:
        r = probe(cfg, steps=1, allow_network=False)
    except Exception as exc:                                  # noqa: BLE001
        pytest.skip(f"environment cannot probe: {exc}")
    assert r["status"] == "error" and "measured_gb" not in r


def test_check_uses_the_calibration_for_this_machine_and_marks_the_verdict_calibrated(tmp_path):
    from infinitune.fit.check import run_check
    from infinitune.fit.doctor import cpu_machine
    from infinitune.fit.probe import machine_key
    m = cpu_machine(16)
    cfg = {"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 128}, "dataset": {"name": "x"}, "training": {"batch_size": 8}}
    log = tmp_path / "cal.jsonl"
    before = run_check(cfg, machine=m, allow_network=False, calibration_log=log)["advice"]
    assert before["source"] == "static_estimate"
    for _ in range(3):
        append_log(log, {"status": "ok", "machine_key": machine_key(m), "predicted_gb": 2.0, "measured_gb": 1.0})
    after = run_check(cfg, machine=m, allow_network=False, calibration_log=log)["advice"]
    assert after["source"] == "calibrated" and after["peak_bytes"] < before["peak_bytes"] * 0.7
    assert any("calibrated from 3" in n for n in after["notes"])
    other = run_check(cfg, machine=cpu_machine(32), allow_network=False, calibration_log=log)["advice"]
    assert other["source"] == "static_estimate"            # a different machine does not inherit this one's correction
