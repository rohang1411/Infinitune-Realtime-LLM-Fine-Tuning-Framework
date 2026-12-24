"""Serving capacity estimator: memory arithmetic, the rate at a latency SLO, calibration from a load-test sweep, the CLI, and the whole load-test
study run on the SIMULATED engine (no model; its numbers test the plumbing, they are not measurements)."""

import functools
import json

import pytest

from infinitune.fit.estimator import arch_from_catalog
from infinitune.serve import capacity as C
from infinitune.serve.sim_backend import SimParams

QWEN05 = "Qwen/Qwen2.5-0.5B-Instruct"


def test_kv_cache_bytes_and_memory_breakdown_follow_the_architecture():
    a = arch_from_catalog(QWEN05)
    assert C.kv_bytes_per_token(a) == 2 * 24 * 2 * 64 * 2                    # K and V x layers x kv heads x head dim x fp16
    w = C.Workload(prompt_tokens=250, output_tokens=6)                         # 256 tokens = 16 blocks of 16
    m = C.cost_model_from_hardware(a, C.gpu_spec("t4"), w, reserve_gb=1.0, max_num_seqs=10 ** 6)
    mem = m.memory
    assert mem["tokens_per_sequence"] == 256 and mem["weights_gb"] == pytest.approx(494e6 * 2 / 2 ** 30, abs=1e-3)
    kv_gb = 16 * 0.9 - mem["weights_gb"] - mem["lora_gb"] - 1.0
    assert mem["kv_cache_gb"] == pytest.approx(kv_gb, abs=1e-2)
    assert mem["sequences_by_memory"] == int(kv_gb * 2 ** 30 // (12288 * 256)) == m.max_seqs
    assert C.gpu_spec("Tesla T4")["id"] == "t4" and C.gpu_spec("a100_80")["mem_gb"] == 80
    with pytest.raises(KeyError, match="not in the hardware catalog"):
        C.gpu_spec("tpu-v5")


def test_a_model_that_does_not_fit_is_said_plainly_and_quantised_weights_fit():
    a = arch_from_catalog("Qwen/Qwen2.5-7B-Instruct")
    w = C.Workload()
    p = C.predict(C.cost_model_from_hardware(a, C.gpu_spec("t4"), w), w)
    assert p["fits"] is False and p["qps_at_slo"] == 0.0 and "memory" in p["limited_by"] and "Does not fit" in C.render_markdown(p)
    q = C.predict(C.cost_model_from_hardware(a, C.gpu_spec("t4"), w, dtype="int4"), w)
    assert q["fits"] is True and q["qps_at_slo"] == 0.0 and "even one request" in q["limited_by"]     # fits, but 128 tokens take > 2 s on a T4's bandwidth
    slow_ok = C.Workload(slo_p95_ms=10_000)
    assert C.predict(C.cost_model_from_hardware(a, C.gpu_spec("t4"), slow_ok, dtype="int4"), slow_ok)["qps_at_slo"] > 0


def test_rate_at_slo_is_littles_law_on_the_cost_model_and_tighter_slos_give_less():
    m = C.CostModel(prefill_s_per_token=0.0001, step_base_s=0.01, step_per_seq_s=0.001, max_seqs=64, source="t")
    w = C.Workload(prompt_tokens=100, output_tokens=50, slo_p95_ms=1500)
    p = C.predict(m, w, C.Calibration(tail_factor=1.0, max_utilization=1.0))
    row = next(r for r in p["curve"] if r["concurrency"] == p["concurrency_at_slo"])
    b = row["concurrency"]
    e2e = 50 * (0.01 + 0.001 * b) + b * 0.01
    assert row["e2e_ms"] == pytest.approx(e2e * 1000, rel=1e-6) and row["qps"] == pytest.approx(b / e2e, rel=1e-3)
    assert row["p95_ms"] <= 1500 and (b == 64 or next(r for r in p["curve"] if r["concurrency"] == b + 1)["p95_ms"] > 1500)
    tight = C.predict(m, C.Workload(prompt_tokens=100, output_tokens=50, slo_p95_ms=800), C.Calibration(tail_factor=1.0, max_utilization=1.0))
    assert tight["qps_at_slo"] < p["qps_at_slo"] and "latency SLO" in tight["limited_by"]
    impossible = C.predict(m, C.Workload(prompt_tokens=100, output_tokens=50, slo_p95_ms=10))
    assert impossible["qps_at_slo"] == 0.0 and "even one request" in impossible["limited_by"]
    engine_cap = C.predict(C.CostModel(0.0001, 0.01, 0.0001, max_seqs=4), C.Workload(100, 50, 60000), C.Calibration(max_utilization=1.0))
    assert engine_cap["concurrency_at_slo"] == 4 and "max_num_seqs" in engine_cap["limited_by"]
    headroom = C.predict(C.CostModel(0.0001, 0.01, 0.0001, max_seqs=4), C.Workload(100, 50, 60000), C.Calibration(max_utilization=0.9))
    assert headroom["qps_at_slo"] == pytest.approx(0.9 * headroom["saturation_qps"], rel=1e-3) and "90%" in headroom["limited_by"]


def _synthetic_sweep(true: C.CostModel, w: C.Workload, overhead: float, tail: float, levels):
    """Load-test levels a system following ``true`` would produce (mean latency by Little's law), plus its true maximum at the SLO."""
    rows = []
    for b in levels:
        eng = true.engine_time(b, w)
        q = b / eng
        mean = eng + overhead
        rows.append({"qps": round(q, 4), "achieved_qps": q, "latency_ms": {"mean": mean * 1000, "p50": mean * 1000, "p95": tail * mean * 1000},
                     "ttft_ms": {"p50": (true.prefill_s_per_token * w.prompt_tokens + true.step(b) + overhead) * 1000}, "mean_completion_tokens": w.output_tokens,
                     "slo": {"verdict": "pass"}})
    truth = C.predict(C.CostModel(true.prefill_s_per_token, true.step_base_s, true.step_per_seq_s, true.max_seqs, overhead), w,
                      C.Calibration(tail_factor=tail, max_utilization=0.9))
    return {"levels": rows, "max_qps_at_slo": truth["qps_at_slo"], "saturated": True}, truth


def test_calibration_recovers_a_known_slowdown_and_overhead_and_predicts_the_knee_out_of_sample():
    nominal = C.CostModel(prefill_s_per_token=0.0002, step_base_s=0.004, step_per_seq_s=0.0005, max_seqs=32)
    true = C.CostModel(prefill_s_per_token=0.0003, step_base_s=0.006, step_per_seq_s=0.00075, max_seqs=32)     # the real engine is 1.5x slower
    w = C.Workload(prompt_tokens=40, output_tokens=32, slo_p95_ms=900)
    sweep, truth = _synthetic_sweep(true, w, overhead=0.02, tail=1.3, levels=[0.5, 1, 2, 4, 6, 8, 12])
    cal, rep = C.calibrate(nominal, w, sweep)
    assert cal.prefill_scale == pytest.approx(1.5, rel=0.03) and cal.overhead_s == pytest.approx(0.02, abs=0.003) and cal.tail_factor == pytest.approx(1.3, rel=0.01)
    assert rep["independent"] is True and max(rep["fit_levels"]) < sweep["max_qps_at_slo"]
    assert abs(rep["relative_error"]) < 0.05 and abs(rep["uncalibrated_relative_error"]) > 0.2      # calibration fixes a 1.5x model error
    again = C.Calibration.from_dict(json.loads(json.dumps(cal.to_dict())))
    assert again == cal
    with pytest.raises(ValueError, match="no passing level"):
        C.calibrate(nominal, w, {"levels": [], "max_qps_at_slo": None})


def test_calibration_with_few_levels_is_marked_not_independent(tmp_path):
    nominal = C.CostModel(0.0002, 0.004, 0.0005, max_seqs=16)
    w = C.Workload(40, 16, 2000)
    sweep, _ = _synthetic_sweep(nominal, w, overhead=0.0, tail=1.2, levels=[4])
    cal, rep = C.calibrate(nominal, w, sweep)
    assert rep["independent"] is False and "all passing levels" in cal.source
    path = tmp_path / "cal.json"
    cal.save(path)
    assert C.Calibration.load(path) == cal


def test_simulated_engine_cost_model_is_exact_by_construction():
    p = SimParams(max_num_seqs=8, prefill_s_per_token=0.0002, decode_base_s=0.004, decode_per_seq_s=0.0005)
    m = C.cost_model_from_sim(p)
    assert (m.prefill_s_per_token, m.step_base_s, m.step_per_seq_s, m.max_seqs) == (0.0002, 0.004, 0.0005, 8)
    assert m.step(8) == pytest.approx(p.step_seconds(8))


def test_capacity_cli_prints_an_estimate_and_refuses_unknown_gpus(tmp_path):
    from typer.testing import CliRunner
    from infinitune.cli import app
    r = CliRunner().invoke(app, ["capacity", "gpt2-medium", "--gpu", "t4", "--json"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output[r.output.index("{"):])
    assert out["fits"] and out["qps_at_slo"] > 0 and out["estimate"] is True and out["memory"]["kv_bytes_per_token"] == 2 * 24 * 16 * 64 * 2
    assert CliRunner().invoke(app, ["capacity", "gpt2-medium", "--gpu", "nope"]).exit_code == 1
    md = CliRunner().invoke(app, ["capacity", "gpt2-medium", "--gpu", "a100_80"])
    assert md.exit_code == 0 and "ESTIMATE, not a measurement" in md.output


def test_load_study_on_the_simulated_engine_end_to_end_and_into_the_studies_ledger(tmp_path):
    from infinitune.bench import studies
    from infinitune.bench.load_study import run_load_study, summary_rows
    p = SimParams(max_num_seqs=4, prefill_s_per_token=0.0001, decode_base_s=0.002, decode_per_seq_s=0.0004)
    res = run_load_study(tmp_path, engines=("simulated", "broken"), levels=(4, 8, 400), duration_s=1.5, warmup_s=0.3, max_tokens=8, slo_p95_ms=400,
                         refine_steps=1, sim_params=p, cooldown_s=0.0, runners={"broken": lambda ctx: (_ for _ in ()).throw(RuntimeError("no GPU here"))})
    assert res["status"] == "ok" and res["kind"] == "loadtest"
    sim, vllm = res["engines"]
    assert sim["status"] == "ok" and sim["simulated"] is True and vllm["status"] == "error" and "no GPU here" in vllm["reason"]
    sw = sim["paths"]["via_infinitune"]
    assert sw["levels"][0]["slo"]["verdict"] == "pass" and sw["first_failing_qps"] is not None and sw["max_qps_at_slo"] >= 4
    assert sim["capacity"]["status"] == "ok" and "relative_error" in sim["capacity"]["check"]
    rows = summary_rows(res)
    assert rows[0]["simulated"] is True and rows[1]["status"] == "error"
    out = tmp_path / "bench" / "loadtest"
    rep = (out / "report.md").read_text(encoding="utf-8")
    assert "SIMULATED" in rep and "ESTIMATE" in rep and "error: RuntimeError" in rep
    sd = tmp_path / "studies"
    g = studies.ingest_studies(out, sd, label="sim check")
    assert len(g["added"]) == 1 and studies.ingest_studies(out, sd)["skipped_duplicates"] == g["added"]
    md = studies.render_studies_md(sd)
    assert "Fixed-QPS load test" in md and "SIMULATED, not a measurement" in md


def test_load_study_without_adapters_records_the_failure(tmp_path):
    from infinitune.bench.load_study import run_load_study

    def broken_loader(*a, **k):
        raise RuntimeError("dataset unavailable")
    res = run_load_study(tmp_path, engines=("peft",), loaders={"alpaca": broken_loader}, levels=(1,), duration_s=0.5)
    assert res["status"] == "error" and res["reason"].startswith("adapter:")
    assert json.loads((tmp_path / "bench" / "loadtest" / "loadtest_result.json").read_text())["status"] == "error"


def test_loadtest_cli_against_a_running_server_then_capacity_calibrates_from_its_output(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from infinitune.serve import loadtest as L
    from infinitune.cli import app
    from infinitune.serve import AdapterRouter, create_serving_app
    from infinitune.serve.local_server import BackgroundServer
    from infinitune.serve.sim_backend import SimBackend
    p = SimParams(max_num_seqs=4, prefill_s_per_token=0.0001, decode_base_s=0.002, decode_per_seq_s=0.0004)
    be = SimBackend(p, adapters=["v1"])
    out = tmp_path / "sweep.json"
    slo = 5000                                  # this checks the CLI hand-over, not speed: the simulated answer takes about 20 ms, but busy CI machines have added more than 700 ms
    # the same for the load generator's own lag: on a busy CI machine it sent requests 164 ms late, which rightly makes a level "inconclusive" in a real study
    monkeypatch.setattr(L, "LoadSpec", functools.partial(L.LoadSpec, max_lag_ms=slo))
    try:
        with BackgroundServer(create_serving_app(be, AdapterRouter("v1"))) as srv:
            r = CliRunner().invoke(app, ["loadtest", srv.url, "--model", "v1", "--levels", "4,8,200", "--duration", "1.5", "--warmup", "0.3", "--max-tokens", "8",
                                         "--slo-p95-ms", str(slo), "--out", str(out)])
    finally:
        be.close()
    assert r.exit_code == 0, r.output
    res = json.loads(out.read_text())
    assert res["max_qps_at_slo"] >= 4 and out.with_suffix(".md").is_file() and "Maximum sustainable rate" in r.output
    cal = tmp_path / "cal.json"
    c = CliRunner().invoke(app, ["capacity", "gpt2-medium", "--gpu", "t4", "--prompt-tokens", "10", "--output-tokens", "8", "--slo-p95-ms", str(slo),
                                 "--calibrate-from", str(out), "--save-calibration", str(cal)])
    assert c.exit_code == 0, c.output
    assert "Calibration check" in c.output and C.Calibration.load(cal).source.startswith("load test")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"kind": "loadtest", "engines": [{"status": "ok", "simulated": True}]}))
    assert CliRunner().invoke(app, ["capacity", "gpt2-medium", "--calibrate-from", str(bad)]).exit_code == 1
