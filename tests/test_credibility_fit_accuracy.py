"""Test 7 (fit checker accuracy): rules and bookkeeping with a fake probe, plus the probe's device-memory choice."""
from __future__ import annotations

import json

from infinitune.credibility import fit_accuracy as FA
from infinitune.fit.probe_worker import device_peak

GRID = {"cpu": {"calibration": [("a", "fp32", 128, 4, 8, False), ("a", "fp32", 256, 4, 8, False)],
                "held_out": [("a", "fp32", 512, 4, 8, False), ("b", "fp32", 256, 8, 16, True), ("b", "fp32", 128, 2, 8, False),
                             ("a", "fp32", 64, 2, 8, False), ("b", "fp32", 64, 2, 8, False), ("a", "fp32", 32, 2, 8, False)],
                "oom": [("big", "fp32", 2048, 16, 64, False)]}}


def fake_probe(ratio=2.0, fail=(), oom_verdict="WONT_RUN"):
    def pf(cfg, steps, log, machine):
        seq = cfg["model"]["max_seq_length"]
        if cfg["model"]["name"] == "big":
            return {"status": "error", "reason": "CUDA error: out of memory", "predicted_gb": 90.0, "verdict": oom_verdict}
        if seq in fail:
            return {"status": "error", "reason": "MPS backend out of memory", "predicted_gb": 1.0, "verdict": "RUNS"}
        pred = seq / 100
        return {"status": "ok", "predicted_gb": pred, "measured_gb": pred * ratio, "verdict": "RUNS", "measure": "process_peak_rss"}
    return pf


def test_a_constant_ratio_is_calibrated_away_and_passes(tmp_path):
    res = FA.run(tmp_path, device_class="cpu", grids=GRID, probe_fn=fake_probe(), log=lambda m: None)
    a = res["analysis"]
    assert a["calibration"]["scale"] == 2.0 and a["held_out_median_rel_error_raw"] == 0.5
    assert a["held_out_median_rel_error_calibrated"] == 0.0 and a["verdict"] == "pass"
    saved = json.loads((tmp_path / FA.FILENAME).read_text())
    assert saved["status"] == "ok" and "Fit checker accuracy" in (tmp_path / "report.md").read_text()


def test_runs_verdict_that_ran_out_of_memory_fails_f2(tmp_path):
    res = FA.run(tmp_path, device_class="cpu", grids=GRID, probe_fn=fake_probe(fail=(512,)), log=lambda m: None)
    assert not res["analysis"]["rules"]["F2"]["met"] and res["analysis"]["verdict"] == "fail"


def test_over_memory_config_only_when_asked_and_judged(tmp_path):
    res = FA.run(tmp_path / "a", device_class="cpu", grids=GRID, probe_fn=fake_probe(), log=lambda m: None)
    assert res["rows"]["oom"] == []
    res = FA.run(tmp_path / "b", device_class="cpu", grids=GRID, probe_fn=fake_probe(oom_verdict="RUNS"), include_oom=True, log=lambda m: None)
    assert res["rows"]["oom"][0]["status"] == "error" and not res["analysis"]["rules"]["F2"]["met"]


def test_too_few_held_out_probes_is_inconclusive(tmp_path):
    res = FA.run(tmp_path, device_class="cpu", grids=GRID, probe_fn=fake_probe(fail=(64, 32)), log=lambda m: None)
    assert res["analysis"]["verdict"] == "inconclusive"


def test_probe_exceptions_are_recorded_not_numbers(tmp_path):
    def boom(*a, **k):
        raise RuntimeError("hub unreachable")
    res = FA.run(tmp_path, device_class="cpu", grids=GRID, probe_fn=boom, log=lambda m: None)
    assert res["status"] == "error" and all(r["measured_gb"] is None for r in res["rows"]["held_out"])


def test_every_grid_has_six_held_out_configs_and_valid_configs(tmp_path):
    from infinitune.config import resolve
    data = FA.write_data(tmp_path / "d.jsonl", n=4)
    for dc, g in FA.GRIDS.items():
        assert len(g["calibration"]) == 4 and len(g["held_out"]) == 6, dc
        assert not set(g["held_out"]) & set(g["calibration"])
        for item in g["calibration"] + g["held_out"] + g["oom"]:
            resolve(raw=FA.config_for(item, data))


def test_device_peak_measures_the_training_device():
    assert device_peak("cuda", {"peak_gpu_gb": 3.2}, 0) == (3.2, "cuda_max_memory_allocated")
    assert device_peak("mps", {}, 5_000_000_000) == (5.0, "mps_driver_allocated_sampled")
    gb, what = device_peak("cpu", {}, 0)
    assert what == "process_peak_rss" and gb > 0
