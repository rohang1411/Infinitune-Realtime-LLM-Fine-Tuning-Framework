"""The GPU-time ceiling (stop and ask instead of spending) and the progress-copy tolerance of the resume path."""

import json
from types import SimpleNamespace

import pytest

from infinitune.streaming import experiment as E
from infinitune.streaming.controller import GateController


def _world(tmp_path, *, rows=48000, train_s_per_step=1.0, gate_s=60.0, checks=8, seeds=(1, 2, 3), probe_wall=1800.0):
    d = tmp_path / "w"
    (d / "data").mkdir(parents=True)
    (d / "data" / "prep_manifest.json").write_text(json.dumps({"files": {f"streams/main_seed{s}.jsonl": {"rows": rows} for s in seeds}}))
    (d / "calibration" / "gate").mkdir(parents=True)
    steps = checks * 100
    (d / "calibration" / "run_meta.json").write_text(json.dumps({"total_wall_s": steps * train_s_per_step + gate_s * checks, "train_wall_s": steps * train_s_per_step, "gate_wall_s": gate_s * checks}))
    (d / "calibration" / "gate" / "checks.jsonl").write_text("\n".join(json.dumps({"step": 100 * (i + 1)}) for i in range(checks)))
    (d / "stages").mkdir()
    (d / "stages" / "probe.done").write_text(json.dumps({"wall_s": probe_wall}))
    return d


def test_estimate_uses_the_measured_speed_and_counts_a_kafka_run(tmp_path):
    s = E.Settings(seeds=(1, 2, 3))
    est = E.estimate_hours(_world(tmp_path, train_s_per_step=0.5, gate_s=20.0), s)
    steps = 48000 / 16                                             # 3000 per seed
    per_seed = steps * 0.5 + (steps / 100) * 20.0 * 1.3
    assert est["per_seed_h"][0] == pytest.approx(per_seed / 3600)
    spent = 1800.0 + (800 * 0.5 + 8 * 20.0)
    assert est["spent_h"] == pytest.approx(spent / 3600)
    assert est["predicted_total_h"] == pytest.approx((spent + 3 * per_seed + 1.1 * per_seed) / 3600)
    assert est["within_ceiling"] is True


def test_a_slow_machine_goes_over_the_ceiling_and_a_finished_seed_is_not_counted_again(tmp_path):
    s = E.Settings(seeds=(1, 2, 3))
    w = _world(tmp_path, train_s_per_step=2.5, gate_s=90.0)
    est = E.estimate_hours(w, s)
    assert est["within_ceiling"] is False and est["predicted_total_h"] > 4.0
    (w / "stages" / "main_seed1.done").write_text("{}")
    assert E.estimate_hours(w, s)["remaining_main_h"] == pytest.approx(est["remaining_main_h"] * 2 / 3)


def test_a_calibration_without_checks_is_an_error_not_a_guess(tmp_path):
    w = _world(tmp_path)
    (w / "calibration" / "gate" / "checks.jsonl").write_text("")
    with pytest.raises(RuntimeError, match="no gate checks"):
        E.estimate_hours(w, E.Settings(seeds=(1,)))


def test_resume_drops_a_half_written_last_line_but_refuses_damage_in_the_middle(tmp_path):
    out = tmp_path / "gate"
    (out / "scores").mkdir(parents=True)
    rows = [json.dumps({"step": s}) for s in (100, 200, 300)]
    (out / "checks.jsonl").write_text("\n".join(rows) + '\n{"step": 40')
    (out / "gate_decisions.jsonl").write_text("\n".join(rows) + "\n")
    for s in (100, 200, 300):
        (out / "scores" / f"check_{s:07d}.npz").write_bytes(b"x")
    me = SimpleNamespace(out=out)
    GateController.truncate_logs_after(me, 200)
    assert [json.loads(x)["step"] for x in (out / "checks.jsonl").read_text().splitlines()] == [100, 200]
    assert not (out / "scores" / "check_0000300.npz").exists() and (out / "scores" / "check_0000200.npz").exists()
    (out / "checks.jsonl").write_text(rows[0] + "\n{broken\n" + rows[1] + "\n")
    with pytest.raises(ValueError, match="damaged"):
        GateController.truncate_logs_after(me, 200)


def test_the_ceiling_counts_this_campaign_only_and_a_written_approval_raises_it(tmp_path, monkeypatch):
    s = E.Settings(seeds=(1, 2, 3))
    w = _world(tmp_path, train_s_per_step=1.15, gate_s=35.6)               # about the speed measured on the T4 (4.6 h for the campaign, 6 h with the Kafka run)
    monkeypatch.delenv("INFINITUNE_BUDGET_APPROVED_H", raising=False)
    est = E.estimate_hours(w, s)
    assert est["predicted_this_campaign_h"] < est["predicted_total_h"] and est["predicted_total_h"] - est["predicted_this_campaign_h"] == pytest.approx(est["kafka_run_allowance_h"])
    assert est["ceiling_h"] == 4.0 and est["within_ceiling"] is False
    monkeypatch.setenv("INFINITUNE_BUDGET_APPROVED_H", "3.0")             # an approval can never LOWER the settings' own ceiling
    assert E.estimate_hours(w, s)["ceiling_h"] == 4.0
    monkeypatch.setenv("INFINITUNE_BUDGET_APPROVED_H", str(est["predicted_this_campaign_h"] + 0.1))
    again = E.estimate_hours(w, s)
    assert again["within_ceiling"] is True and again["ceiling_h"] == pytest.approx(est["predicted_this_campaign_h"] + 0.1)
    monkeypatch.setenv("INFINITUNE_BUDGET_APPROVED_H", "four")
    with pytest.raises(SystemExit, match="not a number"):
        E.estimate_hours(w, s)
