"""The speed probe: what may be adopted, what is refused, and that the speed settings do not change what is computed."""

import dataclasses
import gc
import json
from pathlib import Path

import pytest
import torch

from infinitune.streaming import analysis as A
from infinitune.streaming import experiment as E
from infinitune.streaming import speed as SP

import stream_harness as H

PREREG = Path(__file__).resolve().parents[1] / "reports" / "studies" / "gate-stream-huffpost-v1" / "main_run" / "prereg.json"


def _res(s_per_step, peak=5.0, dist=0.0, failed=None, same=True):
    r = {"s_per_step": s_per_step, "peak_gb": peak, "adapter_rel_distance": dist, "same_math": same}
    if failed:
        r["failed"] = failed
    return r


def test_the_registered_settings_are_a_fixed_point_of_the_guard():
    """The pre-registered HuffPost run was made with the default Settings: continuing it with the same defaults must pass, with any speed setting."""
    if not PREREG.is_file():
        pytest.skip("the stored pre-registration is not in this checkout")
    pre = json.loads(PREREG.read_text())
    s = E.Settings()
    SP.require_same_experiment(s, pre, seed=42)
    s2 = dataclasses.replace(s, gradient_checkpointing=False, cleanup_every_steps=50, gate_batch_size=128, device="cuda", max_gpu_hours=9.0, speed="auto", exploratory_arms=True)
    SP.require_same_experiment(s2, pre, seed=44)


@pytest.mark.parametrize("change", [{"batch_size": 16}, {"accum": 1}, {"lr": 1e-4}, {"lora_r": 8}, {"precision": "bf16"}, {"model": "Qwen/Qwen2.5-1.5B-Instruct"}, {"n_fresh": 400},
                                    {"draws": 100}, {"every_k_steps": 50}, {"lora_dropout": 0.0}])
def test_the_guard_refuses_to_continue_a_registered_run_with_a_changed_experiment_setting(change):
    if not PREREG.is_file():
        pytest.skip("the stored pre-registration is not in this checkout")
    pre = json.loads(PREREG.read_text())
    with pytest.raises(SP.SettingsChanged, match="NOT run"):
        SP.require_same_experiment(dataclasses.replace(E.Settings(), **change), pre, seed=42)


def test_the_guard_refuses_an_unregistered_seed():
    pre = {"settings": dataclasses.asdict(E.Settings()), "seeds": [42, 43, 44], "sha256": "abc"}
    SP.require_same_experiment(E.Settings(), pre, seed=43)
    with pytest.raises(SP.SettingsChanged, match="seed 7"):
        SP.require_same_experiment(E.Settings(), pre, seed=7)


def test_apply_profile_sets_only_speed_settings():
    s = E.Settings()
    changed = SP.apply_profile(s, {"chosen": {"cleanup_every_steps": 50, "gradient_checkpointing": False, "lr": 1.0, "batch_size": 99, "nonexistent": 1}})
    assert s.cleanup_every_steps == 50 and s.gradient_checkpointing is False and s.lr == E.Settings().lr and s.batch_size == 8
    assert set(changed) == {"cleanup_every_steps", "gradient_checkpointing"}


def test_choose_adopts_a_clearly_faster_variant_that_gives_the_same_adapter():
    r = {"as_run": _res(1.10), "cleanup_every_50": _res(0.80), "cleanup_every_50_no_checkpointing": _res(0.55, peak=9.0), "micro_batch_16_not_adopted": _res(0.30, same=False)}
    chosen, notes, name = SP.choose(r, gpu_total_gb=22.0)
    assert chosen == {"cleanup_every_steps": 50, "gradient_checkpointing": False} and name == "cleanup_every_50_no_checkpointing"
    assert "micro_batch_16_not_adopted" not in " ".join(n for n in notes if "adopted so far" in n)


def test_choose_never_adopts_the_variant_that_changes_the_maths_however_fast():
    chosen, _, name = SP.choose({"as_run": _res(1.0), "micro_batch_16_not_adopted": _res(0.1, same=False)}, gpu_total_gb=22.0)
    assert chosen == {} and name == "as_run"


@pytest.mark.parametrize("variant,why", [
    (_res(None, failed="OutOfMemoryError: CUDA out of memory"), "not usable"),
    (_res(0.5, peak=20.0), "above 85%"),
    (_res(0.5, dist=0.5), "differs from the as-run one"),
    (_res(0.5, dist=None), "differs from the as-run one"),
    (_res(1.0), "less than 5% faster"),
    (_res(0.98), "less than 5% faster"),
])
def test_choose_refuses_a_variant_that_fails_runs_out_of_memory_differs_or_is_not_clearly_faster(variant, why):
    chosen, notes, name = SP.choose({"as_run": _res(1.0), "cleanup_every_50": variant}, gpu_total_gb=22.0)
    assert chosen == {} and name == "as_run" and why in " ".join(notes)


def test_choose_needs_the_as_run_timing():
    assert SP.choose({"as_run": _res(None)}, gpu_total_gb=16.0)[0] == {}
    assert SP.choose({}, gpu_total_gb=16.0)[0] == {}


def test_gate_batch_is_raised_only_when_the_scores_agree_and_it_is_clearly_faster():
    ok, _ = SP.choose_gate_batch({32: {"wall_s": 10.0, "agreement": 1.0, "max_abs_logp_diff": 0.0}, 128: {"wall_s": 5.0, "agreement": 0.995, "max_abs_logp_diff": 0.03}}, 32)
    assert ok == 128
    for bad in ({"wall_s": 5.0, "agreement": 0.90, "max_abs_logp_diff": 0.03}, {"wall_s": 5.0, "agreement": 1.0, "max_abs_logp_diff": 3.0},
                {"wall_s": 9.8, "agreement": 1.0, "max_abs_logp_diff": 0.0}, {"failed": "OutOfMemoryError", "wall_s": None}):
        got, _ = SP.choose_gate_batch({32: {"wall_s": 10.0, "agreement": 1.0, "max_abs_logp_diff": 0.0}, 128: bad}, 32)
        assert got == 32


def test_the_gate_scoring_memory_counts_next_to_training_memory():
    """The gate runs inside the training process at every check: training's peak plus the gate's must fit, or a 'faster' setting would make the gate run out of memory mid-run."""
    r = {"as_run": _res(1.0, peak=5.0), "cleanup_every_50_no_checkpointing": _res(0.5, peak=14.0)}
    assert SP.choose(r, gpu_total_gb=22.0, reserve_gb=1.0)[2] == "cleanup_every_50_no_checkpointing"       # 15 GB <= 18.7
    chosen, notes, name = SP.choose(r, gpu_total_gb=22.0, reserve_gb=6.0)                                   # 20 GB > 18.7
    assert name == "as_run" and chosen == {} and "for the gate's scoring" in " ".join(notes)
    gb = {32: {"wall_s": 10.0, "agreement": 1.0, "max_abs_logp_diff": 0.0, "peak_gb": 2.0}, 128: {"wall_s": 4.0, "agreement": 1.0, "max_abs_logp_diff": 0.0, "peak_gb": 9.0}}
    assert SP.choose_gate_batch(gb, 32, train_peak_gb=5.0, gpu_total_gb=22.0)[0] == 128                       # 14 GB fits
    got, notes = SP.choose_gate_batch(gb, 32, train_peak_gb=12.0, gpu_total_gb=22.0)                           # 21 GB does not
    assert got == 32 and "rejected" in " ".join(notes)


def test_median_step_time_skips_warm_up_and_bad_values():
    assert SP.median_step_time([9, 9, 9, 9, 9, 9, 1.0, 1.2, 1.1, 5.0, 1.0]) == pytest.approx(1.1)
    assert SP.median_step_time([1.0, 1.0]) is None
    assert SP.median_step_time([float("nan")] * 20) is None


def test_adapter_distance():
    a = {"x": torch.ones(4), "y": torch.zeros(2)}
    assert SP.adapter_rel_distance(a, {k: v.clone() for k, v in a.items()}) == 0.0
    assert SP.adapter_rel_distance({"x": torch.ones(4) * 1.1, "y": torch.zeros(2)}, a) == pytest.approx(0.1)
    assert SP.adapter_rel_distance(a, {"x": torch.ones(4)}) == float("inf")
    assert SP.adapter_rel_distance({"x": torch.ones(3)}, {"x": torch.ones(4)}) == float("inf")


def _fake_train(times, state=None, fail=()):
    def fn(overrides, tag):
        if tag in fail:
            raise RuntimeError("CUDA out of memory")
        return {"step_times": [3.0] * 6 + [times[tag]] * 20, "peak_gb": 6.0, "state": {"w": torch.ones(8) * (1.0 + (0.001 if tag != "as_run" else 0.0))}}
    return fn


def _fake_gate(base=1.0):
    def fn(bs):
        import numpy as np
        lp = np.tile(np.array([[-1.0, -2.0, -3.0]]), (20, 1))
        return {"wall_s": base * 32 / bs, "logp": lp + (0.001 if bs != 32 else 0.0)}
    return fn


def test_run_probe_end_to_end_with_fake_machine(tmp_path):
    log = []
    prof = SP.run_probe(tmp_path, E.Settings(), train_variant=_fake_train({"as_run": 1.1, "cleanup_every_50": 0.9, "cleanup_every_50_no_checkpointing": 0.6, "micro_batch_16_not_adopted": 0.4}),
                        gate_variant=_fake_gate(), data_ms_per_record=0.4, hardware={"cuda": True, "gpu": "fake", "gpu_memory_gb": 22.0}, log=log.append)
    assert prof["chosen"] == {"cleanup_every_steps": 50, "gradient_checkpointing": False, "gate_batch_size": 128}
    assert prof["predicted_train_speedup"] == pytest.approx(1.1 / 0.6)
    assert (tmp_path / "speed" / "speed_profile.json").is_file() and "micro_batch_16_not_adopted" in (tmp_path / "speed" / "SPEED_REPORT.md").read_text()
    s = E.Settings()
    SP.apply_profile(s, SP.load_profile(tmp_path))
    assert (s.cleanup_every_steps, s.gradient_checkpointing, s.gate_batch_size, s.batch_size, s.accum) == (50, False, 128, 8, 2)


def test_run_probe_survives_a_variant_that_runs_out_of_memory(tmp_path):
    prof = SP.run_probe(tmp_path, E.Settings(), train_variant=_fake_train({"as_run": 1.1, "cleanup_every_50": 0.9, "cleanup_every_50_no_checkpointing": 0.6, "micro_batch_16_not_adopted": 0.4},
                                                                           fail=("cleanup_every_50_no_checkpointing", "micro_batch_16_not_adopted")),
                        gate_variant=_fake_gate(), data_ms_per_record=None, hardware={"cuda": True, "gpu_memory_gb": 16.0}, log=lambda *_: None)
    assert prof["chosen"].get("cleanup_every_steps") == 50 and "gradient_checkpointing" not in prof["chosen"]
    assert "out of memory" in json.dumps(prof["variants"]["cleanup_every_50_no_checkpointing"])


def test_run_probe_on_a_cpu_changes_nothing_and_says_why(tmp_path):
    prof = SP.run_probe(tmp_path, E.Settings(), train_variant=lambda *a: 1 / 0, gate_variant=lambda *a: 1 / 0, data_ms_per_record=None, hardware={"cuda": False}, log=lambda *_: None)
    assert prof["chosen"] == {} and "no GPU" in prof["skipped"]


def test_the_exploratory_arms_are_shadow_policies_after_the_registered_ones():
    pre = {"margins": {"B_anchor_only": {"m_a": 0.01}, "C_two_set": {"m_f": 0.01, "m_a": 0.01}, "D_fresh_only": {"m_f": 0.01}}}
    base = E.arm_policies(pre, True)
    pol = E.arm_policies(pre, True, exploratory=True)
    assert pol[:len(base)] == base and [p["name"] for p in pol[len(base):]] == ["E1_two_set_anchor_0.05", "E2_two_set_anchor_0.1"]
    assert all(p["type"] == "two_set" and p["m_f"] == 0.01 and not p.get("publish") for p in pol[len(base):])


def test_trainer_cleanup_frequency_changes_only_when_memory_is_returned_never_the_adapter(tmp_path, monkeypatch):
    model_dir = H.tiny_model_dir(tmp_path)
    rows = H.make_rows(160, "2012-01-01", 200, seed=3)
    real = gc.collect
    calls, digests = {}, {}
    for every in (1, 7):
        n = {"c": 0}

        def counting(*a, _n=n, **k):
            _n["c"] += 1
            return real(*a, **k)

        monkeypatch.setattr(gc, "collect", counting)
        try:
            prod, _ = H.run_train(tmp_path / f"r{every}", model_dir, rows, seed=5, cleanup_every_steps=every)
        finally:
            monkeypatch.setattr(gc, "collect", real)
        calls[every], digests[every] = n["c"], H.published_digest(prod)
    assert calls[7] < calls[1]
    assert digests[1] == digests[7] and digests[1]


def test_the_speed_stage_names_a_cpu_machine_honestly(tmp_path, monkeypatch):
    """stage_all runs the speed stage once when speed='auto', applies a stored profile on resume, and does nothing when speed='off'."""
    calls = []
    monkeypatch.setattr(E, "stage_prepare", lambda work, raw, s, log=print: None)
    monkeypatch.setattr(E, "stage_preflight", lambda work, s, log=print: {"ok": True, "checks": []})
    monkeypatch.setattr(E, "stage_probe", lambda work, s, log=print: {"continue": False, "decision": "STOP: test"})

    def fake_speed(work, s, log=print):
        calls.append(1)
        prof = {"chosen": {"cleanup_every_steps": 50}}
        (work / "speed").mkdir(parents=True, exist_ok=True)
        (work / "speed" / "speed_profile.json").write_text(json.dumps(prof))
        SP.apply_profile(s, prof)
        E._mark(work, "speed")
        return prof

    monkeypatch.setattr(E, "stage_speed", fake_speed)
    w = tmp_path / "w"
    s = E.Settings(speed="auto")
    E.stage_all(w, Path("raw"), s, log=lambda *_: None)
    assert calls == [1] and s.cleanup_every_steps == 50
    s2 = E.Settings(speed="auto")
    E.stage_all(w, Path("raw"), s2, log=lambda *_: None)          # resume: not measured again, but the stored profile is applied
    assert calls == [1] and s2.cleanup_every_steps == 50
    s3 = E.Settings(speed="off")
    (tmp_path / "w2").mkdir()
    E.stage_all(tmp_path / "w2", Path("raw"), s3, log=lambda *_: None)
    assert calls == [1] and s3.cleanup_every_steps == 1


def test_margin_sweep_renders_every_seed_and_says_it_is_not_a_counterfactual():
    sens = {42: {"n_pairs": 30, "n_harmful": 6, "n_improving": 14,
                 "B_anchor_only_by_margin": {"0.01": {"harmful_promoted": 0, "improving_promoted": 1}, "0.05": {"harmful_promoted": 0, "improving_promoted": 6}},
                 "C_two_set_by_anchor_margin": {"0.01": {"m_f": 0.01, "n_harmful": 6, "n_improving": 14, "harmful_promoted": 0, "improving_promoted": 1},
                                                "0.1": {"m_f": 0.01, "n_harmful": 6, "n_improving": 14, "harmful_promoted": 1, "improving_promoted": 9}}}}
    text = A.render_margin_sweep(sens)
    assert "seed 42" in text and "not a counterfactual" in text
    assert "| 0.05 | 0/6 | 6/14 | - | - |" in text and "| 0.1 | - | - | 1/6 | 9/14 |" in text
