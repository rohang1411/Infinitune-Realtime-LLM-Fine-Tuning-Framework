"""The confirmation run (design v2): the moving recent-past anchor, hypotheses H4-H6, the inheritance from the first pre-registration, the budget guard, and the
rule that a progress zip of one experiment is never restored into the other."""

import dataclasses
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from infinitune.streaming import analysis as A
from infinitune.streaming import colab_campaign as CC
from infinitune.streaming import colab_run as CR
from infinitune.streaming import controller as C
from infinitune.streaming import experiment as E
from infinitune.streaming import pools as P
from infinitune.streaming import speed as SP
from test_stream_controller import LORA, _controller, _rows, tok, world  # noqa: F401  (fixtures)


# ------------------------------------------------------------------------------------------------ the moving window
def _pool(n=400, start="2012-01-01", span=1000):
    return _rows(n, start, span, seed=5, prefix=50_000)


def test_lagged_window_ends_where_the_fresh_window_begins_and_never_overlaps_it():
    pool = _pool()
    clock = "2014-06-30"
    fresh, finfo = P.fresh_window(pool, clock, window_days=365, max_window_days=540, n_fresh=40, n_fresh_max=800)
    lag, info = P.lagged_window(pool, clock, fresh_window_days=finfo["window_days"], width_days=365, n=40, n_max=800)
    assert lag and info["sufficient"]
    assert max(r["date"] for r in lag) <= info["to"] < min(r["date"] for r in fresh)          # the moving set ends exactly where the fresh window begins
    assert {r["id"] for r in lag}.isdisjoint({r["id"] for r in fresh})
    assert all(info["from"] < r["date"] <= info["to"] for r in lag)
    assert info["to"] <= clock and info["newest"] <= info["to"]


def test_lagged_window_has_no_row_newer_than_the_clock_and_is_capped_at_the_newest_rows():
    pool = _pool(n=900)
    lag, info = P.lagged_window(pool, "2013-09-01", fresh_window_days=365, width_days=365, n=40, n_max=100)
    assert len(lag) == 100 and info["n_before_cap"] > 100 and info["n"] == 100
    assert all(r["date"] <= "2012-09-01" for r in lag)
    dates = sorted(r["date"] for r in pool if info["from"] < r["date"] <= info["to"])
    assert lag[0]["date"] >= dates[-100]                                        # the cap keeps the NEWEST rows of the window


def test_lagged_window_reports_when_it_is_too_small():
    pool = _pool(n=60, span=300)                 # all rows in 2012
    lag, info = P.lagged_window(pool, "2014-12-31", fresh_window_days=365, width_days=365, n=40)
    assert lag == [] and info["sufficient"] is False and info["n"] == 0
    lag, info = P.lagged_window(pool, "2013-03-01", fresh_window_days=0, width_days=365, n=500)
    assert info["sufficient"] is False and info["n"] > 0               # some rows, fewer than the minimum


# ------------------------------------------------------------------------------------------------ config
def test_policy_anchor_values_are_validated():
    base = dict(enabled=True, eval_sets_dir="x", out_dir="y")
    with pytest.raises(C.GateConfigError, match="anchor must be"):
        C.parse_gate_config({**base, "policies": [{"name": "a", "type": "two_set", "publish": True, "anchor": "moving"}]})
    with pytest.raises(C.GateConfigError, match="only applies to two_set and anchor_only"):
        C.parse_gate_config({**base, "policies": [{"name": "a", "type": "fresh_only", "publish": True, "anchor": "lagged"}]})
    with pytest.raises(C.GateConfigError, match="lagged_width_days"):
        C.parse_gate_config({**base, "lagged_width_days": 0, "policies": [{"name": "a", "type": "two_set", "publish": True, "anchor": "lagged"}]})
    ok = C.parse_gate_config({**base, "policies": [{"name": "a", "type": "two_set", "publish": True, "anchor": "lagged"}]})
    assert ok.policies[0].anchor == "lagged" and ok.lagged_width_days == 365
    assert C.parse_gate_config({**base, "policies": [{"name": "a", "type": "two_set", "publish": True}]}).policies[0].anchor == "fixed"      # default = the first experiment's rule


# ------------------------------------------------------------------------------------------------ the controller with a lagged anchor
LAG_POLICIES = [{"name": "fixed", "type": "two_set", "m_f": 0.02, "m_a": 0.02}, {"name": "moving", "type": "two_set", "anchor": "lagged", "publish": True, "m_f": 0.02, "m_a": 0.02}]


def _lag_world(tmp_path, tok, **kw):
    fresh = _rows(300, "2012-07-01", 720, seed=11, prefix=10_000)           # July 2012 to June 2014
    return _controller(tok, tmp_path, policies=LAG_POLICIES, clock="2014-06-30", fresh=fresh, n_fresh_max=60, **kw)


def test_the_moving_policy_decides_on_its_own_set_and_the_fixed_policy_still_uses_the_anchor(tok, tmp_path, world):  # noqa: F811
    ctl = _lag_world(tmp_path, tok)
    ctl.start(world["init"])
    out = ctl.check(10, world["good"])
    assert out.error is None and out.decisions["fixed"]["status"] == "promoted" and out.decisions["moving"]["status"] == "promoted"
    z = np.load(next((tmp_path / "gate" / "scores").glob("check_*.npz")))
    assert {"ids|fresh", "ids|anchor", "ids|lagged", "ids|monitor"} <= set(z.files)
    dates = {r["id"]: r["date"] for r in ctl.fresh_rows}
    info = out.decisions["moving"]["info"]["lagged_window"]
    assert info["sufficient"] and all(info["from"] < dates[i] <= info["to"] for i in z["ids|lagged"])
    assert set(z["ids|lagged"]).isdisjoint(set(z["ids|fresh"])) and all(dates[i] <= "2014-06-30" for i in z["ids|lagged"])
    assert z["ids|anchor"].size and set(z["ids|anchor"]) != set(z["ids|lagged"])
    assert set(out.publish.gate_block["eval_sets"]) == {"fresh", "anchor", "lagged"} and out.publish.gate_block["policy"] == "moving"
    rec = [json.loads(ln) for ln in (tmp_path / "gate" / "gate_decisions.jsonl").read_text().splitlines()]
    mv = next(r for r in rec if r["policy"] == "moving")
    assert mv["candidate"]["lagged"]["set_sha"] == mv["incumbent"]["lagged"]["set_sha"]      # candidate and incumbent were scored on the same rows


def test_the_moving_set_is_rebuilt_at_every_check_and_never_served_from_the_anchor_cache(tok, tmp_path, world):  # noqa: F811
    ctl = _lag_world(tmp_path, tok)
    ctl.start(world["init"])
    ctl.check(10, world["good"])
    sha1 = ctl.registries["moving"].versions["step_10"]
    ctl.observe(P.make_record("clock row", "Sports", "2014-09-30"))                # the clock moves on: the window moves with it
    ctl.check(20, world["good"])
    rec = [json.loads(ln) for ln in (tmp_path / "gate" / "gate_decisions.jsonl").read_text().splitlines() if '"moving"' in ln]
    a, b = rec[0]["candidate"]["lagged"]["set_sha"], rec[-1]["candidate"]["lagged"]["set_sha"]
    assert a != b and sha1 is not None
    assert all(k[1] == ctl.anchor_sha for k in ctl.anchor_cache)                   # only the fixed anchor is cached across checks


def test_a_moving_policy_with_too_little_recent_past_is_refused_but_the_others_decide(tok, tmp_path, world):  # noqa: F811
    fresh = _rows(80, "2013-08-01", 330, seed=11, prefix=10_000)                    # nothing older than the fresh window
    ctl = _controller(tok, tmp_path, policies=LAG_POLICIES, clock="2014-06-30", fresh=fresh)
    ctl.start(world["init"])
    out = ctl.check(10, world["good"])
    assert out.decisions["moving"]["status"] == "refused" and "anchor_not_ready" in out.decisions["moving"]["reason_codes"] and out.publish is None
    assert out.decisions["fixed"]["status"] == "promoted"


def test_the_moving_policy_refuses_a_damaged_candidate(tok, tmp_path, world):  # noqa: F811
    ctl = _lag_world(tmp_path, tok)
    ctl.start(world["init"])
    ctl.check(10, world["good"])
    out = ctl.check(20, world["damaged"])
    assert out.decisions["moving"]["status"] == "refused" and out.publish is None and ctl.live["moving"] == "step_10"


# ------------------------------------------------------------------------------------------------ hypotheses H4-H6
def _arm(acc=0.7, outside=0.7, fp=(0, 5), fr=(1, 6), exposure=0):
    return {"mean_served_acc": acc, "mean_served_acc_outside_tainted_spans": outside, "false_promotions": {"k": fp[0], "n": fp[1], "rate": None},
            "false_refusals": {"k": fr[0], "n": fr[1], "rate": fr[0] / fr[1] if fr[1] else None}, "damage_exposure_checks": exposure}


def _good_seed():
    return {"A_no_gate": _arm(acc=0.65, outside=0.70, fp=(5, 5), exposure=8), "C_two_set": _arm(acc=0.67, fr=(5, 6)), "F_two_set_lagged": _arm(acc=0.71, outside=0.69, fr=(1, 6), exposure=1)}


def test_h4_h5_h6_hold_when_the_moving_anchor_works():
    r = A.evaluate_hypotheses_v2({45: _good_seed(), 46: _good_seed(), 47: _good_seed()})
    assert r["H4"]["holds"] and r["H5"]["holds"] and r["H6"]["holds"]


@pytest.mark.parametrize("change,which", [
    (lambda s: s["F_two_set_lagged"].update(false_promotions={"k": 1, "n": 5, "rate": 0.2}), "H4"),         # one harmful promotion in each of 3 seeds = 3 > 1
    (lambda s: s["F_two_set_lagged"].update(damage_exposure_checks=3), "H4"),
    (lambda s: s["A_no_gate"].update(damage_exposure_checks=0), "H4"),                                       # the test could not have failed
    (lambda s: s["F_two_set_lagged"].update(false_refusals={"k": 5, "n": 6, "rate": 5 / 6}), "H5"),
    (lambda s: s["F_two_set_lagged"].update(mean_served_acc=0.675), "H6"),                                   # +0.5 point over C in every seed
    (lambda s: s["F_two_set_lagged"].update(mean_served_acc_outside_tainted_spans=0.67), "H6"),             # trails A by 3 points outside the damage
])
def test_each_hypothesis_fails_when_its_condition_is_broken(change, which):
    seeds = {k: _good_seed() for k in (45, 46, 47)}
    for s in seeds.values():
        change(s)
    r = A.evaluate_hypotheses_v2(seeds)
    assert not r[which]["holds"]


def test_h5_needs_f_to_refuse_fewer_good_candidates_than_c_in_total():
    seeds = {k: _good_seed() for k in (45, 46, 47)}
    for s in seeds.values():
        s["C_two_set"]["false_refusals"] = {"k": 1, "n": 6, "rate": 1 / 6}              # C refuses just as many as F: F did not improve on it
    assert not A.evaluate_hypotheses_v2(seeds)["H5"]["holds"]


def test_h6_needs_two_of_three_seeds_not_one():
    seeds = {k: _good_seed() for k in (45, 46, 47)}
    for k in (46, 47):
        seeds[k]["F_two_set_lagged"]["mean_served_acc"] = 0.675
    assert not A.evaluate_hypotheses_v2(seeds)["H6"]["holds"]
    seeds[46]["F_two_set_lagged"]["mean_served_acc"] = 0.71
    assert A.evaluate_hypotheses_v2(seeds)["H6"]["holds"]


# ------------------------------------------------------------------------------------------------ policies, freeze, guards
def _v1_prereg(tmp_path: Path, s: E.Settings, prep_manifest: dict, *, seeds=(42, 43, 44)) -> Path:
    d = tmp_path / "v1"
    (d / "data").mkdir(parents=True, exist_ok=True)
    (d / "data" / "prep_manifest.json").write_text(json.dumps(prep_manifest))
    body = {"experiment": "gate-stream-huffpost-v1", "margins": {"A_no_gate": None, "B_anchor_only": {"m_a": 0.01}, "C_two_set": {"m_f": 0.01, "m_a": 0.01, "status": "both_conditions_met"},
                                                                  "D_fresh_only": {"m_f": 0.01}}, "R": 6, "seeds": list(seeds), "alpha": s.alpha, "draws": s.draws, "n_fresh": s.n_fresh,
            "settings": {k: v for k, v in dataclasses.asdict(s).items() if k not in ("design", "inherit_prereg", "wide_anchor_margin", "lagged_width_days")},
            "injection_check": {"all_reach": True}, "calibration_caveat": "toy"}
    A.freeze_prereg(d / "prereg.json", body)
    return d / "prereg.json"


def _toy_prep(tmp_path: Path, raw_sha="r" * 64, sets_sha="s" * 64) -> dict:
    files = {k: {"sha256": sets_sha, "rows": 1} for k in ("eval_sets/anchor.jsonl", "eval_sets/fresh.jsonl", "eval_sets/monitor.jsonl", "streams/train_clean.jsonl")}
    return {"raw_sha256": raw_sha, "files": files}


def _v2_work(tmp_path: Path, prep: dict) -> Path:
    work = tmp_path / "w2"
    (work / "data").mkdir(parents=True)
    (work / "data" / "prep_manifest.json").write_text(json.dumps(prep))
    return work


def _v2_settings(tmp_path, prep, **kw):
    s = E.Settings(design="v2", seeds=(45, 46, 47), device="cpu", **kw)
    s.inherit_prereg = str(_v1_prereg(tmp_path, E.Settings(), prep))
    return s


def test_freeze_v2_inherits_margins_and_r_from_the_frozen_first_prereg_and_adds_arms_f_and_g(tmp_path):
    prep = _toy_prep(tmp_path)
    s = _v2_settings(tmp_path, prep)
    work = _v2_work(tmp_path, prep)
    pre = E.stage_freeze_v2(work, s, log=lambda *_: None)
    assert pre["design"] == "v2" and pre["seeds"] == [45, 46, 47] and pre["R"] == 6 and pre["sha256"] == A.load_prereg(work / "prereg.json")["sha256"]
    assert pre["margins"]["C_two_set"]["m_f"] == 0.01 and pre["margins"]["F_two_set_lagged"] == {"m_f": 0.01, "m_a": 0.01, "anchor": "lagged", "lagged_width_days": 365,
                                                                                               "note": pre["margins"]["F_two_set_lagged"]["note"]}
    assert pre["margins"]["G_two_set_wide_anchor"]["m_a"] == 0.20 and pre["margins"]["G_two_set_wide_anchor"]["exploratory"] is True
    assert "B_anchor_only" not in pre["margins"] and pre["inherits"]["sha256"] == A.load_prereg(s.inherit_prereg)["sha256"]
    assert pre["data_check_vs_v1"]["compared"] is True
    assert pre["static_document"] == E.STATIC_PREREG_V2 and pre["static_document_sha256"] != "missing"
    pol = {p["name"]: p for p in E.arm_policies(pre, True)}
    assert list(pol) == ["A_no_gate", "C_two_set", "D_fresh_only", "F_two_set_lagged", "G_two_set_wide_anchor"]
    assert pol["F_two_set_lagged"]["anchor"] == "lagged" and pol["C_two_set"].get("anchor", "fixed") == "fixed"
    assert (pol["F_two_set_lagged"]["m_f"], pol["F_two_set_lagged"]["m_a"]) == (pol["C_two_set"]["m_f"], pol["C_two_set"]["m_a"])      # only the anchor source differs
    assert pol["G_two_set_wide_anchor"]["m_a"] == 0.20
    C.parse_gate_config({"enabled": True, "eval_sets_dir": "x", "out_dir": "y", "policies": list(pol.values())})             # the real parser accepts them all


def test_the_first_experiments_arms_are_unchanged():
    pre = {"margins": {"B_anchor_only": {"m_a": 0.01}, "C_two_set": {"m_f": 0.01, "m_a": 0.01}, "D_fresh_only": {"m_f": 0.01}}}
    assert [p["name"] for p in E.arm_policies(pre, True)] == ["A_no_gate", "B_anchor_only", "C_two_set", "D_fresh_only"]
    assert all("anchor" not in p for p in E.arm_policies(pre, True))


def test_freeze_v2_refuses_old_seeds_changed_data_and_changed_experiment_settings(tmp_path):
    prep = _toy_prep(tmp_path)
    s = _v2_settings(tmp_path, prep)
    s.seeds = (42, 45, 46)
    with pytest.raises(SystemExit, match="NEW seeds"):
        E.stage_freeze_v2(_v2_work(tmp_path, prep), s, log=lambda *_: None)
    s = _v2_settings(tmp_path, prep)
    other = _toy_prep(tmp_path, sets_sha="x" * 64)
    with pytest.raises(SystemExit, match="same data as the first experiment"):
        E.stage_freeze_v2(_v2_work(tmp_path / "o", other), s, log=lambda *_: None)
    s = _v2_settings(tmp_path, prep)
    s.every_k_steps = 50                                                           # an experiment setting differs from the first pre-registration
    with pytest.raises(SP.SettingsChanged, match="every_k_steps"):
        E.stage_freeze_v2(_v2_work(tmp_path / "k", prep), s, log=lambda *_: None)
    s = _v2_settings(tmp_path, prep)
    s.gate_batch_size, s.cleanup_every_steps = 64, 50                               # speed settings may differ
    E.stage_freeze_v2(_v2_work(tmp_path / "ok", prep), s, log=lambda *_: None)


def test_freeze_v2_refuses_an_edited_first_prereg(tmp_path):
    prep = _toy_prep(tmp_path)
    s = _v2_settings(tmp_path, prep)
    p = Path(s.inherit_prereg)
    body = json.loads(p.read_text())
    body["R"] = 1
    p.write_text(json.dumps(body))
    with pytest.raises(A.AnalysisError, match="edited"):
        E.stage_freeze_v2(_v2_work(tmp_path, prep), s, log=lambda *_: None)


def test_v2_has_no_probe_or_calibration_stage(tmp_path):
    s = E.Settings(design="v2")
    for stage in (E.stage_probe, E.stage_calibrate):
        with pytest.raises(SystemExit, match="does not exist in the confirmation run"):
            stage(tmp_path, s, log=lambda *_: None)


def test_the_real_first_prereg_in_the_repo_loads_and_the_v2_defaults_match_it():
    v1 = A.load_prereg(E.repo_root() / E.Settings().inherit_prereg)
    assert v1["sha256"].startswith("3aecee1dfe447550") and v1["R"] == 6 and v1["margins"]["C_two_set"]["m_f"] == 0.01
    s = E.Settings(design="v2", seeds=(45, 46, 47))
    SP.require_same_experiment(s, v1)                                              # the v2 defaults are the same experiment settings as the first run
    man = json.loads((E.repo_root() / "reports/studies/gate-stream-huffpost-v1/main_run/data/prep_manifest.json").read_text())
    assert {"eval_sets/anchor.jsonl", "eval_sets/fresh.jsonl", "eval_sets/monitor.jsonl", "streams/train_clean.jsonl"} <= set(man["files"])


def test_the_static_preregistration_exists_and_names_every_hypothesis_and_the_ceiling():
    text = (E.repo_root() / E.STATIC_PREREG_V2).read_text()
    for needle in ("H4", "H5", "H6", "45, 46, 47", "3.0 hours", "exploratory", "0.01", "365 days"):
        assert needle in text


def test_gate_block_passes_the_window_width_only_in_v2():
    s2, s1 = E.Settings(design="v2"), E.Settings()
    assert E.gate_block(s2, Path("w"), [], Path("o"))["lagged_width_days"] == 365
    assert "lagged_width_days" not in E.gate_block(s1, Path("w"), [], Path("o"))


# ------------------------------------------------------------------------------------------------ budget guard
def _fake_seed(work: Path, seed: int, hours: float):
    d = work / "runs" / f"seed_{seed}"
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text(json.dumps({"status": "done", "total_wall_s": hours * 3600}))
    E._mark(work, f"main_seed{seed}")


def test_budget_guard_predicts_from_the_first_seed_and_ignores_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("INFINITUNE_BUDGET_APPROVED_H", "99")
    monkeypatch.setenv("INFINITUNE_BUDGET_APPROVED", "1")
    s = E.Settings(design="v2", seeds=(45, 46, 47), max_gpu_hours=3.0)
    _fake_seed(tmp_path, 45, 0.75)
    b = E.v2_budget(tmp_path, s)
    assert b["predicted_total_h"] == pytest.approx(0.25 + 3 * 0.75) and b["within_ceiling"] and b["ceiling_h"] == 3.0
    w2 = tmp_path / "slow"
    _fake_seed(w2, 45, 1.0)
    b2 = E.v2_budget(w2, s)
    assert b2["predicted_total_h"] == pytest.approx(3.25) and not b2["within_ceiling"]


def test_stage_all_v2_stops_after_the_first_seed_when_the_prediction_is_above_the_ceiling(tmp_path, monkeypatch):
    s = E.Settings(design="v2", seeds=(45, 46, 47), max_gpu_hours=3.0)
    ran = []
    monkeypatch.setattr(E, "stage_prepare", lambda *a, **k: None)
    monkeypatch.setattr(E, "stage_preflight", lambda *a, **k: {"ok": True, "checks": []})
    monkeypatch.setattr(E, "stage_freeze_v2", lambda work, s, log=print: E._mark(work, "freeze"))
    monkeypatch.setattr(E, "stage_analyze", lambda *a, **k: ran.append("analyze"))

    def fake_main(work, s, seed, log=print):
        ran.append(seed)
        _fake_seed(work, seed, 1.2)
    monkeypatch.setattr(E, "stage_main", fake_main)
    work = tmp_path / "w"
    assert E.stage_all(work, tmp_path / "raw.json", s, log=lambda *_: None) == E.STOPPED_BUDGET
    assert ran == [45] and (work / "STOPPED_BUDGET.txt").is_file() and (work / "EXPERIMENT.txt").read_text().strip() == "v2"
    assert not (work / "stages" / "main_seed46.done").exists()


def test_stage_all_v2_runs_every_seed_then_the_analysis_when_within_the_ceiling(tmp_path, monkeypatch):
    s = E.Settings(design="v2", seeds=(45, 46, 47), max_gpu_hours=3.0)
    ran = []
    monkeypatch.setattr(E, "stage_prepare", lambda *a, **k: None)
    monkeypatch.setattr(E, "stage_preflight", lambda *a, **k: {"ok": True, "checks": []})
    monkeypatch.setattr(E, "stage_freeze_v2", lambda work, s, log=print: E._mark(work, "freeze"))
    monkeypatch.setattr(E, "stage_probe", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no probe in v2")))
    monkeypatch.setattr(E, "stage_calibrate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no calibration in v2")))
    monkeypatch.setattr(E, "stage_analyze", lambda *a, **k: ran.append("analyze"))

    def fake_main(work, s, seed, log=print):
        ran.append(seed)
        _fake_seed(work, seed, 0.7)
    monkeypatch.setattr(E, "stage_main", fake_main)
    assert E.stage_all(tmp_path / "w", tmp_path / "raw.json", s, log=lambda *_: None) == 0
    assert ran == [45, 46, 47, "analyze"]
    ran.clear()
    assert E.stage_all(tmp_path / "w", None, s, log=lambda *_: None) == 0 and ran == ["analyze"]            # a finished run is not repeated


# ------------------------------------------------------------------------------------------------ progress zips and campaigns
def _zip(dest: Path, name: str, created: str, experiment=None):
    man = {"created_utc": created, "files": 0, "run_progress_last_check_step": {}}
    if experiment:
        man["experiment"] = experiment
    with zipfile.ZipFile(dest / name, "w") as zf:
        zf.writestr(CR.MANIFEST, json.dumps(man))


def test_a_progress_zip_of_one_experiment_is_never_picked_for_the_other(tmp_path):
    _zip(tmp_path, "progress_a.zip", "2026-12-13T10:00:00Z")                                   # an old zip without the field = first experiment
    _zip(tmp_path, "progress_b.zip", "2026-12-13T11:00:00Z", "v1")
    _zip(tmp_path, "progress_c.zip", "2026-12-13T09:00:00Z", "v2")
    assert CR.newest_progress_zip([tmp_path]).name == "progress_b.zip"                           # without a filter: the newest of all (unchanged behaviour)
    assert CR.newest_progress_zip([tmp_path], experiment="v1").name == "progress_b.zip"
    assert CR.newest_progress_zip([tmp_path], experiment="v2").name == "progress_c.zip"
    only_v1 = tmp_path / "x"
    only_v1.mkdir()
    _zip(only_v1, "progress_a.zip", "2026-12-13T10:00:00Z")
    assert CR.newest_progress_zip([only_v1], experiment="v2") is None


def test_the_manifest_of_a_progress_zip_names_its_experiment(tmp_path):
    work = tmp_path / "w"
    (work / "stages").mkdir(parents=True)
    z, _, _ = CR.make_progress_zip(work, tmp_path / "out")
    assert json.loads(zipfile.ZipFile(z).read(CR.MANIFEST))["experiment"] == "v1"
    (work / "EXPERIMENT.txt").write_text("v2\n")
    z, _, n = CR.make_progress_zip(work, tmp_path / "out")
    zf = zipfile.ZipFile(z)
    assert json.loads(zf.read(CR.MANIFEST))["experiment"] == "v2" and "EXPERIMENT.txt" in zf.namelist()


def test_campaign_v2_runs_alone_and_refuses_a_work_folder_of_the_first_experiment(tmp_path):
    with pytest.raises(ValueError, match="runs alone"):
        CC.run_gate_stream(["gate-stream", "gate-stream-v2"], seeds=[45], work=tmp_path / "w", saves=tmp_path / "s", results_dir=tmp_path / "r", download=None)
    work = tmp_path / "w"
    (work / "stages").mkdir(parents=True)
    (work / "stages" / "prepare.done").write_text("{}")
    with pytest.raises(RuntimeError, match="first experiment"):
        CC.run_gate_stream(["gate-stream-v2"], seeds=[45], work=work, saves=tmp_path / "s", results_dir=tmp_path / "r", download=None)


def test_campaign_v2_launches_the_all_stage_with_design_v2_new_seeds_and_the_ceiling(tmp_path):
    calls = []

    def runner(cmd, work, **kw):
        calls.append((list(cmd), kw["env"]))
        return 0

    work = tmp_path / "w2"
    other = tmp_path / "in"
    other.mkdir()
    _zip(other, "progress_old.zip", "2026-12-13T10:00:00Z")                                    # a first-experiment zip is lying around: it must not be restored
    code = CC.run_gate_stream(["gate-stream-v2"], seeds=[45, 46, 47], work=work, saves=tmp_path / "s", results_dir=tmp_path / "r", runner=runner, download=None,
                              search_zips=(str(other),), base_cmd=["python", "-m", "x"], fetch=lambda d, log=print: {"path": str(tmp_path / "raw.json")}, java=lambda c: 0,
                              extra_settings={"speed": "off"})
    assert code == 0 and len(calls) == 1
    cmd, env = calls[0]
    assert cmd[3] == "all" and "--raw" in cmd
    s = json.loads((work / "settings_notebook.json").read_text())
    assert s["design"] == "v2" and s["seeds"] == [45, 46, 47] and s["max_gpu_hours"] == 3.0 and s["speed"] == "off"
    assert (work / "EXPERIMENT.txt").read_text().strip() == "v2" and not (work / "stages").exists()
    assert (tmp_path / "r" / "gate_stream_v2_results.zip").is_file() and not (tmp_path / "r" / "gate_stream_results.zip").exists()
    assert CR.experiment_of(work) == "v2" and CR.experiment_of(tmp_path / "nothing") == "v1"


def test_exit_text_for_the_ceiling_names_both_ceilings():
    assert "4 for the first experiment" in CC.EXIT_TEXT[6] and "3 for the confirmation run" in CC.EXIT_TEXT[6]


# ------------------------------------------------------------------------------------------------ the whole v2 flow on the toy world
from test_stream_experiment import _settings as _toy_settings, world as toy_world  # noqa: E402,F401  (fixture)


def test_v2_end_to_end_on_the_toy_world(toy_world, tmp_path):
    """prepare -> preflight -> freeze (inheriting a first pre-registration built on the same toy data) -> one seed with arms A, C, D, F, G -> analysis with H4-H6."""
    d, raw, model = toy_world
    s = _toy_settings(model)
    s.design, s.seeds = "v2", (7,)
    work = tmp_path / "work2"
    E.stage_prepare(work, raw, s, log=lambda *_: None)
    E._mark(work, "prepare")
    assert E.stage_preflight(work, s, log=lambda *_: None)["ok"]
    prep = json.loads((work / "data" / "prep_manifest.json").read_text())
    v1_dir = tmp_path / "v1"
    (v1_dir / "data").mkdir(parents=True)
    (v1_dir / "data" / "prep_manifest.json").write_text(json.dumps(prep))
    v1_settings = {k: v for k, v in dataclasses.asdict(s).items() if k not in ("design", "inherit_prereg", "wide_anchor_margin", "lagged_width_days")}
    A.freeze_prereg(v1_dir / "prereg.json", {"experiment": "gate-stream-huffpost-v1", "margins": {"A_no_gate": None, "B_anchor_only": {"m_a": 0.03}, "C_two_set": {"m_f": 0.03, "m_a": 0.03, "status": "x"},
                                                                                                  "D_fresh_only": {"m_f": 0.03}}, "R": 2, "seeds": [42, 43, 44], "alpha": s.alpha, "draws": s.draws,
                                             "n_fresh": s.n_fresh, "settings": {**v1_settings, "seeds": [42, 43, 44]}, "injection_check": {}, "calibration_caveat": "toy"})
    s.inherit_prereg = str(v1_dir / "prereg.json")
    pre = E.stage_freeze(work, s, log=lambda *_: None)
    assert pre["design"] == "v2" and pre["R"] == 2 and pre["data_check_vs_v1"]["compared"] is True
    meta = E.stage_main(work, s, 7, log=lambda *_: None)
    assert meta["status"] == "done" and meta["transport"] == "in_process" and meta["arms"] == ["A_no_gate", "C_two_set", "D_fresh_only", "F_two_set_lagged", "G_two_set_wide_anchor"]
    dec = A._jsonl(work / "runs" / "seed_7" / "gate" / "gate_decisions.jsonl")
    moving = [x for x in dec if x["policy"] == "F_two_set_lagged"]
    assert moving and all(x["status"] in ("promoted", "refused") for x in moving)
    assert any(x.get("info", {}).get("lagged_window", {}).get("sufficient") for x in moving)             # the moving set was really built and used
    assert any(x["status"] == "refused" and "anchor_not_ready" in x.get("reason_codes", []) for x in moving) or all(x.get("info", {}).get("lagged_window", {}).get("sufficient") for x in moving)
    res = E.stage_analyze(work, s, log=lambda *_: None)
    assert res["included_seeds"] == [7] and set(res["per_seed"][7]) == {"A_no_gate", "C_two_set", "D_fresh_only", "F_two_set_lagged", "G_two_set_wide_anchor"}
    assert set(res["hypotheses"]) == {"H4", "H5", "H6"} and all("criterion" in v for v in res["hypotheses"].values())
    text = (work / "results" / "RESULTS.md").read_text()
    assert "inherited, NOT re-measured" in text and pre["sha256"] in text and "in_process" in text and "Drift probe: NOT RUN" not in text
    assert (work / "results" / "margin_sweep.md").is_file()
    # a changed experiment setting is refused for a later stage of the registered run
    s.n_fresh = 41
    with pytest.raises(SP.SettingsChanged):
        E.stage_main(work, s, 7, log=lambda *_: None)
    s.n_fresh = 40
    again = E.stage_main(work, s, 7, log=lambda *_: None)
    assert again["segments"] == meta["segments"]
