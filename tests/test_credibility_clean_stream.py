"""Test 1 (clean-stream continual learning): the schedule policy, the clean design of the experiment runner, the hypotheses K1-K3, and one end-to-end run on the toy world."""
import dataclasses
import json

import pytest

from infinitune.credibility import clean_stream as CS
from infinitune.streaming import analysis as A
from infinitune.streaming import controller as C
from infinitune.streaming import experiment as E
from infinitune.streaming import speed as SP
from test_stream_controller import _controller, tok, world  # noqa: F401  (fixtures)
from test_stream_experiment import _settings as _toy_settings, world as toy_world  # noqa: F401  (fixture)

BASE = {"enabled": True, "eval_sets_dir": "x"}


# ------------------------------------------------------------------------------------------------ the schedule policy
def test_schedule_policy_is_validated():
    with pytest.raises(C.GateConfigError, match="first_at >= 1"):
        C.parse_gate_config({**BASE, "policies": [{"name": "s", "type": "schedule", "publish": True}]})
    with pytest.raises(C.GateConfigError, match="only apply to schedule"):
        C.parse_gate_config({**BASE, "policies": [{"name": "a", "type": "two_set", "publish": True, "first_at": 5}]})
    ok = C.parse_gate_config({**BASE, "policies": [{"name": "s", "type": "schedule", "publish": True, "first_at": 20, "every": 0}]})
    assert ok.policies[0].type == "schedule" and ok.policies[0].every == 0


SCHED = [{"name": "A", "type": "publish_all", "publish": True},
         {"name": "frozen", "type": "schedule", "first_at": 20, "every": 0},
         {"name": "yearly", "type": "schedule", "first_at": 20, "every": 30}]


def test_frozen_promotes_once_and_yearly_every_interval(tok, tmp_path, world):  # noqa: F811
    ctl = _controller(tok, tmp_path, policies=SCHED)
    ctl.start(world["init"])
    live = {}
    for step in range(10, 90, 10):
        out = ctl.check(step, world["good"])
        assert out.error is None
        live[step] = dict(out.served)
    assert live[10]["frozen"] == "step_0" and live[10]["yearly"] == "step_0"          # not due yet: the base model keeps serving
    assert live[20]["frozen"] == "step_20" and live[20]["yearly"] == "step_20"
    assert all(live[s]["frozen"] == "step_20" for s in range(20, 90, 10))              # never again
    assert [live[s]["yearly"] for s in (30, 40, 50, 60, 70, 80)] == ["step_20", "step_20", "step_50", "step_50", "step_50", "step_80"]
    assert live[80]["A"] == "step_80"                                                 # the continual arm follows every candidate
    rec = [json.loads(ln) for ln in (tmp_path / "gate" / "gate_decisions.jsonl").read_text().splitlines()]
    froz = [r for r in rec if r["policy"] == "frozen"]
    assert sum(r["promoted"] for r in froz) == 1 and {r["status"] for r in froz} == {"promoted", "refused"}
    assert all(r["reason_codes"] in (["schedule_due"], ["schedule_not_due"]) for r in froz)


def test_a_schedule_policy_ignores_how_bad_the_candidate_is(tok, tmp_path, world):  # noqa: F811
    ctl = _controller(tok, tmp_path, policies=[{"name": "A", "type": "publish_all", "publish": True}, {"name": "frozen", "type": "schedule", "first_at": 10, "every": 0}])
    ctl.start(world["init"])
    out = ctl.check(10, world["damaged"])
    assert out.decisions["frozen"]["promoted"] is True            # no evidence is used: that is what makes it a baseline


# ------------------------------------------------------------------------------------------------ hypotheses
def _diff(m, lo=None):
    return {"mean_diff": m, "lo": (m - 0.02) if lo is None else lo, "hi": m + 0.02, "n_checks": 40}


def _seed(a_s=0.15, d_a=0.0, a_y=0.04):
    return {"diffs": {"A_no_gate-S_frozen": _diff(a_s), "D_fresh_only-A_no_gate": _diff(d_a), "A_no_gate-Y_yearly": _diff(a_y)}}


def test_k1_k2_k3_hold_when_the_effects_are_there():
    h = CS.evaluate_hypotheses({51: _seed(), 52: _seed(a_s=0.2), 53: _seed(d_a=0.01)})
    assert h["K1"]["holds"] and h["K2"]["holds"] and h["K3"]["holds"] and h["primary_holds"] is True


@pytest.mark.parametrize("seeds,key", [
    ({51: _seed(), 52: _seed(a_s=0.09), 53: _seed()}, "K1"),                           # one seed below 10 points
    ({51: _seed(), 52: {"diffs": {**_seed()["diffs"], "A_no_gate-S_frozen": _diff(0.15, lo=-0.01)}}, 53: _seed()}, "K1"),   # interval touches 0
    ({51: _seed(), 52: _seed(d_a=-0.03), 53: _seed()}, "K2"),
    ({51: _seed(), 52: _seed(a_y=0.01), 53: _seed(a_y=-0.02)}, "K3"),                  # only 1 of 3 seeds
])
def test_each_hypothesis_fails_when_its_condition_is_broken(seeds, key):
    h = CS.evaluate_hypotheses(seeds)
    assert h[key]["holds"] is False
    assert h["primary_holds"] == h["K1"]["holds"]


def test_no_finished_seed_gives_no_verdict_not_a_pass():
    h = CS.evaluate_hypotheses({})
    assert h["primary_holds"] is None and h["K1"]["holds"] is None


def test_by_year_averages_per_calendar_year():
    s = [{"clock": "2014-03-01", "acc": 0.5}, {"clock": "2014-09-01", "acc": 0.7}, {"clock": "2015-01-05", "acc": 0.9}]
    assert CS.by_year(s) == {"2014": pytest.approx(0.6), "2015": pytest.approx(0.9)}


# ------------------------------------------------------------------------------------------------ the experiment runner, clean design
def test_clean_defaults_and_the_static_preregistration():
    s = E.Settings(design="clean")
    assert E.stream_name(s, 51) == "clean_seed51" and E.stream_name(E.Settings(), 42) == "main_seed42"
    assert set(E.CLEAN_SEEDS).isdisjoint({42, 43, 44, 45, 46, 47})
    text = (E.repo_root() / E.STATIC_PREREG_CLEAN).read_text()
    for needle in ("K1", "K2", "K3", "51, 52, 53", "3.5 hours", "not a from-scratch yearly retrain", "No injected damage"):
        assert needle in text


def test_arm_policies_for_the_clean_design_use_the_frozen_schedule():
    pre = {"design": "clean", "margins": {"C_two_set": {"m_f": 0.01, "m_a": 0.01}, "D_fresh_only": {"m_f": 0.01},
                                           "S_frozen": {"schedule": {"first_at": 600, "every": 0}}, "Y_yearly": {"schedule": {"first_at": 600, "every": 500}}}}
    pol = E.arm_policies(pre, True)
    assert [p["name"] for p in pol] == ["A_no_gate", "C_two_set", "D_fresh_only", "S_frozen", "Y_yearly"]
    assert [p for p in pol if p["name"] == "Y_yearly"][0] == {"name": "Y_yearly", "type": "schedule", "first_at": 600, "every": 500}
    C.parse_gate_config({"enabled": True, "eval_sets_dir": "x", "policies": pol})            # the controller accepts all of them


def test_clean_design_end_to_end_on_the_toy_world(toy_world, tmp_path):
    d, raw, model = toy_world
    s = _toy_settings(model)
    s.design, s.seeds = "clean", (51,)
    work = tmp_path / "workc"
    E.stage_prepare(work, raw, s, log=lambda *_: None)
    E._mark(work, "prepare")
    man = E.stage_clean_streams(work, s, log=lambda *_: None)
    E.verify_clean_streams(work)
    assert man["files"]["clean_streams/clean_seed51.jsonl"]["rows"] == json.loads((work / "data" / "prep_manifest.json").read_text())["files"]["streams/train_clean.jsonl"]["rows"]
    side = json.loads(E.sidecar_path(work, s, 51).read_text())
    assert side["windows"] == []                                                       # no injected damage, by construction
    rows = [json.loads(ln) for ln in E.stream_path(work, s, 51).read_text().splitlines()]
    assert [r["date"] for r in rows] == sorted(r["date"] for r in rows)                # time order kept
    assert E.stage_preflight(work, s, log=lambda *_: None)["ok"]
    prep = json.loads((work / "data" / "prep_manifest.json").read_text())
    v1_dir = tmp_path / "v1c"
    (v1_dir / "data").mkdir(parents=True)
    (v1_dir / "data" / "prep_manifest.json").write_text(json.dumps(prep))
    v1_settings = {k: v for k, v in dataclasses.asdict(s).items() if k not in ("design", "inherit_prereg", "wide_anchor_margin", "lagged_width_days")}
    A.freeze_prereg(v1_dir / "prereg.json", {"experiment": "gate-stream-huffpost-v1", "margins": {"A_no_gate": None, "B_anchor_only": {"m_a": 0.03}, "C_two_set": {"m_f": 0.03, "m_a": 0.03, "status": "x"},
                                                                                                  "D_fresh_only": {"m_f": 0.03}}, "R": 2, "seeds": [42, 43, 44], "alpha": s.alpha, "draws": s.draws,
                                             "n_fresh": s.n_fresh, "settings": {**v1_settings, "seeds": [42, 43, 44]}, "injection_check": {}, "calibration_caveat": "toy"})
    s.inherit_prereg = str(v1_dir / "prereg.json")
    pre = E.stage_freeze(work, s, log=lambda *_: None)
    assert pre["design"] == "clean" and pre["schedule"]["first_at"] == prep["eval_start_step"] and pre["schedule"]["yearly_every"] % s.every_k_steps == 0
    assert pre["margins"]["S_frozen"]["schedule"]["every"] == 0
    meta = E.stage_main(work, s, 51, log=lambda *_: None)
    assert meta["status"] == "done" and meta["arms"] == ["A_no_gate", "C_two_set", "D_fresh_only", "S_frozen", "Y_yearly"]
    assert meta["data_fingerprint"]["stream"] == "clean_seed51" and meta["data_fingerprint"]["clean_manifest_sha256"]
    res = CS.analyze_work(work, s, log=lambda *_: None)
    assert res["included_seeds"] == [51] and res["status"] == "ok" and res["complete"] is True
    frozen = res["per_seed"][51]["arms"]["S_frozen"]
    assert frozen["promotions"] == 1 and res["per_seed"][51]["arms"]["A_no_gate"]["refusals"] == 0
    assert set(res["hypotheses"]) == {"K1", "K2", "K3", "primary_holds"}
    text = (work / "results" / "report.md").read_text()
    assert pre["sha256"][:16] in text and "not** a from-scratch" in text.replace("*", "**", 0) or "from-scratch" in text
    assert (work / "results" / "clean_stream_result.json").is_file()
    # a changed clean stream is refused
    (E.stream_path(work, s, 51)).write_text("{}\n")
    with pytest.raises(ValueError, match="changed after it was written"):
        E.verify_clean_streams(work)


def test_freeze_clean_refuses_seeds_used_before(tmp_path):
    s = E.Settings(design="clean", seeds=(45, 52, 53))
    with pytest.raises(SystemExit):
        E.stage_freeze_clean(tmp_path, s, log=lambda *_: None)


# ------------------------------------------------------------------------------------------------ the Colab campaign and the notebook
from pathlib import Path  # noqa: E402

from infinitune.streaming import colab_campaign as CC  # noqa: E402
from infinitune.streaming import colab_run as CR  # noqa: E402


def _campaign(tmp_path, campaigns, *, work_has=None, exit_code=0, **kw):
    work = tmp_path / "work"
    for rel in work_has or []:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text("clean\n" if rel == "EXPERIMENT.txt" else "{}")
    calls, dl = [], []

    def runner(cmd, w, **k):
        calls.append(cmd)
        Path(w).mkdir(parents=True, exist_ok=True)
        return exit_code
    code = CC.run_gate_stream(campaigns, seeds=[51, 52, 53], work=work, saves=tmp_path / "saves", results_dir=tmp_path / "res", search_zips=[str(tmp_path / "in")], runner=runner,
                              download=dl.append, fetch=lambda dest, log=print: {"path": str(tmp_path / "raw.json")}, java=lambda cmd: 0, **kw)
    return code, calls, dl, work


def test_the_clean_campaign_has_its_own_design_ceiling_marker_and_results_zip(tmp_path):
    code, calls, dl, work = _campaign(tmp_path, ["gate-stream-clean"])
    sj = json.loads((work / "settings_notebook.json").read_text())
    assert code == 0 and sj["design"] == "clean" and sj["max_gpu_hours"] == 3.5 and sj["seeds"] == [51, 52, 53]
    assert (work / "EXPERIMENT.txt").read_text().strip() == "clean" and "all" in calls[0] and "--raw" in calls[0]
    assert [p.name for p in dl] == ["gate_stream_clean_results.zip"]


def test_the_clean_kafka_campaign_publishes_with_the_continual_arm_and_needs_the_clean_run_first(tmp_path):
    with pytest.raises(RuntimeError, match="needs the in-process campaign"):
        _campaign(tmp_path / "a", ["gate-stream-clean-kafka"])
    code, calls, _, _ = _campaign(tmp_path / "b", ["gate-stream-clean-kafka"], work_has=["prereg.json", "stages/prepare.done", "EXPERIMENT.txt"])
    c = calls[0]
    assert code == 0 and "kafka" in c and c[c.index("--publisher") + 1] == "A_no_gate" and c[c.index("--seed") + 1] == "51"


def test_clean_campaigns_run_in_order_and_never_with_other_experiments(tmp_path):
    with pytest.raises(ValueError, match="before 'gate-stream-clean-kafka'"):
        _campaign(tmp_path / "a", ["gate-stream-clean-kafka", "gate-stream-clean"])
    with pytest.raises(ValueError, match="own work folder"):
        _campaign(tmp_path / "b", ["gate-stream-clean", "gate-stream"])
    code, calls, _, _ = _campaign(tmp_path / "c", ["gate-stream-clean", "gate-stream-clean-kafka"], work_has=["prereg.json", "stages/prepare.done", "EXPERIMENT.txt"])
    assert code == 0 and "all" in calls[0] and "kafka" in calls[1]


def test_a_progress_zip_of_another_experiment_is_not_restored_into_the_clean_run(tmp_path):
    src = tmp_path / "src"
    (src / "stages").mkdir(parents=True)
    (src / "stages" / "prepare.done").write_text("{}")
    (src / "prereg.json").write_text("{}")
    (tmp_path / "in").mkdir()
    CR.make_progress_zip(src, tmp_path / "in", "progress_20261212_100000.zip")                       # a first-experiment zip
    code, calls, _, work = _campaign(tmp_path, ["gate-stream-clean"])
    assert not (work / "stages" / "prepare.done").exists()
    (src / "EXPERIMENT.txt").write_text("clean\n")
    CR.make_progress_zip(src, tmp_path / "in", "progress_20261212_110000.zip")
    code, calls, _, work2 = _campaign(tmp_path / "b", ["gate-stream-clean"])
    assert CR.experiment_of(src) == "clean"


def test_the_results_only_zip_leaves_out_the_clean_streams_but_keeps_their_hashes(tmp_path):
    w = tmp_path / "w"
    (w / "data" / "clean_streams").mkdir(parents=True)
    (w / "data" / "clean_streams" / "clean_seed51.jsonl").write_text("x" * 100)
    (w / "data" / "clean_manifest.json").write_text("{}")
    z, _, _ = CR.make_progress_zip(w, tmp_path, "r.zip", results_only=True)
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert "data/clean_manifest.json" in names and not any("clean_streams/" in n for n in names)


def test_the_notebook_routes_the_new_campaigns():
    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "infinitune_bench_colab.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    settings = next(c for c in cells if c.startswith("# ---- settings"))
    derived = next(c for c in cells if "BENCH_NEEDED = " in c)
    ns: dict = {}
    exec(settings.replace('CAMPAIGNS = ["core"]', 'CAMPAIGNS = ["gate-stream-clean", "cred-e2e-repro"]', 1), ns)       # noqa: S102 - our own notebook
    exec(derived[derived.index("BENCH_NEEDED = "):], ns)                                                                  # noqa: S102
    assert ns["BENCH_NEEDED"] == [] and ns["GATE_STREAM_NEEDED"] == ["gate-stream-clean"]
    assert ns["GATE_STREAM_CLEAN_SEEDS"] == [51, 52, 53] and ns["GATE_STREAM_CLEAN_MAX_GPU_HOURS"] == 3.5 and ns["E2E_REPRO_SEEDS"] == [42]
    cred = next(c for c in cells if c.startswith("# Credibility tests"))
    for needle in ("infinitune.credibility.baselines", "infinitune.credibility.gsm8k_calibration", "infinitune.credibility.gate_curve", "infinitune.credibility.e2e_repro", "bench\", \"ingest\"",
                   "infinitune_credibility_results"):
        assert needle in cred
    gs = next(c for c in cells if "run_gate_stream(" in c)
    assert "GATE_STREAM_CLEAN_SEEDS" in gs and "_clean" in gs
    gpu = next(c for c in cells if "NEEDS_GPU" in c)
    assert "cred-baselines" in gpu                                                                                         # the TF-IDF baseline needs no GPU
