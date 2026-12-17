"""The notebook's gate-stream logic with the experiment CLI replaced by a stand-in: resume, data fetch, exit-code messages, the Kafka precondition, the results zip."""

import json
import sys
from pathlib import Path

import pytest

from infinitune.streaming import colab_campaign as CC
from infinitune.streaming import colab_run as CR


ENVS = []


def _run(tmp_path, campaigns, *, exit_code=0, fetch=None, work_has=None, **kw):
    work = tmp_path / "work"
    for rel in work_has or []:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text("{}")
    dl = []
    calls = []

    def runner(cmd, w, **k):
        calls.append(cmd)
        ENVS.append(k.get("env"))
        Path(w).mkdir(parents=True, exist_ok=True)
        (Path(w) / "results").mkdir(exist_ok=True)
        (Path(w) / "results" / "RESULTS.md").write_text("# results")
        return exit_code
    code = CC.run_gate_stream(campaigns, seeds=[42, 43, 44], work=work, saves=tmp_path / "saves", results_dir=tmp_path / "res", search_zips=[str(tmp_path / "in")], runner=runner,
                              download=dl.append, fetch=fetch or (lambda dest, log=print: {"path": str(tmp_path / "raw.json")}), java=lambda cmd: 0, **kw)
    return code, calls, dl, work


def test_a_fresh_start_fetches_the_data_and_runs_everything_then_offers_the_results_zip(tmp_path, capsys):
    code, calls, dl, work = _run(tmp_path, ["gate-stream"])
    assert code == 0 and len(calls) == 1
    assert calls[0][calls[0].index("--workdir") + 1] == str(work) and calls[0][calls[0].index("--settings-json") + 1] == str(work / "settings_notebook.json")
    assert "all" in calls[0] and calls[0][calls[0].index("--raw") + 1] == str(tmp_path / "raw.json")
    assert json.loads((work / "settings_notebook.json").read_text())["seeds"] == [42, 43, 44]
    assert [p.name for p in dl] == ["gate_stream_results.zip"] and (tmp_path / "res" / "gate_stream_results.zip").is_file()
    out = capsys.readouterr().out
    assert "starting from the beginning" in out and "finished" in out and "# results" in out


def test_a_prepared_work_folder_does_not_fetch_again(tmp_path):
    def no_fetch(*a, **k):
        raise AssertionError("must not download again")
    code, calls, _, _ = _run(tmp_path, ["gate-stream"], work_has=["stages/prepare.done"], fetch=no_fetch)
    assert code == 0 and "--raw" not in calls[0]


def test_a_progress_zip_in_content_is_restored_before_anything_runs(tmp_path, capsys):
    src = tmp_path / "src"
    for rel in ("stages/prepare.done", "stages/probe.done", "prereg.json"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text("{}")
    (tmp_path / "in").mkdir()
    CR.make_progress_zip(src, tmp_path / "in", "progress_20261212_100000.zip")
    code, calls, _, work = _run(tmp_path, ["gate-stream"], fetch=lambda *a, **k: (_ for _ in ()).throw(AssertionError("data is in the zip")))
    assert code == 0 and (work / "stages" / "probe.done").is_file() and "--raw" not in calls[0]
    assert "restored" in capsys.readouterr().out


def test_each_stop_code_gets_its_plain_words_and_stops_the_chain(tmp_path, capsys):
    for c in (3, 6, 7):
        code, calls, dl, _ = _run(tmp_path / f"c{c}", ["gate-stream", "gate-stream-kafka"], exit_code=c, work_has=["prereg.json"])
        out = capsys.readouterr().out
        assert code == c and len(calls) == 1 and CC.EXIT_TEXT[c].split(".")[0] in out and dl     # the second campaign is not started; the results zip is still offered


def test_the_kafka_campaign_needs_the_in_process_one_first_and_runs_seed_one(tmp_path):
    with pytest.raises(RuntimeError, match="needs the in-process campaign"):
        _run(tmp_path / "a", ["gate-stream-kafka"])
    code, calls, _, _ = _run(tmp_path / "b", ["gate-stream-kafka"], work_has=["prereg.json", "stages/prepare.done"])
    assert code == 0 and "kafka" in calls[0] and calls[0][calls[0].index("--seed") + 1] == "42" and calls[0][calls[0].index("--kafka-port") + 1] == "9092"


def test_an_unknown_campaign_name_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown gate-stream"):
        _run(tmp_path, ["gate-stream-typo"])


def _nb():
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "notebooks" / "infinitune_bench_colab.ipynb").read_text(encoding="utf-8"))


def test_the_notebook_routes_gate_stream_campaigns_to_their_own_cell_and_skips_the_benchmark_cells():
    cells = ["".join(c["source"]) for c in _nb()["cells"]]
    settings = next(c for c in cells if c.startswith("# ---- settings"))
    derived = next(c for c in cells if "BENCH_NEEDED = " in c)
    ns: dict = {}
    exec(settings.replace('CAMPAIGNS = ["core"]', 'CAMPAIGNS = ["gate-stream"]', 1), ns)           # noqa: S102 - our own notebook
    exec(derived[derived.index("BENCH_NEEDED = "):], ns)                                              # noqa: S102
    assert ns["BENCH_NEEDED"] == [] and ns["GATE_STREAM_NEEDED"] == ["gate-stream"] and ns["USE_DRIVE"] is False
    assert ns["GATE_STREAM_SEEDS"] == [42, 43, 44] and ns["REPO_BRANCH"] == "main"
    preflight = next(c for c in cells if c.startswith("# Preflight"))
    assert preflight.index("if BENCH_NEEDED:") < preflight.index("bench\", \"check\"")           # the benchmark preflight is skipped for gate-stream only
    gs = next(c for c in cells if "run_gate_stream(" in c)
    assert "GATE_STREAM_NEEDED" in gs and "results_dir=Path(\"/content\")" in gs
    assert not any("%%bash" in c for c in cells), "the clone cell must honour REPO_BRANCH, which a bash cell cannot read"
    assert any("git clone -q -b {REPO_BRANCH}" in c for c in cells)
    top = cells[0]
    assert "gate-stream-kafka" in top and "progress_" in top and "Allow" in top and "newest" in top


def test_the_approved_gpu_hours_reach_the_experiment_as_an_environment_variable(tmp_path, capsys):
    ENVS.clear()
    _run(tmp_path / "a", ["gate-stream"])
    assert ENVS[-1]["INFINITUNE_BUDGET_APPROVED_H"] == "4.0" and "[budget]" not in capsys.readouterr().out
    _run(tmp_path / "b", ["gate-stream"], approved_gpu_hours=4.7)
    assert ENVS[-1]["INFINITUNE_BUDGET_APPROVED_H"] == "4.7" and "approved up to 4.7 GPU hours" in capsys.readouterr().out


def test_the_analysis_campaign_needs_the_finished_campaign_and_runs_the_analyze_stage_without_a_broker(tmp_path):
    with pytest.raises(RuntimeError, match="needs the in-process campaign"):
        _run(tmp_path / "a", ["gate-stream-analyze"])
    work = tmp_path / "b" / "work"
    (work / "stages").mkdir(parents=True)
    (work / "prereg.json").write_text("{}")
    (work / "stages" / "prepare.done").write_text("{}")
    calls = []

    def runner(cmd, w, **k):
        calls.append(cmd)
        return 0
    code = CC.run_gate_stream(["gate-stream-analyze"], seeds=[42, 43, 44], work=work, saves=tmp_path / "saves", results_dir=tmp_path / "res", search_zips=[str(tmp_path / "in")], runner=runner,
                              download=None, fetch=lambda *a, **k: 1 / 0, java=lambda cmd: 1 / 0)       # no data fetch, no Java: it is a re-read of saved scores
    assert code == 0 and "analyze" in calls[0] and "kafka" not in calls[0]


def test_the_kafka_campaign_measures_the_speed_first_only_when_asked_and_only_once(tmp_path):
    code, calls, _, work = _run(tmp_path / "a", ["gate-stream-kafka"], work_has=["prereg.json", "stages/prepare.done"], extra_settings={"speed": "auto", "exploratory_arms": True})
    assert code == 0 and [next(x for x in c if x in ("speed", "kafka")) for c in calls] == ["speed", "kafka"]
    assert json.loads((work / "settings_notebook.json").read_text())["speed"] == "auto" and json.loads((work / "settings_notebook.json").read_text())["exploratory_arms"] is True
    code, calls, _, _ = _run(tmp_path / "b", ["gate-stream-kafka"], work_has=["prereg.json", "stages/prepare.done", "speed/speed_profile.json"], extra_settings={"speed": "auto"})
    assert [next(x for x in c if x in ("speed", "kafka")) for c in calls] == ["kafka"]               # the profile measured on this machine is reused
    code, calls, _, _ = _run(tmp_path / "c", ["gate-stream-kafka"], work_has=["prereg.json", "stages/prepare.done"], extra_settings={"speed": "off"})
    assert [next(x for x in c if x in ("speed", "kafka")) for c in calls] == ["kafka"]


def test_a_failed_speed_probe_does_not_stop_the_kafka_run(tmp_path, capsys):
    work = tmp_path / "work"
    (work / "stages").mkdir(parents=True)
    (work / "prereg.json").write_text("{}")
    calls = []

    def runner(cmd, w, **k):
        calls.append(cmd)
        return 1 if "speed" in cmd else 0
    code = CC.run_gate_stream(["gate-stream-kafka"], seeds=[42], work=work, saves=tmp_path / "saves", results_dir=tmp_path / "res", search_zips=[str(tmp_path / "in")], runner=runner,
                              download=None, fetch=lambda *a, **k: 1 / 0, java=lambda cmd: 0, extra_settings={"speed": "auto"})
    assert code == 0 and len(calls) == 2 and "continues with the pre-registered settings" in capsys.readouterr().out


def test_the_notebook_offers_the_new_campaigns_and_settings_and_does_not_demand_a_gpu_for_the_analysis():
    cells = ["".join(c["source"]) for c in _nb()["cells"]]
    settings = next(c for c in cells if c.startswith("# ---- settings"))
    ns: dict = {}
    exec(settings, ns)                                                                              # noqa: S102 - our own notebook
    assert ns["GATE_STREAM_SPEED"] == "auto" and ns["GATE_STREAM_EXPLORATORY_ARMS"] is True and "gate-stream-analyze" in settings
    gpu = next(c for c in cells if "nvidia-smi" in c and "NEEDS_GPU" in c)
    assert '"gate-stream-analyze"' in gpu and 'c not in' in gpu and "raise RuntimeError" in gpu
    gs = next(c for c in cells if "run_gate_stream(" in c)
    assert 'extra_settings={"speed": GATE_STREAM_SPEED, "exploratory_arms": GATE_STREAM_EXPLORATORY_ARMS,' in gs and "del sys.modules" in gs
    assert "gate-stream-analyze" in cells[0] and "Restart session" in cells[0]


def test_the_notebook_runs_the_confirmation_campaign_in_its_own_folder_with_new_seeds_and_a_ceiling():
    cells = ["".join(c["source"]) for c in _nb()["cells"]]
    settings = next(c for c in cells if c.startswith("# ---- settings"))
    ns: dict = {}
    exec(settings, ns)                                                                              # noqa: S102 - our own notebook
    assert ns["GATE_STREAM_V2_SEEDS"] == [45, 46, 47] and ns["GATE_STREAM_V2_MAX_GPU_HOURS"] == 3.0 and ns["GATE_STREAM_SEEDS"] == [42, 43, 44]
    assert ns["CAMPAIGNS"] == ["core"] and "gate-stream-v2" in settings
    gs = next(c for c in cells if "run_gate_stream(" in c)
    assert '_suffix = "_clean" if _clean else "_v2" if _v2 else ""' in gs and '"/content/gate_stream_work" + _suffix' in gs and "GATE_STREAM_V2_SEEDS if _v2 else GATE_STREAM_SEEDS" in gs
    assert '"max_gpu_hours": GATE_STREAM_V2_MAX_GPU_HOURS' in gs
    assert "gate-stream-v2" in cells[0] and "gate_stream_v2_results.zip" in cells[0] and "PREREG-gate-stream-v2.md" in cells[0]
    assert any(c.startswith("# Helper: run a command") and 'c.startswith("gate-stream")' in c for c in cells)            # the v2 campaign is routed to the gate-stream cell, not the benchmark runner
