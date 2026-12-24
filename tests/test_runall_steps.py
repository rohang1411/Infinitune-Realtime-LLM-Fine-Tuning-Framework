"""The real steps of the unattended run: every command line fits the real command-line tools, every result file is read the right way, and nothing planned is missing."""
import argparse
import importlib
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from infinitune.runall import steps as S

REPO = Path(__file__).resolve().parents[1]
STEPS = {s.id: s for s in S.all_steps()}


@pytest.fixture
def ctx(tmp_path):
    return S.Ctx(root=tmp_path / "run", repo=REPO, env_dir=tmp_path / "envs")


def put(path, **d):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d))
    return path


class Parsed(Exception):
    pass


def _module_and_args(cmd):
    """The `python -m module args` part of a phase; the GSM8K step wraps it in a small shell line."""
    if "-m" not in cmd or cmd[0] == "bash" and "-c" in cmd and "gsm8k_calibration" not in " ".join(cmd):
        return None
    i = cmd.index("-m")
    return cmd[i + 1], cmd[i + 2:]


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("sid", list(STEPS))
def test_every_command_is_understood_by_the_real_tool(ctx, monkeypatch, sid, check):
    s = STEPS[sid]
    if check and not s.check_min:
        pytest.skip("this step has no small check")
    seen = 0
    for ph in s.phases(ctx, ctx.base(sid, check), check):
        assert all(isinstance(x, str) for x in ph.cmd), "every argument must be text"
        m = _module_and_args(ph.cmd)
        if m is None:
            assert ph.optional and "pip install" in ph.cmd[-1]
            continue
        module, args = m
        seen += 1
        if module == "infinitune.cli":
            from typer.main import get_command
            from infinitune.cli import app
            cmd, info = get_command(app), "x"
            while hasattr(cmd, "commands"):
                cmd, args = cmd.commands[args[0]], args[1:]
            cmd.make_context(info, list(args))                                 # raises on an unknown option or a wrong type
            continue
        real = argparse.ArgumentParser.parse_args

        def parse(self, a=None, n=None):
            raise Parsed(real(self, a, n))
        with monkeypatch.context() as mp:
            mp.setattr(argparse.ArgumentParser, "parse_args", parse)
            with pytest.raises(Parsed):
                importlib.import_module(module).main(list(args))
    assert seen


def test_nothing_that_was_planned_is_missing_and_the_order_respects_what_needs_what():
    ids = list(STEPS)
    assert ids == ["clean_stream", "clean_kafka", "baselines", "gsm8k", "gate_curve", "e2e_repro", "scale", "fit_accuracy", "alpaca_judge", "loadtest"]
    runbook = (REPO / "docs/ImplementationPlan/08_Runbook_Pending_Runs.md").read_text(encoding="utf-8")
    for campaign in ("gate-stream-clean", "gate-stream-clean-kafka", "cred-baselines", "cred-gsm8k", "cred-gate-curve", "cred-e2e-repro", "scale", "cred-fit-accuracy", "cred-alpaca-judge", "loadtest"):
        assert campaign in runbook
    assert all(s.check_min for s in STEPS.values() if s.id not in ("clean_stream", "baselines"))      # clean_stream runs its own check on the real model first; baselines takes minutes on a CPU


def test_the_clean_stream_wrapper_calls_the_campaign_with_the_written_down_settings(ctx, monkeypatch, tmp_path):
    from infinitune.runall import clean_stream as C
    from infinitune.streaming import colab_campaign as CC
    sig, got = inspect.signature(CC.run_gate_stream), {}

    def fake(*a, **k):
        sig.bind(*a, **k)
        got.update(k, campaigns=a[0])
        return 6
    monkeypatch.setattr(CC, "run_gate_stream", fake)
    cmd = STEPS["clean_stream"].phases(ctx, ctx.base("clean_stream"), False)[0].cmd
    assert C.main(cmd[cmd.index("-m") + 2:]) == 6                               # the exit code reaches the judge
    assert got["campaigns"] == ["gate-stream-clean"] and list(got["seeds"]) == [51, 52, 53]
    assert got["approved_gpu_hours"] == 3.5 and got["extra_settings"]["max_gpu_hours"] == 3.5 and got["download"] is None


# ---------------------------------------------------------------------------------------------------------------- judging

def judge(ctx, sid, code=0, check=False):
    return STEPS[sid].judge(ctx, ctx.base(sid, check), check, code)


SIMPLE = {"gsm8k": "gsm8k_calibration_result.json", "gate_curve": "gate_curve_result.json", "e2e_repro": "e2e_repro_result.json", "fit_accuracy": "fit_accuracy_result.json", "alpaca_judge": "alpaca_judge_result.json",
          "baselines": "baselines_result.json"}


@pytest.mark.parametrize("sid", list(SIMPLE))
def test_done_needs_an_ok_result_file(ctx, sid):
    f = ctx.base(sid) / SIMPLE[sid]
    assert judge(ctx, sid).state == S.FAILED                                    # exit code 0 and no file
    put(f, status="error", error="boom")
    v = judge(ctx, sid)
    assert v.state == S.FAILED and "boom" in v.note
    put(f, status="ok", imdb={"a": 1}, huffpost={"a": 1})
    assert judge(ctx, sid).state == S.DONE
    assert judge(ctx, sid, code=-9).state == S.FAILED                           # killed: the file may be an older one
    f.write_text('{"status": "ok"')
    assert judge(ctx, sid).state == S.FAILED                                    # half a file


def test_a_missing_part_is_said(ctx):
    put(ctx.base("gsm8k") / SIMPLE["gsm8k"], status="ok", not_run={"lm_eval": "could not be installed"})
    v = judge(ctx, "gsm8k")
    assert v.state == S.GAPS and "could not be installed" in v.note
    put(ctx.base("baselines") / SIMPLE["baselines"], status="ok", imdb={"a": 1})
    assert judge(ctx, "baselines").state == S.FAILED


def test_the_stream_exit_codes(ctx):
    assert judge(ctx, "clean_stream", 6).state == S.BUDGET and judge(ctx, "clean_stream", 6).retry is False
    assert judge(ctx, "clean_stream", 7).state == S.FAILED and judge(ctx, "clean_stream", 7).retry is False
    assert judge(ctx, "clean_stream", 0).state == S.FAILED
    put(ctx.clean_work / "results" / "clean_stream_result.json", status="ok", included_seeds=[51, 52], hypotheses={"primary_holds": False})
    assert judge(ctx, "clean_stream", 0).state == S.DONE
    s = STEPS["clean_stream"]
    assert "does NOT hold" in s.headline(ctx, ctx.base(s.id)) and any("2 of 3 seeds" in w for w in s.warnings(ctx, ctx.base(s.id)))


def test_a_failed_delivery_check_is_a_finding_and_a_dead_live_run_is_not(ctx):
    f = S._kafka_dir(ctx) / "propagation" / "propagation_result.json"
    assert judge(ctx, "clean_kafka", 5).state == S.FAILED
    put(f, status="ok", passed=False, n_promotions=21)
    v = judge(ctx, "clean_kafka", 5)
    assert v.state == S.DONE and "FAILED" in v.note
    assert judge(ctx, "clean_kafka", 4).state == S.FAILED
    assert judge(ctx, "clean_kafka", 0).state == S.DONE
    assert "NOT passed" in STEPS["clean_kafka"].headline(ctx, ctx.base("clean_kafka"))


def test_steps_wait_for_the_stream_they_need(ctx):
    assert STEPS["clean_kafka"].needs(ctx) and STEPS["baselines"].needs(ctx)
    put(ctx.clean_work / "data" / "streams" / "train_clean.jsonl", a=1)
    assert STEPS["baselines"].needs(ctx) is None
    put(ctx.clean_work / "prereg.json", a=1)
    put(ctx.clean_work / "runs" / "seed_51" / "run_meta.json", status="running")
    assert STEPS["clean_kafka"].needs(ctx)
    put(ctx.clean_work / "runs" / "seed_51" / "run_meta.json", status="done")
    assert STEPS["clean_kafka"].needs(ctx) is None


def test_the_gate_check_accepts_a_weak_first_model_and_the_real_run_does_not(ctx):
    nr = {"imdb": "RuntimeError: the first model was not promoted", "yelp": "RuntimeError: the first model was not promoted"}
    for check in (True, False):
        put(ctx.base("gate_curve", check) / SIMPLE["gate_curve"], status="error", not_run=nr)
    assert judge(ctx, "gate_curve", 1, check=True).state == S.DONE
    v = judge(ctx, "gate_curve", 1)
    assert v.state == S.FAILED and v.retry is False


def test_scale_and_loadtest_report_each_part(ctx):
    put(S._scale_file(ctx.base("scale"), S.SCALE[0]), status="ok", evaluation={"paired_comparison": {"delta_tuned_minus_base": 0}})
    put(S._scale_file(ctx.base("scale"), S.SCALE[1]), status="error", error="CUDA out of memory")
    v = judge(ctx, "scale")
    assert v.state == S.GAPS and "qlora: CUDA out of memory" in v.note
    assert any("exactly the same" in w for w in STEPS["scale"].warnings(ctx, ctx.base("scale")))
    put(S._scale_file(ctx.base("scale"), S.SCALE[0]), status="ok", evaluation={"paired_comparison": {"delta_tuned_minus_base": 0.48}, "paired_comparison_vs_fewshot": {"delta_tuned_minus_base": -0.037}})
    assert "untuned with examples -3.7, untuned without +48.0 points" in STEPS["scale"].headline(ctx, ctx.base("scale"))          # the fair comparison comes first
    f = S._loadtest_file(ctx.base("loadtest"))
    put(f, status="ok", engines=[{"engine": "peft", "status": "ok", "swap": {"status": "ok"}}, {"engine": "vllm", "status": "not_run", "reason": "no vLLM"}])
    v = judge(ctx, "loadtest")
    assert v.state == S.GAPS and "no vLLM" in v.note


def test_a_memory_probe_that_never_loaded_says_why(ctx):
    put(ctx.base("fit_accuracy") / SIMPLE["fit_accuracy"], status="error", rows={"calibration": [{"config": "a", "status": "error", "reason": "OSError: cannot download"}], "held_out": []})
    assert "cannot download" in judge(ctx, "fit_accuracy", 2).note


def test_numbers_that_are_not_numbers_are_pointed_out():
    assert any("not finite" in w for w in S.look_twice({"status": "ok", "a": {"b": [1.0, float("nan")]}}))
    assert any("smoke" in w for w in S.look_twice({"status": "ok", "quick": True})) and not S.look_twice({"status": "ok", "a": 1.0})


def test_headlines_and_warnings_survive_any_result(ctx):
    for s in STEPS.values():
        base = ctx.base(s.id)
        assert isinstance(s.headline(ctx, base), str) and isinstance(s.warnings(ctx, base), list)


@pytest.mark.skipif(sys.platform != "linux", reason="the unattended run is for Linux (Colab)")
def test_a_python_without_ensurepip_still_gets_its_environment(tmp_path):
    """What Colab's Python can do: `python -m venv` leaves a folder and fails. Then virtualenv is used. No network: both tools are stand-ins."""
    log, py = tmp_path / "log", tmp_path / "python"
    good = f'#!/bin/bash\\necho "env $*" >> {log}\\n[ "$2" = "import mod" ] && [ ! -e {tmp_path}/installed ] && exit 1\\n[ "$3" = install ] && touch {tmp_path}/installed\\nexit 0\\n'
    py.write_text(f'#!/bin/bash\necho "$*" >> {log}\nd="${{@: -1}}"\n[ "$2" = venv ] && {{ mkdir -p "$d"; exit 1; }}\nif [ "$2" = virtualenv ]; then [ -e "$d" ] && exit 9; mkdir -p "$d/bin"; printf \'{good}\' > "$d/bin/python"; chmod +x "$d/bin/python"; fi\nexit 0\n')
    py.chmod(0o755)
    ctx = S.Ctx(root=tmp_path / "r", repo=REPO, python=str(py), env_dir=tmp_path / "envs")
    cmd = S._install(ctx, ctx.env_dir / "x" / "bin" / "python", "pkg", "mod", share=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = log.read_text()
    assert re.search(r"-m venv --system-site-packages .*x\n-m pip install -q virtualenv\n-m virtualenv -q --system-site-packages .*x\nenv -m pip install -q pkg", text), text
    n = len(text.splitlines())
    assert subprocess.run(cmd).returncode == 0 and len(log.read_text().splitlines()) == n + 1            # the second time it only looks
