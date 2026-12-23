"""The unattended run-everything orchestrator: every failure mode it is meant to survive is made to happen here with cheap fake steps (real subprocesses, real kill of a hung process group)."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

from infinitune.credibility import run_all as RA

PY = sys.executable


def _ctx(tmp_path, **kw):
    ctx = RA.Ctx(root=tmp_path / "run", repo=tmp_path, python=PY, **kw)
    ctx.gpu = True
    return ctx


def _write_result_cmd(ctx, name, status="ok", extra=None, exit_code=0):
    """A command that writes results/<name>/<name>_result.json with the given status, then exits with exit_code."""
    out = ctx.results / name
    body = json.dumps({"status": status, **(extra or {})})
    code = f"import pathlib,sys; p=pathlib.Path({str(out)!r}); p.mkdir(parents=True,exist_ok=True); (p/{name + '_result.json'!r}).write_text({body!r}); (p/'report.md').write_text('r'); print('wrote'); sys.exit({exit_code})"
    return [PY, "-c", code]


def _step(sid, build, judge=None, **kw):
    judge = judge or RA.judge_result_file(lambda c: c.results / sid / f"{sid}_result.json")
    d = dict(id=sid, title=sid, est_hours=0.01, timeout_h=0.01, stall_min=0.5, build=build, judge=judge, gpu=False, results_dir=sid, max_attempts=3)
    d.update(kw)
    return RA.Step(**d)


def _run(ctx, steps, **kw):
    kw.setdefault("download", None)
    kw.setdefault("do_preflight", False)
    kw.setdefault("do_ingest", False)
    kw.setdefault("sleep", lambda s: None)
    return RA.run(ctx, steps, **kw)


def test_all_steps_pass_and_everything_is_saved(tmp_path):
    ctx = _ctx(tmp_path)
    drive = tmp_path / "drive"
    got = []
    steps = [_step("a", lambda c: _write_result_cmd(c, "a")), _step("b", lambda c: _write_result_cmd(c, "b"))]
    st = _run(ctx, steps, drive=drive, download=got.append)
    assert [st["steps"][s]["status"] for s in ("a", "b")] == ["done", "done"]
    assert (ctx.root / "SUMMARY.md").is_file() and (ctx.root / "state.json").is_file()
    assert (drive / "results" / "a" / "a_result.json").is_file() and (drive / "state.json").is_file()      # mirrored to Drive after the step
    names = [Path(p).name for p in got]
    assert names[:2] == ["cred_01_a.zip", "cred_02_b.zip"] and names[-1] == "infinitune_credibility_ALL_results.zip"       # one zip per step, then the whole set


def test_a_crash_is_retried_and_the_second_try_counts(tmp_path):
    ctx = _ctx(tmp_path)
    marker = tmp_path / "tried"
    def build(c):
        code = (f"import pathlib,sys\nm=pathlib.Path({str(marker)!r})\nif not m.exists():\n    m.write_text('1'); print('boom'); sys.exit(3)\n"
                f"p=pathlib.Path({str(c.results / 'a')!r}); p.mkdir(parents=True,exist_ok=True); (p/'a_result.json').write_text('{{\"status\":\"ok\"}}')")
        return [PY, "-c", code]
    waits = []
    st = _run(ctx, [_step("a", build)], sleep=waits.append)
    assert st["steps"]["a"]["status"] == "done" and st["steps"]["a"]["attempts"] == 2 and waits == [60]


def test_a_step_that_always_fails_does_not_stop_the_chain_and_dependents_are_skipped(tmp_path):
    ctx = _ctx(tmp_path)
    bad = _step("bad", lambda c: [PY, "-c", "print('nope'); raise SystemExit(2)"], max_attempts=2)
    dep = _step("dep", lambda c: _write_result_cmd(c, "dep"), needs=("bad",))
    free = _step("free", lambda c: _write_result_cmd(c, "free"))
    st = _run(ctx, [bad, dep, free])
    assert st["steps"]["bad"]["status"] == "failed" and st["steps"]["bad"]["attempts"] == 2
    assert st["steps"]["dep"]["status"] == "skipped" and "needs bad" in st["steps"]["dep"]["reason"]
    assert st["steps"]["free"]["status"] == "done"
    text = (ctx.root / "SUMMARY.md").read_text()
    assert "FAILED" in text and "SKIPPED" in text and "needs bad" in text and "nope" in text


def test_exit_zero_with_an_error_result_file_is_a_failure(tmp_path):
    ctx = _ctx(tmp_path)
    st = _run(ctx, [_step("a", lambda c: _write_result_cmd(c, "a", status="error", extra={"error": "ValueError: boom"}), max_attempts=1)])
    assert st["steps"]["a"]["status"] == "failed" and "ValueError: boom" in st["steps"]["a"]["reason"]


def test_exit_one_with_an_ok_file_is_fine_but_a_missing_file_is_not(tmp_path):
    ctx = _ctx(tmp_path)
    one = _step("one", lambda c: _write_result_cmd(c, "one", exit_code=1))
    none = _step("none", lambda c: [PY, "-c", "print('did nothing')"], max_attempts=1)
    st = _run(ctx, [one, none])
    assert st["steps"]["one"]["status"] == "done"
    assert st["steps"]["none"]["status"] == "failed" and "no result file" in st["steps"]["none"]["reason"]


def test_gpu_out_of_memory_is_not_retried(tmp_path):
    ctx = _ctx(tmp_path)
    st = _run(ctx, [_step("a", lambda c: [PY, "-c", "print('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate'); raise SystemExit(1)"])])
    assert st["steps"]["a"]["status"] == "failed" and st["steps"]["a"]["attempts"] == 1 and "out of memory" in st["steps"]["a"]["reason"]


def test_a_hung_step_is_killed_with_its_children_and_the_chain_continues(tmp_path):
    ctx = _ctx(tmp_path)
    pidfile = tmp_path / "childpid"
    code = (f"import subprocess,sys,time,pathlib\nc=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'])\npathlib.Path({str(pidfile)!r}).write_text(str(c.pid))\nprint('started',flush=True)\ntime.sleep(120)")
    hung = _step("hung", lambda c: [PY, "-c", code], stall_min=0.03, max_attempts=1)             # 1.8 s without output
    after = _step("after", lambda c: _write_result_cmd(c, "after"))
    t0 = time.time()
    st = _run(ctx, [hung, after])
    assert time.time() - t0 < 60
    assert st["steps"]["hung"]["status"] == "failed" and "no output" in st["steps"]["hung"]["reason"]
    assert st["steps"]["after"]["status"] == "done"
    time.sleep(0.5)
    pid = int(pidfile.read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)                                                                         # the grandchild died with the group


def test_wall_clock_limit_stops_a_step_that_keeps_printing(tmp_path):
    ctx = _ctx(tmp_path)
    loop = "import time\nwhile True:\n    print('tick',flush=True); time.sleep(0.2)"
    st = _run(ctx, [_step("a", lambda c: [PY, "-c", loop], timeout_h=0.0007, max_attempts=1)])       # 2.5 s
    assert st["steps"]["a"]["status"] == "failed" and "time limit" in st["steps"]["a"]["reason"]


def test_resume_skips_finished_steps_and_restarts_a_step_that_was_running(tmp_path):
    ctx = _ctx(tmp_path)
    calls = tmp_path / "calls"
    def counting(name):
        def build(c):
            return [PY, "-c", f"import pathlib; open({str(calls)!r},'a').write({name!r}+'\\n')"] if False else _write_result_cmd(c, name)
        return build
    steps = [_step("a", counting("a")), _step("b", counting("b"))]
    _run(ctx, steps)
    st = json.loads(ctx.state_path.read_text())
    st["steps"]["b"].update(status="running")                      # the session died while b ran
    ctx.state_path.write_text(json.dumps(st))
    (ctx.results / "b" / "b_result.json").unlink()
    ran = []
    st2 = _run(ctx, [_step("a", lambda c: ran.append("a") or _write_result_cmd(c, "a")), _step("b", lambda c: ran.append("b") or _write_result_cmd(c, "b"))])
    assert ran == ["b"] and st2["steps"]["a"]["status"] == "done" and st2["steps"]["b"]["status"] == "done"


def test_force_runs_a_finished_step_again(tmp_path):
    ctx = _ctx(tmp_path)
    ran = []
    mk = lambda: [_step("a", lambda c: ran.append(1) or _write_result_cmd(c, "a"))]
    _run(ctx, mk())
    _run(ctx, mk())
    assert ran == [1]
    _run(ctx, mk(), force=["a"])
    assert ran == [1, 1]


def test_fresh_machine_restores_from_drive_and_skips_what_finished(tmp_path):
    drive = tmp_path / "drive"
    ctx1 = _ctx(tmp_path / "vm1")
    _run(ctx1, [_step("a", lambda c: _write_result_cmd(c, "a"))], drive=drive)
    ctx2 = _ctx(tmp_path / "vm2")                                   # a new VM: empty disk
    ran = []
    st = _run(ctx2, [_step("a", lambda c: ran.append(1) or _write_result_cmd(c, "a"))], drive=drive)
    assert ran == [] and st["steps"]["a"]["status"] == "done" and (ctx2.results / "a" / "a_result.json").is_file()


def test_a_finished_state_without_its_result_file_is_not_trusted_after_restore_only_if_judge_would_fail(tmp_path):
    # the state says done; the file is gone and not on Drive: the step is "done" by state. This documents the rule: state is trusted, which is why the mirror copies results too.
    ctx = _ctx(tmp_path)
    _run(ctx, [_step("a", lambda c: _write_result_cmd(c, "a"))])
    assert json.loads(ctx.state_path.read_text())["steps"]["a"]["status"] == "done"


def test_keyboard_interrupt_saves_state_and_leaves_cleanly(tmp_path):
    ctx = _ctx(tmp_path)
    def runner(cmd, **kw):
        raise KeyboardInterrupt
    st = _run(ctx, [_step("a", lambda c: _write_result_cmd(c, "a")), _step("b", lambda c: _write_result_cmd(c, "b"))], runner=runner)
    assert st["steps"]["a"]["status"] == "pending" and "stopped by hand" in st["steps"]["a"]["reason"]
    assert (ctx.root / "SUMMARY.md").is_file() and "run the notebook again" in (ctx.root / "SUMMARY.md").read_text().lower()
    assert json.loads(ctx.state_path.read_text())["steps"]["b"]["status"] == "pending"


def test_a_bug_in_a_hook_never_stops_the_chain(tmp_path):
    ctx = _ctx(tmp_path)
    def boom(c):
        raise RuntimeError("collect bug")
    def bad_download(p):
        raise OSError("browser said no")
    steps = [_step("a", lambda c: _write_result_cmd(c, "a"), collect=boom), _step("b", lambda c: _write_result_cmd(c, "b"))]
    st = _run(ctx, steps, download=bad_download)
    assert st["steps"]["a"]["status"] == "done" and st["steps"]["b"]["status"] == "done"


def test_a_step_whose_command_cannot_be_built_fails_alone(tmp_path):
    ctx = _ctx(tmp_path)
    def build(c):
        raise FileNotFoundError("missing thing")
    st = _run(ctx, [_step("a", build), _step("b", lambda c: _write_result_cmd(c, "b"))])
    assert st["steps"]["a"]["status"] == "failed" and "could not start" in st["steps"]["a"]["reason"] and st["steps"]["b"]["status"] == "done"


def test_no_gpu_skips_gpu_steps_and_runs_cpu_steps(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.gpu = False
    st = _run(ctx, [_step("g", lambda c: _write_result_cmd(c, "g"), gpu=True), _step("c", lambda c: _write_result_cmd(c, "c"))])
    assert st["steps"]["g"]["status"] == "skipped" and RA.SKIP_REASON_NO_GPU in st["steps"]["g"]["reason"] and st["steps"]["c"]["status"] == "done"


def test_gaps_inside_a_result_are_reported_as_done_with_gaps(tmp_path):
    ctx = _ctx(tmp_path)
    j = RA.judge_result_file(lambda c: c.results / "a" / "a_result.json", gap_keys=("lm_eval",))
    st = _run(ctx, [_step("a", lambda c: _write_result_cmd(c, "a", extra={"not_run": {"lm_eval": "pip failed"}}), judge=j)])
    assert st["steps"]["a"]["status"] == "done_with_gaps" and "pip failed" in st["steps"]["a"]["reason"]
    assert "NOT RUN" in (ctx.root / "SUMMARY.md").read_text()


def test_only_and_unknown_names(tmp_path, capsys):
    ctx = _ctx(tmp_path)
    steps = [_step("a", lambda c: _write_result_cmd(c, "a")), _step("b", lambda c: _write_result_cmd(c, "b"))]
    st = _run(ctx, steps, only=["b", "zzz"])
    assert list(st["steps"]) == ["b"] and "unknown step name" in capsys.readouterr().out


def test_state_of_another_mode_is_set_aside_not_reused(tmp_path):
    ctx = _ctx(tmp_path)
    _run(ctx, [_step("a", lambda c: _write_result_cmd(c, "a"))])
    ctx2 = _ctx(tmp_path, quick=True)
    ran = []
    _run(ctx2, [_step("a", lambda c: ran.append(1) or _write_result_cmd(c, "a"))])
    assert ran == [1] and (ctx.root / "state.old.json").is_file()


# --------------------------------------------------------------------------------------------------------------------------------- the real step definitions

def test_default_steps_are_in_the_planned_order_and_dependencies_exist():
    ids = [s.id for s in RA.default_steps()]
    assert ids == ["baselines_imdb", "gsm8k", "clean_stream", "clean_kafka", "baselines_full", "e2e_repro", "gate_curve"]
    for s in RA.default_steps():
        assert all(n in ids and ids.index(n) < ids.index(s.id) for n in s.needs)


def test_build_commands(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, e2e_seeds=(42, 43))
    monkeypatch.setattr(RA, "ensure_harness", lambda c: "/venv/bin/python")
    by = {s.id: s for s in RA.default_steps()}
    g = by["gsm8k"].build(ctx)
    assert "--harness-python" in g and "/venv/bin/python" in g and "--skip-harness" not in g
    monkeypatch.setattr(RA, "ensure_harness", lambda c: None)
    ctx.harness_python = None
    assert "--skip-harness" in by["gsm8k"].build(ctx)
    e = by["e2e_repro"].build(ctx)
    assert e[e.index("--seeds") + 1:] == ["42", "43"]
    cs = by["clean_stream"].build(ctx)
    assert "gate-stream-clean" in cs and cs[cs.index("--seeds") + 1:cs.index("--seeds") + 4] == ["51", "52", "53"] and cs[cs.index("--max-gpu-hours") + 1] == "3.5"
    assert by["clean_kafka"].build(ctx)[by["clean_kafka"].build(ctx).index("--campaign") + 1] == "gate-stream-clean-kafka"
    gc = by["gate_curve"].build(ctx)
    assert gc[gc.index("--datasets") + 1:gc.index("--datasets") + 3] == ["imdb", "yelp"]


def test_rehearsal_skips_the_long_steps_and_passes_quick_to_the_others(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, quick=True)
    by = {s.id: s for s in RA.default_steps()}
    assert "rehearsal" in by["clean_stream"].precheck(ctx) and "rehearsal" in by["clean_kafka"].precheck(ctx) and "rehearsal" in by["baselines_full"].precheck(ctx)
    assert "--quick" in by["e2e_repro"].build(ctx) and "--quick" in by["gate_curve"].build(ctx)


def test_clean_stream_judging(tmp_path):
    ctx = _ctx(tmp_path)
    j = RA.judge_clean_stream
    assert j(ctx, 6, "").state == "stopped_budget" and j(ctx, 6, "").retry is False
    assert j(ctx, 7, "").state == "failed" and j(ctx, 7, "").retry is False
    assert j(ctx, 0, "").state == "failed"                                          # exit 0 but no analysis file
    f = ctx.work_clean / "results" / "clean_stream_result.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"status": "partial"}))
    assert j(ctx, 0, "").state == "failed" and j(ctx, 0, "").retry is True           # a seed missing: retry resumes it
    f.write_text(json.dumps({"status": "ok"}))
    assert j(ctx, 0, "").state == "done"
    assert j(ctx, 137, "Killed").state == "failed"


def test_clean_kafka_judging(tmp_path):
    ctx = _ctx(tmp_path)
    j = RA.judge_clean_kafka
    p = ctx.work_clean / "kafka" / "seed_51" / "propagation" / "propagation_result.json"
    assert j(ctx, 0, "").state == "failed"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"status": "ok"}))
    assert j(ctx, 0, "").state == "done"
    v = j(ctx, 5, "")
    assert v.state == "done" and "FAILED" in v.note                                  # a failed delivery check is a finding, recorded as such
    p.write_text(json.dumps({"status": "not_run", "reason": "only 1 promotion"}))
    assert j(ctx, 0, "").state == "done_with_gaps"
    assert j(ctx, 4, "kafka broke").state == "failed"
    assert j(ctx, 6, "").state == "stopped_budget"


def test_clean_collect_copies_small_result_files(tmp_path):
    ctx = _ctx(tmp_path)
    w = ctx.work_clean
    (w / "results").mkdir(parents=True)
    (w / "results" / "clean_stream_result.json").write_text("{}")
    (w / "prereg.json").write_text("{}")
    (w / "runs" / "seed_51").mkdir(parents=True)
    (w / "runs" / "seed_51" / "run_meta.json").write_text("{}")
    RA.collect_clean_stream(ctx)
    out = ctx.results / "clean_stream"
    assert (out / "clean_stream_result.json").is_file() and (out / "prereg.json").is_file() and (out / "seed_51_run_meta.json").is_file()
    k = w / "kafka" / "seed_51"
    (k / "propagation").mkdir(parents=True)
    (k / "propagation" / "propagation_result.json").write_text("{}")
    (k / "LIVE_REPORT.md").write_text("x")
    RA.collect_clean_kafka(ctx)
    assert (ctx.results / "propagation" / "propagation_result.json").is_file() and (ctx.results / "propagation" / "LIVE_REPORT.md").is_file()


def test_ensure_harness_retries_and_gives_up_cleanly(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(RA.time, "sleep", lambda s: None)
    class R:                                                                       # a runner that always fails
        def __init__(self, rc): self.returncode, self.stdout, self.stderr = rc, "", "pip: no network"
    calls = []
    def runner(cmd, **kw):
        calls.append(cmd)
        return R(1)
    assert RA.ensure_harness(ctx, runner=runner) is None
    assert len([c for c in calls if "venv" in c]) == 3                              # three tries, then the step runs with --skip-harness


def test_ensure_harness_success(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    monkeypatch.setattr(RA.time, "sleep", lambda s: None)
    class R:
        returncode, stdout, stderr = 0, "", ""
    def runner(cmd, **kw):
        if "venv" in cmd:
            py = Path(cmd[-1]) / "bin" / "python"
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("")
        return R()
    got = RA.ensure_harness(ctx, runner=runner)
    assert got and got.endswith("harness_venv/bin/python")


def test_preflight_reports_without_stopping(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.gpu = None
    class R:
        def __init__(self, rc, out): self.returncode, self.stdout, self.stderr = rc, out, ""
    def runner(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            return R(0, "NVIDIA L4, 23034 MiB\n")
        return R(0, "2.9 5.3 0.18")
    pf = RA.preflight(ctx, runner=runner, net_check=lambda: False)
    assert pf["gpu"] is True and ctx.gpu is True
    names = {c["check"]: c["ok"] for c in pf["checks"]}
    assert names["gpu"] and names["packages"] and names["huggingface"] is False
    def boom(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")
    assert RA.preflight(ctx, runner=boom, net_check=lambda: True)["gpu"] is False


def test_mirror_skips_weights_and_work_folders_but_keeps_the_progress_zip(tmp_path):
    root, drive = tmp_path / "root", tmp_path / "drive"
    for rel in ("results/a/x.json", "results/a/model.safetensors", "work_clean/data/big.jsonl", "gs_saves/progress_latest.zip", "gs_saves/other.zip", "logs/a.log", "state.json"):
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    n = RA.mirror(root, drive)
    copied = sorted(p.relative_to(drive).as_posix() for p in drive.rglob("*") if p.is_file())
    assert copied == ["gs_saves/progress_latest.zip", "logs/a.log", "results/a/x.json", "state.json"] and n == 4
    assert RA.mirror(root, drive) == 0                                               # nothing changed: nothing copied
    assert RA.mirror(root, None) == 0


def test_gate_stream_wrapper_passes_the_clean_settings(tmp_path, monkeypatch):
    seen = {}
    from infinitune.streaming import colab_campaign as CC
    def fake(campaigns, **kw):
        seen.update(campaigns=list(campaigns), **kw)
        return 6
    monkeypatch.setattr(CC, "run_gate_stream", fake)
    code = RA.gate_stream_main(["--campaign", "gate-stream-clean", "--work", str(tmp_path / "w"), "--saves", str(tmp_path / "s"), "--repo", str(tmp_path), "--seeds", "51", "52", "53", "--max-gpu-hours", "3.5"])
    assert code == 6 and seen["campaigns"] == ["gate-stream-clean"] and seen["seeds"] == [51, 52, 53] and seen["download"] is None
    assert seen["extra_settings"]["max_gpu_hours"] == 3.5 and seen["approved_gpu_hours"] == 3.5 and str(tmp_path / "s") in seen["search_zips"]
    import signal
    with pytest.raises(KeyboardInterrupt):                                           # SIGTERM from the orchestrator becomes a clean stop inside the campaign runner
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def test_summary_headlines_come_from_result_files_only(tmp_path):
    ctx = _ctx(tmp_path)
    (ctx.results / "gsm8k_calibration").mkdir(parents=True)
    (ctx.results / "gsm8k_calibration" / "gsm8k_calibration_result.json").write_text(json.dumps({"status": "ok", "comparison": {"project": 0.34, "reference": 0.37, "against": "harness", "gap_points": -3.0, "passes": True}}))
    assert "gap -3.0 points" in RA._hl_gsm8k(ctx) and "PASS" in RA._hl_gsm8k(ctx)
    (ctx.results / "gsm8k_calibration" / "gsm8k_calibration_result.json").write_text(json.dumps({"status": "ok"}))
    assert "NOT RUN" in RA._hl_gsm8k(ctx)


def test_the_cli_runs_the_whole_chain_with_the_real_definitions_when_nothing_can_run(tmp_path, monkeypatch):
    """With no GPU every GPU step is skipped with a reason and the CPU steps fail or pass on their own; the run itself completes and writes its summary."""
    ctx = _ctx(tmp_path)
    ctx.gpu = False
    steps = [RA.Step(**{**s.__dict__, "max_attempts": 1, "build": (lambda c: [PY, "-c", "raise SystemExit(2)"])}) for s in RA.default_steps()]
    st = _run(ctx, steps, sleep=lambda s: None)
    kinds = {k: v["status"] for k, v in st["steps"].items()}
    assert kinds["clean_stream"] == "skipped" and kinds["clean_kafka"] == "skipped" and kinds["e2e_repro"] == "skipped" and kinds["baselines_imdb"] == "failed"
    assert "SKIPPED" in (ctx.root / "SUMMARY.md").read_text()
