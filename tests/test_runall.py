"""The unattended run (infinitune/runall): pause, resume on another machine, damaged saves, hangs, leftovers, diagnosis. Steps here are tiny scripts; the real ones are checked in
test_runall_steps.py and test_resume_equivalence.py."""
import json
import os
import re
import base64
import signal
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from infinitune.runall import browser, diagnose as D, main as M, process as P, snapshot as Z, steps as S

pytestmark = pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="the unattended run is for Linux (Colab)")
REPO = Path(__file__).resolve().parents[1]

# counts to n, one save per tick, like a real trainer: state first, result last
COUNTER = r"""
import json, os, sys, time
from pathlib import Path
base, n, delay = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
f = base / "cycles.jsonl"
done = len(f.read_text().splitlines()) if f.exists() else 0
print("resuming at", done, flush=True)
for i in range(done, n):
    time.sleep(delay)
    with f.open("a") as fh: fh.write(json.dumps({"i": i}) + "\n")
    print("did", i, flush=True)
(base / "r_result.json").write_text(json.dumps({"status": "ok", "rows": [json.loads(x)["i"] for x in f.read_text().splitlines()]}))
"""


def script(code, *args):
    return lambda ctx, base, check: [S.Phase("run", [sys.executable, "-c", code, str(base), *map(str, args)])]


def step(sid, phases, **kw):
    kw.setdefault("judge", lambda ctx, base, check, code: S._file_verdict(base / "r_result.json", code))
    return S.Step(sid, f"test {sid}", 0.1, kw.pop("timeout_h", 1.0), phases, **kw)


def ok_step(sid, **kw):
    return step(sid, script("import sys, pathlib; pathlib.Path(sys.argv[1], 'r_result.json').write_text('{\"status\": \"ok\"}')"), **kw)


def make(tmp_path, steps, *, root=None, saves=None, **kw):
    kw.setdefault("send", None)
    kw.setdefault("gpu", lambda: "L4")
    kw.setdefault("tick_s", 0.2)
    kw.setdefault("backoff_s", (0.05, 0.05, 0.05))
    said = []
    ra = M.RunAll(S.Ctx(root=root or tmp_path / "run", repo=REPO, env_dir=tmp_path / "envs"), steps, saves=saves or tmp_path / "saves", search=kw.pop("search", [tmp_path / "content"]), commit=kw.pop("commit", "c" * 40),
                  say=said.append, **kw)
    ra.said = said
    return ra


def status(st):
    return {k: v["status"] for k, v in st["steps"].items()}


# ------------------------------------------------------------------------------------------------------------ the chain

def test_all_steps_finish_and_the_zip_holds_state_logs_and_results(tmp_path):
    ra = make(tmp_path, [ok_step("a"), ok_step("b")])
    st = ra.run()
    assert status(st) == {"a": "done", "b": "done"} and st["ended"] == "finished"
    z = Z.candidates([tmp_path / "saves"])[0]
    names = set(zipfile.ZipFile(z).namelist())
    assert {"state.json", "SUMMARY.md", "logs/a.log", "steps/a/r_result.json", "steps/b/r_result.json"} <= names
    assert "ALL TESTS FINISHED" in "\n".join(ra.said)


def test_one_broken_step_does_not_stop_the_others_and_says_what_to_do(tmp_path):
    ra = make(tmp_path, [step("bad", script("import nothing_like_this")), ok_step("b")])
    st = ra.run()
    assert status(st) == {"bad": "failed", "b": "done"}
    r = st["steps"]["bad"]
    assert r["cause"] == "code" and r["attempts"] == 1 and "ModuleNotFoundError" in r["reason"]
    assert "ModuleNotFoundError" in (tmp_path / "run" / "SUMMARY.md").read_text()


def test_network_errors_are_retried_with_waits_and_then_succeed(tmp_path):
    code = ("import sys, pathlib\nb = pathlib.Path(sys.argv[1]); n = b / 'tries'; k = int(n.read_text()) if n.exists() else 0; n.write_text(str(k + 1))\n"
            "if k < 2: raise ConnectionError('Max retries exceeded with url')\n(b / 'r_result.json').write_text('{\"status\": \"ok\"}')")
    st = make(tmp_path, [step("net", script(code))]).run()
    assert st["steps"]["net"]["status"] == "done" and st["steps"]["net"]["attempts"] == 3


def test_the_same_failure_without_progress_stops_but_progress_resets_the_count(tmp_path):
    st = make(tmp_path, [step("x", script("raise RuntimeError('odd')"))]).run()
    assert st["steps"]["x"]["status"] == "failed" and st["steps"]["x"]["attempts"] == 2
    crash = COUNTER.replace('print("did", i, flush=True)', 'os._exit(3) if i % 2 else None')      # dies after every second saved item, but always gets further
    st = make(tmp_path / "2", [step("y", script(crash, 9, 0))]).run()
    assert st["steps"]["y"]["status"] == "done" and st["steps"]["y"]["attempts"] == 5


def test_a_result_reason_is_diagnosed_even_when_the_process_ends_normally(tmp_path):
    code = "import sys, pathlib; pathlib.Path(sys.argv[1], 'r_result.json').write_text('{\"status\": \"error\", \"reason\": \"OutOfMemoryError: CUDA out of memory\"}'); sys.exit(1)"
    st = make(tmp_path, [step("x", script(code))]).run()
    assert st["steps"]["x"]["cause"] == "gpu_oom" and st["steps"]["x"]["attempts"] == 2


def test_a_finished_looking_file_next_to_a_crash_is_not_trusted(tmp_path):
    code = "import os, sys, pathlib; pathlib.Path(sys.argv[1], 'r_result.json').write_text('{\"status\": \"ok\"}'); os.abort()"
    assert make(tmp_path, [step("x", script(code))]).run()["steps"]["x"]["status"] == "failed"


def test_a_part_that_did_not_run_is_shown_and_can_be_retried(tmp_path):
    flag = tmp_path / "works"
    s = [step("x", script("print('hi')"), judge=lambda c, b, k, code: S.Verdict(S.DONE) if flag.exists() else S.Verdict(S.GAPS, "vllm: ImportError: nope"))]
    st = make(tmp_path, s).run()
    assert st["steps"]["x"]["status"] == "done_with_gaps" and "nope" in st["steps"]["x"]["reason"]
    flag.write_text("")
    assert make(tmp_path, s).run()["steps"]["x"]["status"] == "done_with_gaps"          # finished steps are left alone
    assert make(tmp_path, s, retry_partial=True).run()["steps"]["x"]["status"] == "done"


def test_a_step_whose_input_is_missing_waits_and_runs_next_time(tmp_path):
    need = tmp_path / "input"
    s = [ok_step("x", needs=lambda ctx: None if need.exists() else "the data is not there")]
    st = make(tmp_path, s).run()
    assert st["steps"]["x"]["status"] == "waiting" and "the data is not there" in st["steps"]["x"]["reason"]
    need.write_text("")
    assert make(tmp_path, s).run()["steps"]["x"]["status"] == "done"


# ------------------------------------------------------------------------------------------------------------ checks before spending

def test_checks_run_first_and_a_failed_check_leaves_only_that_step_out(tmp_path):
    order = tmp_path / "order"
    def ph(sid, bad=False):
        return lambda ctx, base, check: [S.Phase("run", [sys.executable, "-c", f"open({str(order)!r}, 'a').write('{'check ' if check else 'run '}{sid},')\n" + ("import missing_thing" if bad and check else "")])]
    j = lambda c, b, check, code: S.Verdict(S.DONE if code == 0 else S.FAILED)           # noqa: E731
    steps = [step("a", ph("a"), judge=j, check_min=1), step("b", ph("b", True), judge=j, check_min=1), step("c", ph("c"), judge=j)]
    ra = make(tmp_path, steps)
    st = ra.run()
    assert order.read_text() == "check a,check b,run a,run c,"
    assert status(st) == {"a": "done", "b": "blocked", "c": "done"}
    assert "FAIL b" in "\n".join(ra.said) and not (tmp_path / "run" / "checks" / "a").exists()


def test_only_checks_that_had_a_problem_are_repeated_with_new_code(tmp_path):
    """Switching to a fix in the middle of a paid run must not cost all the small checks again."""
    n = tmp_path / "n"
    ph = lambda sid, rc=0: (lambda ctx, base, check: [S.Phase("run", [sys.executable, "-c", f"import sys; open({str(n)!r}, 'a').write('{sid}'); sys.exit({rc})"])])     # noqa: E731
    judge = lambda c, b, k, code: S.Verdict(S.DONE if code == 0 else S.FAILED)     # noqa: E731
    s = [step("a", ph("a"), judge=judge, check_min=1), step("b", ph("b", 3), judge=judge, check_min=1), step("c", ph("c"), judge=lambda c, b, k, code: S.Verdict(S.GAPS, "no vllm"), check_min=1)]

    def session(**kw):
        n.write_text("")
        ra = make(tmp_path, s, **kw)
        ra.load(); ra.ctx.root.mkdir(parents=True, exist_ok=True); ra.machine_checks(); ra.write_state(); ra.checks(); ra.write_state()
        return "".join(sorted(set(n.read_text())))
    assert session() == "abc"
    assert session() == "b"                                  # the same code: the known gap is not worth another try, the failed one is
    assert session(commit="d" * 40) == "bc"
    assert session(commit="d" * 40) == "b"
    assert session(commit="d" * 40, gpu=lambda: "Tesla T4") == "abc"


def test_new_code_runs_a_step_with_a_missing_part_again_and_leaves_finished_steps_alone(tmp_path):
    ran, flag = tmp_path / "ran", tmp_path / "works"
    s = [step(i, script(f"open({str(ran)!r}, 'a').write('{i}')"), judge=j) for i, j in (
        ("x", lambda c, b, k, code: S.Verdict(S.DONE)), ("y", lambda c, b, k, code: S.Verdict(S.DONE) if flag.exists() else S.Verdict(S.GAPS, "vllm: no")))]
    assert status(make(tmp_path, s).run()) == {"x": "done", "y": "done_with_gaps"}
    flag.write_text(""); ran.write_text("")
    st = make(tmp_path, s, commit="d" * 40).run()
    assert status(st) == {"x": "done", "y": "done"} and ran.read_text() == "y"


def test_a_result_of_a_test_that_had_a_defect_is_kept_aside_and_the_step_runs_again_once(tmp_path):
    ran = tmp_path / "ran"
    code = script(f"import sys, pathlib; b = pathlib.Path(sys.argv[1]); open({str(ran)!r}, 'a').write('x'); (b / 'r_result.json').write_text('{{\"status\": \"ok\"}}'); (b / 'adapter.safetensors').write_text('w')")
    one, two = step("a", code, headline=lambda c, b: "OLD"), step("a", code, headline=lambda c, b: "NEW", revision=2, revision_why="it used the wrong data")
    st = make(tmp_path, [one, ok_step("b")]).run()
    del st["steps"]["a"]["revision"]                                                        # a state written before revisions existed
    (tmp_path / "run/state.json").write_text(json.dumps(st))
    assert make(tmp_path, [one, ok_step("b")]).run()["steps"]["a"]["headline"] == "OLD" and ran.read_text() == "x"
    st = make(tmp_path, [two, ok_step("b")], commit="d" * 40).run()
    a, old = st["steps"]["a"], tmp_path / "run/steps/a.rev1"
    assert status(st) == {"a": "done", "b": "done"} and a["headline"] == "NEW" and [r["headline"] for r in a["replaces"]] == ["OLD"] and ran.read_text() == "xx"
    assert (old / "r_result.json").is_file() and "wrong data" in (old / "NOT_VALID.txt").read_text() and "wrong data" in (tmp_path / "run/SUMMARY.md").read_text()
    names = {p.relative_to(tmp_path / "run").as_posix() for p in Z.select(tmp_path / "run", {"a", "b"})}
    assert {"steps/a.rev1/r_result.json", "steps/a.rev1/NOT_VALID.txt", "steps/a/r_result.json"} <= names and "steps/a.rev1/adapter.safetensors" not in names
    assert make(tmp_path, [two, ok_step("b")], commit="d" * 40).run()["steps"]["a"]["headline"] == "NEW" and ran.read_text() == "xx"      # not a third time


def test_a_fresh_run_of_a_revised_step_is_not_repeated_after_a_pause(tmp_path):
    s = [ok_step("a", revision=2, revision_why="x")]
    assert status(make(tmp_path, s).run()) == {"a": "done"}
    st = make(tmp_path, s).run()
    assert "replaces" not in st["steps"]["a"] and not (tmp_path / "run/steps/a.rev1").exists()


# ------------------------------------------------------------------------------------------------------------ alarms stop everything, and outputs are read first

ALARM = "ALARM [gsm8k/base/two_scorers] two independent scorers disagree on 93 of 300 answers"


def test_an_alarm_stops_the_whole_run_and_only_a_written_reason_gets_past_it(tmp_path):
    ran = tmp_path / "ran"
    code = (f"import json, os, sys, pathlib; open({str(ran)!r}, 'a').write('a'); ok = 'gsm8k/base/two_scorers' in json.loads(os.environ.get('INFINITUNE_ACCEPT_ALARMS', '{{}}'))\n"
            f"pathlib.Path(sys.argv[1], 'r_result.json').write_text(json.dumps({{'status': 'ok'}} if ok else {{'status': 'alarm', 'reason': {ALARM!r}}}))")
    s = [step("a", script(code), headline=lambda c, b: "+48 points"), step("b", script(f"open({str(ran)!r}, 'a').write('b')"), judge=lambda c, b, k, code: S.Verdict(S.DONE))]
    ra = make(tmp_path, s)
    st = ra.run()
    assert status(st) == {"a": "alarm", "b": "pending"} and ran.read_text() == "a"                 # not retried, and the next step was not started
    assert st["ended"].startswith("STOPPED") and "two independent scorers" in st["ended"] and 'ACCEPTED_ALARMS = {"gsm8k/base/two_scorers"' in st["ended"] and "headline" not in st["steps"]["a"]
    with pytest.raises(M.RunAllStop, match="reason"):
        make(tmp_path, s, accepted_alarms={"gsm8k/base/two_scorers": " "})
    st = make(tmp_path, s, accepted_alarms={"gsm8k/base/two_scorers": "read all 93"}).run()
    assert status(st) == {"a": "done", "b": "done"} and "read all 93" in (tmp_path / "run/SUMMARY.md").read_text()


def test_an_alarm_in_one_part_or_in_a_crash_log_is_found_too(tmp_path):
    part = step("a", script("pass"), judge=lambda c, b, k, code: S.Verdict(S.GAPS, f"gsm8k-qwen1.5b: before training: MeasurementStop: {ALARM}"))
    assert status(make(tmp_path / "1", [part, ok_step("b")]).run()) == {"a": "alarm", "b": "pending"}
    crash = step("a", script(f"raise RuntimeError({ALARM!r})"))
    assert status(make(tmp_path / "2", [crash, ok_step("b")]).run()) == {"a": "alarm", "b": "pending"}
    check = step("a", script(f"raise RuntimeError({ALARM!r})"), check_min=1)
    ra = make(tmp_path / "3", [ok_step("b"), check])
    assert status(ra.run()) == {"b": "pending", "a": "alarm"}                                     # an alarm in a small check stops before any long run


def test_long_runs_wait_until_the_outputs_were_read(tmp_path):
    ran = tmp_path / "ran"
    def ph(ctx, base, check):
        body = f"open({str(ran)!r}, 'a').write({'c' if check else 'R'!r}); import pathlib, sys; p = pathlib.Path(sys.argv[1]) / 'bench' / 'x_quick'; p.mkdir(parents=True, exist_ok=True); (p / 'SAMPLES.md').write_text('the model wrote: 52'); (pathlib.Path(sys.argv[1]) / 'r_result.json').write_text('{{\"status\": \"ok\"}}')"
        return [S.Phase("run", [sys.executable, "-c", body.replace("{{", "{").replace("}}", "}"), str(base)])]
    s = [step("a", ph, check_min=1)]
    st = make(tmp_path, s).run()
    page = (tmp_path / "run/READ_ME_FIRST.md").read_text()
    code = re.search(r'SAMPLES_READ = "(\w{6})"', page).group(1)
    assert ran.read_text() == "c" and status(st) == {"a": "pending"} and code in st["ended"] and "the model wrote: 52" in page
    assert {"READ_ME_FIRST.md", "samples/a__x_quick.md"} <= {p.relative_to(tmp_path / "run").as_posix() for p in Z.select(tmp_path / "run", set())}
    assert make(tmp_path, s, samples_read="000000").run()["steps"]["a"]["status"] == "pending" and ran.read_text() == "c"      # a wrong code is no reading, and the check is not repeated
    assert make(tmp_path, s, samples_read=code).run()["steps"]["a"]["status"] == "done" and ran.read_text() == "cR"
    assert make(tmp_path, s).run()["ended"] == "finished"


def test_without_the_stop_for_reading_the_run_goes_on_and_says_that_nobody_read_the_outputs(tmp_path):
    def ph(ctx, base, check):
        body = "import pathlib, sys; b = pathlib.Path(sys.argv[1]); p = b / 'bench' / 'x_quick'; p.mkdir(parents=True, exist_ok=True); (p / 'SAMPLES.md').write_text('the model wrote: 52'); (b / 'r_result.json').write_text('{\"status\": \"ok\"}')"
        return [S.Phase("run", [sys.executable, "-c", body, str(base)])]
    ra = make(tmp_path, [step("a", ph, check_min=1), ok_step("b")], stop_to_read=False)
    st = ra.run()
    text = (tmp_path / "run/SUMMARY.md").read_text()
    assert status(st) == {"a": "done", "b": "done"} and st["ended"] == "finished" and "the model wrote: 52" in "\n".join(ra.said)
    assert "nobody read these outputs" in text and "a__x_quick.md" in text and (tmp_path / "run/samples/a__x_quick.md").is_file()


@pytest.mark.parametrize("ended,answers,gone", [("finished", [True], 1), ("STOPPED: an alarm went off in a", [True], 1), ("finished", [False, False, True], 1), ("finished", [False] * 11, 0),
                                                ("PAUSED. Press Run all", [True], 0), ("STOPPED by a bug in the run-all code", [True], 0)])
def test_the_gpu_is_given_back_only_when_the_last_file_has_arrived(tmp_path, monkeypatch, ended, answers, gone):
    import types
    calls, answers = [], list(answers)
    colab = types.ModuleType("google.colab"); colab.runtime = types.SimpleNamespace(unassign=lambda: calls.append(1))
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google")); monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)

    def run(self):
        self.confirmed = time.time() - 60                                    # an earlier file arrived; that alone is not enough
        self.final_sent = answers.pop(0)
        return {"ended": ended}

    def save(self, **kw):
        if answers.pop(0):
            self.confirmed = time.time() + 1
    monkeypatch.setattr(M.RunAll, "run", run); monkeypatch.setattr(M.RunAll, "save", save)
    M.start(str(REPO), root=tmp_path / "run", saves=tmp_path / "saves", search=[], disconnect_when_done=True)
    assert len(calls) == gone


def test_a_finished_result_of_older_code_is_checked_again_and_loses_its_headline(tmp_path):
    assert make(tmp_path, [ok_step("a", headline=lambda c, b: "+48 points"), ok_step("b")]).run()["steps"]["a"]["headline"] == "+48 points"
    st = make(tmp_path, [ok_step("a", recheck=lambda c, b: [f"gsm8k-qwen1.5b: {ALARM}"]), ok_step("b"), ok_step("c")]).run()
    text = (tmp_path / "run/SUMMARY.md").read_text()
    assert status(st) == {"a": "done", "b": "done", "c": "done"} and "+48" not in text and "NOT VALID" in text and "two independent scorers" in text


def test_a_step_is_rehearsed_again_when_the_code_changed_after_it_ran(tmp_path):
    n = tmp_path / "n"
    s = [step("a", lambda c, b, check: [S.Phase("run", [sys.executable, "-c", f"open({str(n)!r}, 'a').write({'c' if check else 'R'!r})"])], check_min=1,
              judge=lambda c, b, check, code: S.Verdict(S.GAPS, "no vllm", False, True))]
    make(tmp_path, s).run()
    make(tmp_path, s, commit="d" * 40).run()
    assert n.read_text() == "cRcR"


# ------------------------------------------------------------------------------------------------------------ pause and resume

def _interrupt_when(cond, timeout=30):
    signal.signal(signal.SIGINT, signal.default_int_handler)               # a test run started in the background inherits "ignore"
    def go():
        end = time.time() + timeout
        while not cond() and time.time() < end:
            time.sleep(0.02)
        os.kill(os.getpid(), signal.SIGINT)
    threading.Thread(target=go, daemon=True).start()


def test_pause_and_resume_on_the_same_machine(tmp_path):
    s = [step("a", script(COUNTER, 12, 0.1)), ok_step("b")]
    f = tmp_path / "run/steps/a/cycles.jsonl"
    _interrupt_when(lambda: f.exists() and len(f.read_text().splitlines()) >= 3)
    ra = make(tmp_path, s)
    st = ra.run()
    assert st["ended"].startswith("PAUSED") and status(st) == {"a": "pending", "b": "pending"}
    assert P.marked_pids(st["run_id"]) == []
    st = make(tmp_path, s).run()
    assert status(st) == {"a": "done", "b": "done"}
    assert json.loads((tmp_path / "run/steps/a/r_result.json").read_text())["rows"] == list(range(12))
    assert "resuming at 0" not in (tmp_path / "run/logs/a.log").read_text().split("=====")[-1]


def test_resume_on_a_new_machine_from_the_zip_in_the_download_folder(tmp_path):
    s = [ok_step("first"), step("a", script(COUNTER, 12, 0.1))]
    f = tmp_path / "run/steps/a/cycles.jsonl"
    _interrupt_when(lambda: f.exists() and len(f.read_text().splitlines()) >= 4)
    make(tmp_path, s).run()
    # the machine is gone; the browser renamed the file
    z = Z.candidates([tmp_path / "saves"])[0]
    (tmp_path / "content").mkdir()
    z.rename(tmp_path / "content" / (z.stem + " (1).zip"))
    import shutil
    shutil.rmtree(tmp_path / "run"); shutil.rmtree(tmp_path / "saves")
    ra = make(tmp_path, s)
    st = ra.run()
    assert status(st) == {"first": "done", "a": "done"} and "first: already DONE, skipped" in "\n".join(ra.said)
    assert json.loads((tmp_path / "run/steps/a/r_result.json").read_text())["rows"] == list(range(12))
    assert "resuming at 0" not in (tmp_path / "run/logs/a.log").read_text().split("=====")[-1]


def test_a_dead_notebook_leaves_a_run_that_continues_and_its_leftovers_are_stopped(tmp_path):
    ra = make(tmp_path, [step("a", script(COUNTER, 5, 0.01))])
    ra.load(); ra.ctx.root.mkdir(parents=True); ra.st["gpu"] = "L4"
    ra.rec("a").update(status="running", gpus=["L4"]); ra.write_state()
    left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], env={**os.environ, P.MARK: ra.st["run_id"]}, start_new_session=True)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], env={**os.environ, P.MARK: "someone-else"}, start_new_session=True)
    try:
        time.sleep(0.3)
        assert make(tmp_path, ra.steps).run()["steps"]["a"]["status"] == "done"
        assert left.wait(timeout=5) == -signal.SIGTERM and other.poll() is None
    finally:
        other.kill()


def test_a_damaged_newest_zip_falls_back_to_the_one_before_it(tmp_path):
    s = [ok_step("a"), ok_step("b")]
    ra = make(tmp_path, s)
    ra.run()
    good = Z.candidates([tmp_path / "saves"])[0]
    c = tmp_path / "content"; c.mkdir()
    data = good.read_bytes()
    (c / good.name).write_bytes(data)
    man = Z.manifest_of(good)
    # newer, readable list, but one member's bytes are broken
    newer = c / "infinitune_progress_newer.zip"
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(newer, "w", zipfile.ZIP_STORED) as dst:
        for n in src.namelist():
            dst.writestr(n, json.dumps({**man, "created": man["created"] + 60}) if n == Z.MANIFEST else src.read(n))
    raw = bytearray(newer.read_bytes()); i = raw.find(b"===== 2"); raw[i + 2] ^= 0xFF; newer.write_bytes(bytes(raw))
    (c / "infinitune_progress_cut.zip").write_bytes(data[: len(data) // 2])
    import shutil
    shutil.rmtree(tmp_path / "run"); shutil.rmtree(tmp_path / "saves")
    ra = make(tmp_path, s)
    st = ra.run()
    said = "\n".join(ra.said)
    assert status(st) == {"a": "done", "b": "done"} and "trying the one before it" in said and f"continuing from {good.name}" in said


def test_continue_old_run_without_a_zip_stops_before_anything_starts(tmp_path):
    with pytest.raises(M.RunAllStop, match="no usable infinitune_progress"):
        make(tmp_path, [ok_step("a")], must_resume=True).run()
    assert not (tmp_path / "run").exists()


def test_another_gpu_stops_before_spending_only_when_a_step_is_half_done(tmp_path):
    s = [ok_step("a"), step("b", script(COUNTER, 50, 0.1))]
    f = tmp_path / "run/steps/b/cycles.jsonl"
    _interrupt_when(f.exists)
    make(tmp_path, s).run()
    with pytest.raises(M.RunAllStop, match="Choose a L4 runtime"):
        make(tmp_path, s, gpu=lambda: "T4").run()
    s[1] = step("b", script(COUNTER, 3, 0))
    st = make(tmp_path, s, gpu=lambda: "T4", allow_gpu_change=True).run()
    assert st["steps"]["b"]["status"] == "done" and any("more than one GPU" in w for w in st["steps"]["b"]["warnings"])


def test_no_gpu_and_a_gpu_that_disappears(tmp_path):
    with pytest.raises(M.RunAllStop, match="no GPU"):
        make(tmp_path, [ok_step("a")], gpu=lambda: None).run()
    names = iter(["L4"])
    st = make(tmp_path, [step("a", script("raise RuntimeError('No CUDA GPUs are available')")), ok_step("b")], gpu=lambda: next(names, None)).run()
    assert st["ended"].startswith("STOPPED: the GPU disappeared") and status(st) == {"a": "pending", "b": "pending"}


def test_session_time_limit_pauses_and_a_live_step_is_not_started_too_late(tmp_path):
    s = [step("a", script(COUNTER, 100, 0.1))]
    st = make(tmp_path, s, session_h=1.5 / 3600).run()
    assert st["ended"].startswith("PAUSED: the session time") and st["steps"]["a"]["status"] == "pending"
    st = make(tmp_path / "2", [ok_step("live", resumable=False)], session_h=0.05).run()
    assert st["steps"]["live"]["status"] == "waiting"


def test_a_step_hidden_by_only_keeps_its_progress(tmp_path):
    a, b = ok_step("a"), ok_step("b")
    make(tmp_path, [a]).run()
    st = make(tmp_path, [b]).run()
    assert status(st) == {"a": "done", "b": "done"}


# ------------------------------------------------------------------------------------------------------------ processes

def test_hang_is_found_without_waiting_for_the_long_limit_and_grandchildren_are_stopped(tmp_path):
    code = "import subprocess, sys, time\np = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], start_new_session=True)\nprint('child', p.pid, flush=True)\ntime.sleep(600)"
    r = P.run_process([sys.executable, "-c", code], run_id="hang-test", log_path=tmp_path / "l", timeout_s=60, stall_s=60, hang_quiet_s=1.0, tick_s=0.2, echo=lambda s: None,
                      watch=P.HangWatch("hang-test", 1.0, util=lambda: 0.0))
    assert r.why == "hang" and r.seconds < 20
    pid = int(re.search(r"child (\d+)", r.tail).group(1))
    stat = Path(f"/proc/{pid}/stat")

    def gone() -> bool:
        try:
            return stat.read_text().rsplit(")", 1)[1].split()[0] in ("Z", "X")
        except (FileNotFoundError, ProcessLookupError):
            return True
    end = time.time() + 10                                  # the kill signal is sent before run_process returns; a loaded machine can take a moment to act on it
    while not gone() and time.time() < end:
        time.sleep(0.05)
    assert gone()
    assert P.marked_pids("hang-test") == []


def test_quiet_but_busy_is_not_a_hang(tmp_path):
    busy = "import time\nt = time.time()\nwhile time.time() - t < 3: pass\nprint('end')"
    r = P.run_process([sys.executable, "-c", busy], run_id="busy", log_path=tmp_path / "l", timeout_s=60, stall_s=60, hang_quiet_s=0.8, tick_s=0.2, echo=lambda s: None, watch=P.HangWatch("busy", 0.8, util=lambda: 0.0))
    assert (r.why, r.code) == ("exit", 0)
    sleepy = "import time; time.sleep(3); print('end')"                     # the GPU works while the CPU waits
    r = P.run_process([sys.executable, "-c", sleepy], run_id="gpu", log_path=tmp_path / "l", timeout_s=60, stall_s=60, hang_quiet_s=0.8, tick_s=0.2, echo=lambda s: None, watch=P.HangWatch("gpu", 0.8, util=lambda: 90.0))
    assert (r.why, r.code) == ("exit", 0)


def test_time_limits_and_a_leftover_that_holds_the_output_open(tmp_path):
    kw = dict(log_path=tmp_path / "l", tick_s=0.2, echo=lambda s: None, hang_quiet_s=600)
    assert P.run_process([sys.executable, "-c", "import time\nwhile 1: print('x', flush=True); time.sleep(.1)"], run_id="t1", timeout_s=1, stall_s=60, **kw).why == "timeout"
    assert P.run_process([sys.executable, "-c", "import time; time.sleep(60)"], run_id="t2", timeout_s=60, stall_s=1, **kw).why == "stall"
    r = P.run_process([sys.executable, "-c", "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], start_new_session=True)\nprint('done')"], run_id="t3", timeout_s=60, stall_s=60, **kw)
    assert (r.why, r.code) == ("exit", 0) and r.seconds < 15 and P.marked_pids("t3") == []


def test_the_page_gets_few_progress_bar_lines_but_the_log_gets_all(tmp_path):
    out = []
    code = "for i in range(300): print(f' {i%100}%|###| {i}')\nfor i in range(200): print('line', i)"
    P.run_process([sys.executable, "-c", code], run_id="e", log_path=tmp_path / "l", timeout_s=60, stall_s=60, echo=out.append)
    assert len(out) < 80 and (tmp_path / "l").read_text().count("%|###| ") >= 300


# ------------------------------------------------------------------------------------------------------------ progress zip

def _tree(root):
    def w(rel, text="x"):
        p = root / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text); return p
    for n in (100, 200):
        w(f"steps/s/runs/r1/checkpoints/step_{n:06d}/trainer_state.pt"); w(f"steps/s/runs/r1/checkpoints/step_{n:06d}/adapter_model.safetensors")
    w("steps/s/runs/r1/checkpoints/.step_000300.part/trainer_state.pt"); w("steps/s/runs/r1/checkpoints/step_000400/adapter_model.safetensors")
    w("steps/s/runs/index.sqlite"); w("steps/s/raw/huge.json"); w("steps/s/bench/v/result.json"); w("steps/s/bench/v/gen_cache/tuned.jsonl")
    good = w("steps/s/gate_store/c/runs/v1/bundle/adapter_model.safetensors").parent
    w("steps/s/gate_store/c/runs/c7/bundle/adapter_model.safetensors")
    w("steps/s/gate_store/c/registry_v1.json", json.dumps({"versions": {"v1": {"adapter_path": str(good)}}}))
    w("steps/clean_stream/work/runs/seed_51/gate/checks.jsonl"); w("steps/clean_stream/work/runs/seed_51/gate/run_state.pt"); w("steps/clean_stream/work/runs/seed_51/gate/scores.npz")
    w("steps/clean_stream/work/data/streams/train_clean.jsonl"); w("steps/clean_stream/work/kafka/seed_51.failed_1/gate/run_state.pt"); w("state.json", "{}"); w("logs/s.log"); w("checks/s/junk")


def test_the_zip_holds_what_a_resume_needs_and_not_what_can_be_rebuilt(tmp_path):
    root = tmp_path / "run"
    _tree(root)
    names = [p.relative_to(root).as_posix() for p in Z.select(root, set())]
    assert names[0].endswith("gate/run_state.pt")
    assert "steps/s/runs/r1/checkpoints/step_000200/trainer_state.pt" in names and "steps/s/gate_store/c/runs/v1/bundle/adapter_model.safetensors" in names
    assert "steps/clean_stream/work/runs/seed_51/gate/scores.npz" in names
    for bad in ("step_000100", "step_000400", ".part", "sqlite", "raw/", "runs/c7", "failed_1", "checks/s"):
        assert not any(bad in n for n in names), bad
    done = [p.relative_to(root).as_posix() for p in Z.select(root, {"s", "clean_stream"})]
    assert not any(n.endswith((".pt", ".safetensors")) or "gen_cache" in n for n in done)
    assert "steps/s/bench/v/result.json" in done and "steps/clean_stream/work/data/streams/train_clean.jsonl" in done        # two later steps still read the stream
    assert not any("train_clean" in p.name for p in Z.select(root, {"s", *Z.STREAM_USERS}))


def test_zips_made_while_checkpoints_rotate_always_hold_a_whole_checkpoint(tmp_path):
    root, stop = tmp_path / "run", threading.Event()
    (root / "steps/s").mkdir(parents=True); (root / "state.json").write_text("{}")
    ck = root / "steps/s/checkpoints"

    def rotate():
        i, old = 0, []
        while not stop.is_set():
            i += 1
            part = ck / f".step_{i:06d}.part"
            part.mkdir(parents=True)
            for f in ("adapter_model.safetensors", "trainer_state.pt"):
                (part / f).write_text(str(i) * 2000)
            part.rename(ck / f"step_{i:06d}")
            import shutil
            old.append(ck / f"step_{i:06d}")
            if len(old) > 1:
                shutil.rmtree(old.pop(0))
            time.sleep(0.003)
    t = threading.Thread(target=rotate); t.start()
    try:
        while not list(ck.glob("step_*")):
            time.sleep(0.01)
        for _ in range(60):
            z = Z.make(root, tmp_path / "saves", set(), {"n_steps": 1})
            with zipfile.ZipFile(z) as zf:
                assert zf.testzip() is None
                parts = {n: zf.read(n) for n in zf.namelist() if "/checkpoints/" in n}
            assert len(parts) == 2 and len(set(parts.values())) == 1
    finally:
        stop.set(); t.join()
    assert len(list((tmp_path / "saves").glob("*.zip"))) <= 2


def test_a_checkpoint_that_every_look_misses_is_never_left_out_in_silence(tmp_path, monkeypatch):
    root = tmp_path / "run"
    ck = root / "steps/s/checkpoints"
    ck.mkdir(parents=True); (root / "state.json").write_text("{}")
    looks = []

    def always_gone(folder):                                   # listed, then replaced before its files could be
        looks.append(1)
        return [folder / f"step_{len(looks):06d}"]
    monkeypatch.setattr(Z, "_checkpoint_dirs", always_gone)
    with pytest.raises(RuntimeError, match="checkpoints kept changing"):
        Z.make(root, tmp_path / "saves", set(), {"n_steps": 1})
    assert not list((tmp_path / "saves").glob("*"))


def test_a_checkpoint_replaced_while_the_folder_is_listed_is_not_missed(tmp_path, monkeypatch):
    """The old one was deleted after the listing and the new one was not in it yet, so the listing shows nothing whole. That must mean 'look again', not 'there is no checkpoint'."""
    root = tmp_path / "run"
    ck = root / "steps/s/checkpoints"
    ck.mkdir(parents=True); (root / "state.json").write_text("{}")
    real, seen = Z._checkpoint_dirs, []

    def racing(folder):
        seen.append(1)
        found = real(folder)
        if len(seen) == 1:
            d = folder / "step_000002"
            d.mkdir()
            for f in ("adapter_model.safetensors", "trainer_state.pt"):
                (d / f).write_text("2")
        return found
    monkeypatch.setattr(Z, "_checkpoint_dirs", racing)
    with zipfile.ZipFile(Z.make(root, tmp_path / "saves", set(), {"n_steps": 1})) as zf:
        assert sum("/checkpoints/step_000002/" in n for n in zf.namelist()) == 2


def test_a_live_answer_cache_is_copied_consistently(tmp_path):
    import sqlite3
    root = tmp_path / "run"
    (root / "steps/g/lm_eval").mkdir(parents=True); (root / "state.json").write_text("{}")
    db = sqlite3.connect(root / "steps/g/lm_eval/answers_cache_rank0.db")
    db.execute("create table t (k text)"); db.executemany("insert into t values (?)", [(str(i),) for i in range(500)]); db.commit()
    db.execute("begin immediate"); db.execute("insert into t values ('open transaction')")
    z = Z.make(root, tmp_path / "saves", set(), {})
    out = tmp_path / "x.db"; out.write_bytes(zipfile.ZipFile(z).read("steps/g/lm_eval/answers_cache_rank0.db"))
    assert sqlite3.connect(out).execute("select count(*) from t").fetchone() == (500,)


def test_restore_refuses_outside_paths_and_another_folder(tmp_path):
    root = tmp_path / "run"
    z = tmp_path / "infinitune_progress_x.zip"
    def build(name, root_):
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr(name, "x"); zf.writestr(Z.MANIFEST, json.dumps({"kind": Z.KIND, "created": 1.0, "created_utc": "", "root": str(root_), "files": 1, "finished": []}))
    build("../evil", root)
    with pytest.raises(Z.Damaged, match="unexpected paths"):
        Z.restore(z, root)
    build("steps/a", "/somewhere/else")
    with pytest.raises(RuntimeError, match="same folder"):
        Z.restore(z, root)
    assert not root.exists() and not (tmp_path / "evil").exists()


# ------------------------------------------------------------------------------------------------------------ getting the file to the reader's computer

class FakePage:
    """The browser side of browser.py, enough to check the protocol: it keeps pieces by id and 'saves' only a complete file."""
    def __init__(self, forget_after=None, dead=False):
        self.store, self.saved, self.calls, self.forget_after, self.dead = {}, {}, 0, forget_after, dead

    def __call__(self, js, timeout_sec=None):
        assert timeout_sec
        self.calls += 1
        if self.dead:
            return None
        if self.forget_after and self.calls == self.forget_after:
            self.store = {}
        m = re.search(r"if \((true|false)\) w.__inf = \{\[(\".*?\")\]", js)
        if m:
            if m.group(1) == "true":
                self.store = {m.group(2): b""}
            if m.group(2) not in self.store:
                return -1
            self.store[m.group(2)] += base64.b64decode(json.loads(re.search(r"atob\((\".*?\")\)", js).group(1)))
            return len(self.store[m.group(2)])
        size, name = int(re.search(r"d.n !== (\d+)", js).group(1)), json.loads(re.search(r"a.download = (\".*?\");", js).group(1))
        data = next(iter(self.store.values()))
        if len(data) != size:
            return -1
        self.saved[name] = data
        return size


def test_the_browser_gets_the_exact_bytes_and_partial_transfers_are_not_success(tmp_path):
    f = tmp_path / "p.zip"
    f.write_bytes(os.urandom(2 * browser.CHUNK + 123))
    page = FakePage()
    assert browser.send(f, eval_js=page) and page.saved["p.zip"] == f.read_bytes()
    assert not browser.send(f, eval_js=FakePage(forget_after=2)) and not browser.send(f, eval_js=FakePage(dead=True))
    assert not browser.send(f)                                   # not in Colab


def test_no_browser_is_said_once_and_drive_gets_the_newest_two(tmp_path):
    ra = make(tmp_path, [ok_step("a"), ok_step("b"), ok_step("c")], send=lambda z: False, drive=tmp_path / "drive")
    ra.run()
    assert sum("the browser did not take" in s for s in ra.said) == 1 and 1 <= len(list((tmp_path / "drive").glob("*.zip"))) <= 2


def test_progress_is_saved_and_offered_during_a_long_step(tmp_path):
    sent = []
    ra = make(tmp_path, [step("a", script(COUNTER, 25, 0.1))], send=lambda z: sent.append(Z.manifest_of(z)) or True, save_every_s=0.4, download_every_s=0.8)
    ra.run()
    assert len(sent) >= 3 and sent[0]["finished"] == []


# ------------------------------------------------------------------------------------------------------------ diagnosis

@pytest.mark.parametrize("tail,code,cause,retry", [
    ("Traceback\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB", 1, "gpu_oom", D.ONCE),
    ("huggingface_hub.errors.LocalEntryNotFoundError: An error happened while trying to locate the file", 1, "network", D.BACKOFF),
    ("requests.exceptions.HTTPError: 429 Client Error: Too Many Requests for url", 1, "network", D.BACKOFF),
    ("requests.exceptions.HTTPError: 403 Client Error: Forbidden for url: https://huggingface.co/x", 1, "auth", D.NEVER),
    ("OSError: [Errno 28] No space left on device", 1, "disk_full", D.ONCE),
    ("RuntimeError: No CUDA GPUs are available", 1, "gpu_lost", D.STOP_RUN),
    ("TypeError: generate() got an unexpected keyword argument 'x'", 1, "code", D.NEVER),
    ("step 10 loss 2.1\nstep 20 loss 2.0", -9, "ram_oom", D.ONCE),
    ("step 10 loss 2.1", -11, "crash", D.ONCE),
    ("[kafka] FAILED: the Kafka broker did not answer within 120s", 4, "kafka", D.ONCE),
    # an old warning far above the real error must not decide
    ("WARNING retrying after ReadTimeout\n" + "ok\n" * 20 + "KeyError: 'label'", 1, "code", D.NEVER),
])
def test_diagnosis(tail, code, cause, retry):
    d = D.diagnose(code, "exit", tail)
    assert (d.cause, d.retry) == (cause, retry) and d.what and d.do


def test_signature_ignores_numbers():
    a, b = (D.diagnose(1, "exit", f"RuntimeError: odd thing at step {n} (0x7f{n})").signature for n in (12, 3456))
    assert a == b
