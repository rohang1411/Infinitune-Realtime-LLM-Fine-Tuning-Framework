"""notebooks/infinitune_run_all_colab.ipynb: its cells are run here against a stand-in repository, so a typo or a wrong commit choice shows up before a GPU is paid for."""
import inspect
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from infinitune.runall import main as M, snapshot as Z, steps as S

REPO = Path(__file__).resolve().parents[1]
NB = REPO / "notebooks" / "infinitune_run_all_colab.ipynb"
CELLS = {c["id"]: "".join(c["source"]) for c in json.loads(NB.read_text(encoding="utf-8"))["cells"]}
linux = pytest.mark.skipif(sys.platform != "linux", reason="Colab is Linux")

STUB = '''
VERSION = {v!r}
CALLS = []
class RunAllStop(RuntimeError): pass
def start(repo, **kw):
    CALLS.append(dict(kw, repo=str(repo)))
    if kw["only"] == ["stop"]: raise RunAllStop("do this first")
    return {{"version": VERSION}}
'''


def git(repo, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def colab(tmp_path, monkeypatch):
    """A stand-in for a Colab machine: /content, a GitHub repository with two versions, nvidia-smi and pip."""
    origin, content, bindir = tmp_path / "origin", tmp_path / "content", tmp_path / "bin"
    pkg = origin / "infinitune" / "runall"
    for d in (pkg, content, bindir):
        d.mkdir(parents=True)
    git(origin, "init", "-q", "-b", "main")
    (origin / "infinitune" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    commits = []
    (origin / "infinitune" / "bench").mkdir()
    git(origin, "commit", "-q", "--allow-empty", "-m", "before the corrections of 2026-12-24")
    before = git(origin, "rev-parse", "HEAD")
    (origin / "infinitune" / "bench" / "guards.py").write_text("")
    for v in ("one", "second"):               # different lengths: Python re-uses compiled files of the same size and second
        (pkg / "main.py").write_text(STUB.format(v=v))
        git(origin, "add", "-A")
        git(origin, "commit", "-qm", v)
        commits.append(git(origin, "rev-parse", "HEAD"))
    smi = bindir / "nvidia-smi"
    smi.write_text("#!/bin/bash\necho \"$(cat %s)\"\n" % (tmp_path / "gpu"))
    smi.chmod(0o755)
    (tmp_path / "gpu").write_text("NVIDIA L4, 23034")
    pip = bindir / "fakepython"
    pip.write_text(f'#!/bin/bash\necho "$*" >> {tmp_path}/pip.log\n[ -e {tmp_path}/pipfail ] && {{ rm {tmp_path}/pipfail; echo "Read timed out"; exit 1; }}\nexit 0\n')
    pip.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{__import__('os').environ['PATH']}")
    monkeypatch.setattr("time.sleep", lambda s: None)
    saved_mods = {m: sys.modules[m] for m in list(sys.modules) if m == "infinitune" or m.startswith("infinitune.")}
    saved_path = list(sys.path)

    def run(**settings):
        ns = {}
        exec(CELLS["settings"], ns)
        assert set(settings) <= set(ns)
        ns.update(settings)
        setup = CELLS["setup"].replace('Path("/content")', f"Path({str(content)!r})").replace('"https://github.com/rohang1411/Infinitune-Realtime-LLM-Fine-Tuning-Framework.git"', repr(str(origin)))
        setup = setup.replace("[sys.executable,", f"[{str(pip)!r},")
        exec(compile(setup, "setup", "exec"), ns)
        exec(compile(CELLS["run"], "run", "exec"), ns)
        return ns

    yield type("Colab", (), dict(run=staticmethod(run), content=content, commits=commits, before=before, tmp=tmp_path, pips=staticmethod(lambda: sum(" install " in f" {x} " for x in (tmp_path / "pip.log").read_text().splitlines()))))
    for m in [m for m in sys.modules if m == "infinitune" or m.startswith("infinitune.")]:
        del sys.modules[m]
    sys.modules.update(saved_mods)
    sys.path[:] = saved_path


def progress_zip(folder, commit, created, name):
    with zipfile.ZipFile(folder / f"infinitune_progress_{name}.zip", "w") as z:
        z.writestr("RUN_ALL_MANIFEST.json", json.dumps({"created": created, "commit": commit}))


def test_the_page_is_a_valid_notebook_with_safe_defaults():
    nb = json.loads(NB.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["colab"]["gpuType"] == "L4" and all(not c.get("outputs") for c in nb["cells"])
    ns = {}
    exec(CELLS["settings"], ns)
    assert ns["SAVE_TO_DRIVE"] is False and ns["USE_LATEST_CODE"] is False and ns["ALLOW_GPU_CHANGE"] is False and ns["ONLY"] == ["gate_curve", "e2e_repro", "loadtest"] and ns["SKIP"] == [] and ns["REPO_BRANCH"] == "main" and ns["SAMPLES_READ"] == "" and ns["ACCEPTED_ALARMS"] == {}
    assert ns["CONTINUE_OLD_RUN"] is False and ns["STOP_TO_READ"] is False and ns["E2E_SEEDS"] == [42, 43, 44] and ns["DISCONNECT_WHEN_DONE"] is True          # one click is enough
    assert Z.PREFIX in CELLS["setup"] and Z.MANIFEST in CELLS["setup"]
    for s in S.all_steps():
        assert f'"{s.id}"' in CELLS["settings"]
    for text in (inspect.getsource(M), CELLS["intro"]):                         # every setting a message tells the reader to change exists
        for name in ("CONTINUE_OLD_RUN", "ALLOW_GPU_CHANGE", "USE_LATEST_CODE", "SAVE_TO_DRIVE", "SAMPLES_READ", "ACCEPTED_ALARMS", "E2E_SEEDS"):
            assert name not in text or name in ns


@linux
def test_a_first_run_installs_once_and_hands_everything_over(colab):
    (colab.tmp / "pipfail").touch()                                             # the first install attempt times out
    ns = colab.run()
    assert ns["STATE"] == {"version": "second"} and colab.pips() == 2
    call = ns["run_all"].CALLS[0]
    repo = call.pop("repo")
    names = set(inspect.signature(M.start).parameters) | set(inspect.signature(M.RunAll.__init__).parameters)
    assert set(call) <= names, "the notebook passes something the runner does not know"
    assert Path(repo) == colab.content / "infinitune_code" and call["root"] == colab.content / "infinitune_run" and call["drive"] is None
    assert call["env"]["HF_HOME"].endswith("hf_cache") and call["env"]["INFINITUNE_CHECKPOINT_EVERY_S"] == "240" and call["env"]["CUDA_VISIBLE_DEVICES"]
    assert call["only"] == ["gate_curve", "e2e_repro", "loadtest"] and call["e2e_seeds"] == [42, 43, 44] and call["stop_to_read"] is False and call["disconnect_when_done"] is True and call["accepted_alarms"] == {}
    ns = colab.run(SAMPLES_READ="abc123", ACCEPTED_ALARMS={"x/y": "read them"}, E2E_SEEDS=[42])
    assert ns["run_all"].CALLS[-1]["samples_read"] == "abc123" and ns["run_all"].CALLS[-1]["accepted_alarms"] == {"x/y": "read them"} and ns["run_all"].CALLS[-1]["e2e_seeds"] == [42]
    assert colab.pips() == 2                                                    # Run all again: nothing is installed twice


@linux
def test_a_continued_run_keeps_its_code_version(colab):
    old, new = colab.commits
    progress_zip(colab.content, new, 100.0, "20260101_000000_1of10")
    progress_zip(colab.content, old, 200.0, "20260102_000000_2of10")
    (colab.content / "infinitune_progress_20260103_000000_3of10.zip").write_bytes(b"PK half an upload")
    assert colab.run()["STATE"]["version"] == "one"                             # the newest readable zip decides
    assert colab.run(USE_LATEST_CODE=True)["STATE"]["version"] == "second"
    (colab.content / "infinitune_run").mkdir()
    (colab.content / "infinitune_run" / "state.json").write_text(json.dumps({"commit": new}))
    assert colab.run()["STATE"]["version"] == "second"                             # the run on this machine outranks any zip


@linux
def test_a_run_from_before_the_corrections_gets_the_newest_code_by_itself(colab, capsys):
    progress_zip(colab.content, colab.before, 1.0, "20261224_093732_9of10")
    assert colab.run()["STATE"]["version"] == "second" and "from before the corrections" in capsys.readouterr().out


@linux
def test_an_unknown_code_version_falls_back_to_the_newest_and_says_so(colab, capsys):
    progress_zip(colab.content, "d" * 40, 1.0, "20260101_000000_1of10")
    assert colab.run()["STATE"]["version"] == "second"
    assert "no longer on GitHub" in capsys.readouterr().out


@linux
def test_wrong_machines_stop_before_anything_is_installed(colab):
    (colab.tmp / "gpu").write_text("Tesla T4, 15360")
    with pytest.raises(Exception, match="ALLOW_SMALL_GPU") as e:
        colab.run()
    assert "STOPPED" in "".join(e.value._render_traceback_())                   # a sentence, not a stack trace
    assert not (colab.tmp / "pip.log").exists()
    assert colab.run(ALLOW_SMALL_GPU=True)["STATE"]
    (colab.tmp / "gpu").write_text("")
    with pytest.raises(Exception, match="no GPU"):
        colab.run()


@linux
def test_a_stop_from_the_runner_is_one_plain_message(colab, capsys):
    colab.run(ONLY=["stop"])
    assert "STOPPED: do this first" in capsys.readouterr().out
