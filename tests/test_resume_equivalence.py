"""The claim behind 'pause any time': a run that is killed (SIGKILL, no warning) at random moments, and moved to a new machine through the progress zip, ends with EXACTLY the result of a run
that was never touched: the same adapter weights, the same generated texts, the same scores, the same gate decisions. Tiny models on the CPU; what a GPU adds is said in docs/ImplementationPlan/10_Run_All.md."""
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from infinitune.runall import snapshot as Z

pytest.importorskip("peft")
pytest.importorskip("sacrebleu")
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="uses process groups the way Colab does")
REPO = Path(__file__).resolve().parents[1]


def _start(what, root, log):
    env = {**os.environ, "PYTHONPATH": str(REPO), "INFINITUNE_CHECKPOINT_EVERY_S": "0.5", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"}
    return subprocess.Popen([sys.executable, str(REPO / "tests/resume_driver.py"), what, str(root)], stdout=log.open("a"), stderr=subprocess.STDOUT, env=env, start_new_session=True)


def _run_with_kills(what, run, log, kills, rng, tmp_path):
    """Kill ``kills`` times, each time after some new progress and a random moment more. After every second kill the folder is deleted and brought back from its progress zip."""
    root = run / "steps" / "s"
    killed = moved = 0
    while True:
        before = Z.progress_mark(run, "s")
        p = _start(what, root, log)
        if killed < kills:
            while p.poll() is None and Z.progress_mark(run, "s") == before:
                time.sleep(0.02)
            time.sleep(rng.uniform(0, 1.5))
        else:
            p.wait(timeout=150)
        if p.poll() is not None:
            assert p.returncode == 0, log.read_text()[-3000:]
            return killed, moved
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        killed += 1
        if killed % 2 == 0:
            z = Z.make(run, tmp_path / "saves", set(), {"n_steps": 1})
            shutil.rmtree(run)
            assert Z.restore_newest([tmp_path / "saves"], run, print)["zip"] == str(z)
            moved += 1


def _go(what, tmp_path, kills, seed):
    run = tmp_path / "run"
    (run / "steps" / "s").mkdir(parents=True)
    (run / "state.json").write_text("{}")
    log = tmp_path / "log"
    ref = _start(what, run / "steps" / "s", log)
    assert ref.wait(timeout=150) == 0, log.read_text()[-3000:]
    shutil.move(run / "steps" / "s", tmp_path / "ref")                     # the comparison run uses the same absolute path, as on Colab
    (run / "steps" / "s").mkdir()
    killed, moved = _run_with_kills(what, run, log, kills, random.Random(seed), tmp_path)
    assert killed >= 2 and moved >= 1, log.read_text()[-3000:]
    return tmp_path / "ref", run / "steps" / "s", log.read_text()


def test_a_killed_and_moved_benchmark_run_equals_an_untouched_one(tmp_path):
    from safetensors.torch import load_file
    ref, got, log = _go("bench", tmp_path, kills=5, seed=1)
    a, b = (json.loads((r / "bench/e2e-lora-paper/result.json").read_text()) for r in (ref, got))
    assert a["status"] == b["status"] == "ok"
    wa, wb = (load_file(str(next(r.glob("runs/runs/*/checkpoints/final/adapter_model.safetensors")))) for r in (ref, got))
    assert wa.keys() == wb.keys() and all(wa[k].equal(wb[k]) for k in wa) and any(v.abs().sum() > 0 for v in wa.values())
    for side in ("tuned", "base"):
        assert a["evaluation"][side] == b["evaluation"][side]
    assert a["evaluation"].get("paired_comparison") == b["evaluation"].get("paired_comparison") and a.get("samples") == b.get("samples")
    assert len(list(got.glob("runs/runs/*"))) == 1                         # it continued the one run; it never started over
    ta, tb = a["steps"]["train"], b["steps"]["train"]
    assert ta["steps"] == tb["steps"] and ta["first_loss"] == tb["first_loss"] and ta["last_loss"] == tb["last_loss"]
    assert tb["train_seconds"] > 0.5 * ta["train_seconds"]                  # the time of the killed parts is counted too, so tokens per second stays honest
    assert not (got / "bench/e2e-lora-paper/gen_cache").exists()


def test_a_killed_and_moved_gate_study_equals_an_untouched_one(tmp_path):
    ref, got, _ = _go("gate", tmp_path, kills=4, seed=2)
    keep = ("cycle", "level", "promoted", "gate_promote", "delta", "candidate_score", "incumbent_score", "n", "train_rows_sha", "scores", "status", "incumbent")
    a, b = (json.loads((r / "bench/curve_test/gate_result.json").read_text()) for r in (ref, got))
    assert a["status"] == b["status"] == "ok" and a["v1"]["promoted"]
    ca, cb = ([{k: c.get(k) for k in keep} for c in sorted(r["cycles"], key=lambda c: c["cycle"])] for r in (a, b))
    assert ca == cb and len(ca) == 4
    assert a["summary"] == b["summary"] and a["margin_sweep"] == b["margin_sweep"]
    assert not (got / "bench/curve_test/cycles.superseded.jsonl").exists()
