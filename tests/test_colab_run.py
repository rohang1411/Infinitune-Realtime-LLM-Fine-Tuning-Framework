"""Progress zips (what a resume needs, nothing more), restoring them safely, and running a command while autosaving."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

from infinitune.streaming import colab_run as C


def _work(tmp_path):
    w = tmp_path / "work"
    for rel, data in {
        "prereg.json": "{}", "stages/prepare.done": "{}", "data/prep_manifest.json": "{}", "data/streams/main_seed1.jsonl": "x\n" * 10,
        "calibration/gate/checks.jsonl": json.dumps({"step": 100}) + "\n", "calibration/run_meta.json": "{}",
        "runs/seed_1/gate/checks.jsonl": json.dumps({"step": 100}) + "\n" + json.dumps({"step": 200}) + "\n", "runs/seed_1/gate/scores/check_0000100.npz": "n",
        "runs/seed_1/run_state.pt": "state", "runs/seed_1/trainer_out/huge.bin": "BIG", "runs/seed_1/run_state.pt.tmp": "half",
        "kafka/seed_1.failed_20261201_000000/run_state.pt": "old", "kafka/seed_1.failed_20261201_000000/live/server.log": "log", "kafka/broker/data/x": "broker data",
        "probe/p1_2012/trainer_out/ckpt.bin": "BIG", "probe/PROBE_REPORT.md": "r", "results/RESULTS.md": "r",
    }.items():
        f = w / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(data)
    return w


def test_zip_has_what_a_resume_needs_and_not_the_heavy_or_scratch_files(tmp_path):
    w = _work(tmp_path)
    z, size, n = C.make_progress_zip(w, tmp_path / "out")
    names = zipfile.ZipFile(z).namelist()
    assert "runs/seed_1/run_state.pt" in names and "runs/seed_1/gate/checks.jsonl" in names and "data/streams/main_seed1.jsonl" in names and "prereg.json" in names
    assert not [x for x in names if "trainer_out" in x or x.endswith(".tmp") or "broker" in x]
    assert "kafka/seed_1.failed_20261201_000000/live/server.log" in names and "kafka/seed_1.failed_20261201_000000/run_state.pt" not in names
    assert names.index("runs/seed_1/run_state.pt") < names.index("runs/seed_1/gate/checks.jsonl")        # the state is read before the logs
    man = json.loads(zipfile.ZipFile(z).read(C.MANIFEST))
    assert man["run_progress_last_check_step"]["runs/seed_1"] == 200 and man["run_progress_last_check_step"]["calibration"] == 100 and n == man["files"]
    assert not list((tmp_path / "out").glob("*.part"))


def test_restore_round_trips_and_refuses_to_mix_with_existing_progress(tmp_path):
    w = _work(tmp_path)
    z, _, _ = C.make_progress_zip(w, tmp_path / "out")
    fresh = tmp_path / "fresh"
    C.restore_progress_zip(z, fresh, log=lambda *_: None)
    assert (fresh / "runs/seed_1/run_state.pt").read_text() == "state" and (fresh / "stages/prepare.done").is_file() and not (fresh / C.MANIFEST).exists()
    with pytest.raises(RuntimeError, match="already holds progress"):
        C.restore_progress_zip(z, fresh, log=lambda *_: None)


def test_restore_refuses_unexpected_paths_and_damaged_zips(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr(C.MANIFEST, json.dumps({"created_utc": "2026-01-01T00:00:00Z", "files": 1, "run_progress_last_check_step": {}}))
        zf.writestr("../evil.txt", "x")
    with pytest.raises(RuntimeError, match="unexpected paths"):
        C.restore_progress_zip(bad, tmp_path / "w1", log=lambda *_: None)
    assert not (tmp_path / "evil.txt").exists()
    garbage = tmp_path / "g.zip"
    garbage.write_bytes(b"not a zip")
    with pytest.raises(zipfile.BadZipFile):
        C.restore_progress_zip(garbage, tmp_path / "w2", log=lambda *_: None)


def test_the_newest_progress_zip_is_found_by_its_manifest_not_its_file_time(tmp_path):
    def mk(name, created):
        with zipfile.ZipFile(tmp_path / name, "w") as zf:
            zf.writestr(C.MANIFEST, json.dumps({"created_utc": created, "files": 0, "run_progress_last_check_step": {}}))
    mk("progress_a.zip", "2026-12-12T10:00:00Z")
    mk("progress_b.zip", "2026-12-12T12:00:00Z")
    mk("progress_c.zip", "2026-12-12T11:00:00Z")
    (tmp_path / "progress_junk.zip").write_bytes(b"junk")
    assert C.newest_progress_zip([tmp_path, tmp_path / "missing"]).name == "progress_b.zip"
    assert C.newest_progress_zip([tmp_path / "missing"]) is None


def test_a_command_runs_with_autosave_and_a_last_save_even_when_it_fails(tmp_path):
    w = _work(tmp_path)
    offered = []
    code = C.run_with_autosave([sys.executable, "-c", "import time\nfor i in range(6):\n print('line', i, flush=True); time.sleep(0.5)\nraise SystemExit(7)"], w,
                               log_file=tmp_path / "run.log", save_dir=tmp_path / "save", save_every_s=1.0, download_every_s=1.0, download=offered.append, echo=lambda s: None)
    assert code == 7
    assert "line 5" in (tmp_path / "run.log").read_text()
    assert (tmp_path / "save" / C.LATEST).is_file() and offered and all(p.name.startswith("progress_2") for p in offered)
    assert len(list((tmp_path / "save").glob("progress_2*.zip"))) == 1          # only the newest stamped copy is kept


def test_a_failing_download_is_reported_and_does_not_stop_the_run(tmp_path):
    w = _work(tmp_path)
    msgs = []

    def boom(p):
        raise OSError("browser said no")
    code = C.run_with_autosave([sys.executable, "-c", "print('ok')"], w, log_file=tmp_path / "r.log", save_dir=tmp_path / "s", save_every_s=100, download=boom, echo=msgs.append)
    assert code == 0 and any("WARNING" in m and "browser said no" in m for m in msgs)


def test_the_results_zip_leaves_out_the_heavy_rebuildable_files(tmp_path):
    w = _work(tmp_path)
    z, _, _ = C.make_progress_zip(w, tmp_path / "out", "gate_stream_results.zip", results_only=True)
    names = zipfile.ZipFile(z).namelist()
    assert "runs/seed_1/gate/checks.jsonl" in names and "data/prep_manifest.json" in names and "prereg.json" in names
    assert not [n for n in names if n.endswith("run_state.pt") or n.startswith("data/streams/")]


def test_defaults_offer_a_download_every_ten_minutes_and_the_notebook_says_the_same():
    import inspect, json
    from infinitune.streaming import colab_campaign as CC
    assert inspect.signature(C.run_with_autosave).parameters["download_every_s"].default == 600.0
    assert inspect.signature(CC.run_gate_stream).parameters["download_every_min"].default == 10.0
    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "infinitune_bench_colab.ipynb").read_text(encoding="utf-8"))
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "GATE_STREAM_DOWNLOAD_EVERY_MIN = 10 " in src and "every 10 minutes, and once more when the run ends" in src


def test_a_download_is_offered_at_the_end_even_if_no_interval_passed_and_when_interrupted(tmp_path):
    w = _work(tmp_path)
    offered = []
    C.run_with_autosave([sys.executable, "-c", "print('quick')"], w, log_file=tmp_path / "r.log", save_dir=tmp_path / "s", save_every_s=3600, download_every_s=3600,
                        download=offered.append, echo=lambda s: None)
    assert len(offered) == 1 and offered[0].is_file()                        # the end-of-run zip is offered although neither interval had passed
