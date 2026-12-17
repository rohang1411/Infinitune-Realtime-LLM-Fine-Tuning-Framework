"""What the notebook's gate-stream cell does, as a function that can be tested: resume from a progress zip, fetch the data, run the experiment CLI with
autosave, explain every exit code in plain words, and write the small results zip to send back.

Campaigns: ``gate-stream`` (preflight, speed probe, drift probe, calibration, pre-registration, three seeds in-process, analysis), ``gate-stream-kafka`` (arm C through a real broker; the speed
probe first, if it has not run on this machine) and ``gate-stream-analyze`` (re-run the analysis and the margin sweep from the saved scores: no GPU, a minute or two).
``gate-stream-v2`` is the confirmation run (new seeds, a moving "recent past" anchor; docs/ImplementationPlan/PREREG-gate-stream-v2.md). It runs alone, in its own work folder, and never
restores a progress zip of the first experiment.
``gate-stream-clean`` is the clean-stream test (no injected damage; frozen / yearly / continual / gated arms; seeds 51-53; docs/ImplementationPlan/PREREG-clean-stream.md) and
``gate-stream-clean-kafka`` runs its first seed once through a real broker with the continual arm publishing, for the propagation-latency test. Both use their own work folder and may be
listed together (clean first); neither is ever mixed with the other experiments.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from infinitune.streaming import colab_run as CR
from infinitune.streaming import fetch as FE

EXIT_TEXT: Dict[int, str] = {
    0: "finished",
    3: ("STOPPED BY THE DRIFT PROBE (the rule declared before the run). The data does not drift enough for this model, so a gate has nothing to protect. "
        "Nothing more was run. Send back gate_stream_results.zip: the probe numbers are the finding."),
    4: "The live Kafka run failed. The message above says which process failed and shows its log. Send back gate_stream_results.zip and the red text.",
    5: "The live Kafka run finished but one or more verification checks FAILED. That is a finding, not a crash: send back gate_stream_results.zip (LIVE_REPORT.md lists the checks).",
    6: ("STOPPED BY THE GPU-HOURS CEILING. The speed measured on this GPU predicts more than the hours that were approved (4 for the first experiment, 3 for the confirmation run). "
        "Nothing more was run. Send back the results zip (budget_estimate.json has the numbers) and wait for a go-ahead."),
    7: "STOPPED BY THE PREFLIGHT: a basic check on the real model failed (listed above). Send back the red text and gate_stream_results.zip; no long run was started.",
}


def _say(msg: str) -> None:
    print(msg, flush=True)


def ensure_java(run: Callable[[Sequence[str]], int]) -> None:
    if shutil.which("java") is not None:
        return
    _say("[kafka] installing a Java runtime (needed by the Kafka broker)...")
    if run(["bash", "-c", "DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openjdk-17-jre-headless"]) != 0 or shutil.which("java") is None:
        raise RuntimeError("could not install Java (apt-get failed). Send back the red text above.")


def run_gate_stream(campaigns: Sequence[str], *, seeds: Sequence[int], work: Path, saves: Path, results_dir: Path, repo_dir: Optional[str] = None,
                    save_every_min: float = 10.0, download_every_min: float = 10.0, search_zips: Sequence[str] = ("/content", "/kaggle/input"),
                    base_cmd: Optional[Sequence[str]] = None, runner: Callable[..., int] = CR.run_with_autosave,
                    download: Optional[Callable[[Path], None]] = CR.default_download, fetch: Callable[..., Dict[str, Any]] = FE.fetch_raw,
                    java: Callable[[Sequence[str]], int] = lambda cmd: subprocess.call(list(cmd)), extra_settings: Optional[Dict[str, Any]] = None,
                    approved_gpu_hours: float = 4.0) -> int:
    """Returns the exit code of the first campaign that did not finish (or 0)."""
    unknown = [c for c in campaigns if c not in ("gate-stream", "gate-stream-kafka", "gate-stream-analyze", "gate-stream-v2", "gate-stream-clean", "gate-stream-clean-kafka")]
    if unknown:
        raise ValueError(f"unknown gate-stream campaign(s) {unknown}; use 'gate-stream', 'gate-stream-kafka', 'gate-stream-analyze', 'gate-stream-v2', 'gate-stream-clean' and/or 'gate-stream-clean-kafka'")
    v2 = "gate-stream-v2" in campaigns
    if v2 and list(campaigns) != ["gate-stream-v2"]:
        raise ValueError("'gate-stream-v2' (the confirmation run) runs alone, in its own work folder: set CAMPAIGNS = [\"gate-stream-v2\"] and nothing else")
    clean = any(c.startswith("gate-stream-clean") for c in campaigns)
    if clean and not set(campaigns) <= {"gate-stream-clean", "gate-stream-clean-kafka"}:
        raise ValueError("the clean-stream test has its own work folder: use only 'gate-stream-clean' and/or 'gate-stream-clean-kafka' in CAMPAIGNS, nothing else")
    if "gate-stream-clean-kafka" in campaigns and "gate-stream-clean" in campaigns and list(campaigns).index("gate-stream-clean-kafka") < list(campaigns).index("gate-stream-clean"):
        raise ValueError("list 'gate-stream-clean' before 'gate-stream-clean-kafka': the Kafka run needs the finished clean-stream pre-registration")
    experiment = "clean" if clean else "v2" if v2 else "v1"
    work, saves = Path(work), Path(saves)
    saves.mkdir(parents=True, exist_ok=True)
    base = list(base_cmd or [sys.executable, "-m", "infinitune.streaming.experiment"])
    zip_in = CR.newest_progress_zip(list(search_zips), experiment=experiment)
    if zip_in is None and CR.newest_progress_zip(list(search_zips)) is not None:
        _say(f"[resume] progress zips of the OTHER experiment are in /content and are ignored (this campaign is the {'clean-stream test' if clean else 'confirmation run' if v2 else 'first experiment'})")
    if (work / "stages").is_dir() and any((work / "stages").iterdir()):
        _say(f"[resume] {work} already holds progress from this session; continuing it" + (f" (the zip {zip_in.name} in /content is not used)" if zip_in else ""))
    elif zip_in is not None:
        CR.restore_progress_zip(zip_in, work, log=_say)
    else:
        _say("[resume] no progress zip found in /content: starting from the beginning")
    work.mkdir(parents=True, exist_ok=True)
    if v2:
        if CR.experiment_of(work) != "v2" and (work / "stages").is_dir() and any((work / "stages").iterdir()):
            raise RuntimeError(f"{work} holds progress of the first experiment, not of the confirmation run; use a different work folder")
        (work / "EXPERIMENT.txt").write_text("v2\n", encoding="utf-8")
    if clean:
        if CR.experiment_of(work) != "clean" and (work / "stages").is_dir() and any((work / "stages").iterdir()):
            raise RuntimeError(f"{work} holds progress of another experiment, not of the clean-stream test; use a different work folder")
        (work / "EXPERIMENT.txt").write_text("clean\n", encoding="utf-8")
    settings = {"seeds": list(seeds), **({"design": "v2", "max_gpu_hours": 3.0} if v2 else {}), **({"design": "clean", "max_gpu_hours": 3.5} if clean else {}), **(extra_settings or {})}
    sj = work / "settings_notebook.json"
    sj.write_text(json.dumps(settings), encoding="utf-8")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "INFINITUNE_BUDGET_APPROVED_H": str(float(approved_gpu_hours))}
    if approved_gpu_hours > 4.0:
        _say(f"[budget] the requester approved up to {approved_gpu_hours} GPU hours for this campaign (the default ceiling is 4)")
    code = 0
    for camp in campaigns:
        common = ["--workdir", str(work), "--settings-json", str(sj)]
        if camp in ("gate-stream", "gate-stream-v2", "gate-stream-clean"):
            cmd = base + ["all"] + common
            if not (work / "stages" / "prepare.done").is_file():
                info = fetch(work / "raw", log=_say)
                cmd += ["--raw", info["path"]]
        elif camp == "gate-stream-analyze":
            if not (work / "prereg.json").is_file():
                raise RuntimeError("the analysis needs the in-process campaign to have finished first (no prereg.json in the work folder). "
                                   "Run 'gate-stream' first, or drop its progress zip into /content and run this again.")
            cmd = base + ["analyze"] + common
        else:
            if not (work / "prereg.json").is_file():
                raise RuntimeError("the Kafka run needs the in-process campaign to have finished first (no prereg.json in the work folder). "
                                   "Run 'gate-stream' first, or drop its progress zip into /content and run this again.")
            ensure_java(java)
            if (extra_settings or {}).get("speed") == "auto" and not (work / "speed" / "speed_profile.json").is_file():
                _say("\n===== speed probe (a few minutes: which speed settings are fastest on this machine) =====")
                code = runner(base + ["speed"] + common, work, log_file=work / "speed.log", save_dir=saves, save_every_s=save_every_min * 60, download_every_s=download_every_min * 60,
                              download=download, env=env, cwd=repo_dir)
                if code != 0:
                    _say(f"[speed] the speed probe failed (exit {code}); it only chooses speed settings, so the Kafka run continues with the pre-registered settings")
            cmd = base + ["kafka"] + common + ["--seed", str(seeds[0]), "--kafka-port", "9092"]
            if camp == "gate-stream-clean-kafka":
                cmd += ["--publisher", "A_no_gate"]               # the arm that promotes every candidate publishes: 20+ promotions in one run, for the propagation test
        _say(f"\n===== {camp}: {' '.join(cmd[len(base):][:1])} =====")
        t0 = time.time()
        code = runner(cmd, work, log_file=work / f"{camp}.log", save_dir=saves, save_every_s=save_every_min * 60, download_every_s=download_every_min * 60,
                      download=download, env=env, cwd=repo_dir)
        _say(f"\n===== {camp}: exit code {code} after {(time.time() - t0) / 60:.1f} min: {EXIT_TEXT.get(code, 'FAILED (see the red text above)')} =====")
        if code != 0:
            break
    z, size, n = CR.make_progress_zip(work, results_dir, "gate_stream_clean_results.zip" if clean else "gate_stream_v2_results.zip" if v2 else "gate_stream_results.zip", results_only=True)
    _say(f"\nresults zip for sending back: {z} ({size / 1e6:.1f} MB, {n} files)")
    if download is not None:
        try:
            download(z)
        except Exception as exc:     # reported, never hidden: the zip is in the Files panel either way
            _say(f"could not start the download automatically ({type(exc).__name__}: {exc}); right-click {z.name} in the Files panel and choose Download")
    for name in ("speed/SPEED_REPORT.md", "results/RESULTS.md", "results/margin_sweep.md", "kafka/seed_%d/LIVE_REPORT.md" % seeds[0], "kafka/seed_%d/propagation/report.md" % seeds[0]):
        f = work / name
        if f.is_file():
            _say("\n" + "=" * 100 + f"\n{name}\n" + "=" * 100 + "\n" + f.read_text(encoding="utf-8"))
    return code
