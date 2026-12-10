"""The studies ledger: gate-cycle and throughput result files are filed once, from a zip or a folder, with their original files kept."""

import json
import zipfile

from infinitune.bench import studies

GATE = {"kind": "gate_cycles", "status": "ok", "quick": False, "environment": {"gpu": {"name": "Tesla T4"}}, "provenance": {"code_sha": "abc1234"}, "wall_seconds": 1.0,
        "config": {"model": "distilgpt2", "rows_per_cycle": 1440, "n_eval": 500},
        "v1": {"promoted": True, "candidate_score": 0.8, "incumbent_score": 0.0},
        "summary": [{"level": "flip50", "damage": "50% of labels flipped", "cycles": 3, "promoted": 0, "refused": 3, "promote_rate": 0.0, "promote_rate_ci95": [0.0, 0.56],
                     "mean_candidate_accuracy": 0.4, "mean_incumbent_accuracy": 0.8, "mean_delta": -0.4, "min_delta": -0.5, "max_delta": -0.3, "failed_cycles": 0}]}
THR = {"kind": "throughput", "status": "ok", "environment": {"gpu": {"name": "Tesla T4"}}, "provenance": {"code_sha": "abc1234"}, "config": {"steps": 60, "rounds": 2},
       "cases": [{"preset": "e2e-gpt2-medium", "model": "gpt2-medium", "batch_size": 16, "grad_accum": 1, "precision": "fp16",
                  "summary": {"systems": {"infinitune": {"tokens_per_second": 2600.0, "peak_gpu_gb": 5.1}, "hf_trainer": {"tokens_per_second": 2400.0, "peak_gpu_gb": 6.0}},
                              "speed_ratio_infinitune_over_hf": 1.083, "peak_gpu_ratio_infinitune_over_hf": 0.85}},
                 {"preset": "gsm8k-qwen0.5b", "model": "Qwen/Qwen2.5-0.5B", "error": "OutOfMemoryError: boom"}]}


def test_results_are_filed_once_from_a_zip_and_a_folder_with_the_original_files_kept(tmp_path):
    src = tmp_path / "src"
    (src / "bench" / "gate_x").mkdir(parents=True)
    (src / "bench" / "thr_x").mkdir(parents=True)
    (src / "bench" / "gate_x" / "gate_result.json").write_text(json.dumps(GATE), encoding="utf-8")
    (src / "bench" / "gate_x" / "report.md").write_text("gate report", encoding="utf-8")
    (src / "bench" / "gate_x" / "cycles.jsonl").write_text("{}\n", encoding="utf-8")
    (src / "bench" / "thr_x" / "throughput_result.json").write_text(json.dumps(THR), encoding="utf-8")
    (src / "bench" / "other").mkdir()
    (src / "bench" / "other" / "result.json").write_text(json.dumps({"preset": "imdb-distilgpt2"}), encoding="utf-8")       # a benchmark result is not a study
    z = tmp_path / "r.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for f in src.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(src).as_posix())
    sd = tmp_path / "studies"
    first = studies.ingest_studies(z, sd, "session", ["t"])
    assert len(first["added"]) == 2 and first["skipped_duplicates"] == []
    again = studies.ingest_studies(src, sd, "session", ["t"])                                    # same files from a folder: nothing new
    assert again["added"] == [] and sorted(again["skipped_duplicates"]) == sorted(first["added"])
    kinds = {e["kind"]: e for e in studies.load(sd)}
    assert set(kinds) == {"gate_cycles", "throughput"}
    g = kinds["gate_cycles"]
    assert (sd / g["entry_id"] / "gate_result.json").read_bytes() == json.dumps(GATE).encode() and (sd / g["entry_id"] / "report.md").read_text(encoding="utf-8") == "gate report"
    md = studies.render_studies_md(sd)
    assert "50% of labels flipped" in md and "Tesla T4" in md and "1.08" in md and "FAILED" in md and "OutOfMemoryError" in md       # a failed case is shown, not dropped


def test_an_empty_ledger_renders_without_inventing_rows(tmp_path):
    assert "No study results yet" in studies.render_studies_md(tmp_path / "none")


def test_naming_a_study_in_the_campaign_command_runs_it_instead_of_failing_as_an_unknown_campaign(tmp_path, monkeypatch):
    """An older copy of the Colab notebook runs `bench campaign gate`; that must start the gate study, not print 'unknown campaign'."""
    from typer.testing import CliRunner
    from infinitune import cli
    from infinitune.bench import gate_cycles, throughput
    seen = {}

    def fake_gate(root, **kw):
        seen["gate"] = kw
        return {"status": "ok", "name": "gate_x"}

    def fake_thr(root, **kw):
        seen["throughput"] = kw
        return {"status": "incomplete", "name": "thr_x"}
    monkeypatch.setattr(gate_cycles, "run_gate_cycles", fake_gate)
    monkeypatch.setattr(throughput, "run_throughput", fake_thr)
    r = CliRunner().invoke(cli.app, ["bench", "campaign", "gate,throughput", "--root", str(tmp_path), "--quick", "--budget-minutes", "5"])
    assert "gate" in seen and seen["gate"]["quick"] is True and seen["gate"]["budget_minutes"] == 5.0 and "throughput" in seen
    assert "unknown campaign" not in r.output and r.exit_code == 0                       # "incomplete" (stopped by the time budget, resumable) is not a failure
    bad = CliRunner().invoke(cli.app, ["bench", "campaign", "nonsense", "--root", str(tmp_path)])
    assert bad.exit_code == 1 and "unknown campaign" in bad.output


def test_gate_confirm_runs_the_preset_margin_on_a_new_seed(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from infinitune import cli
    from infinitune.bench import gate_cycles
    seen = {}

    def fake_gate(root, **kw):
        seen.update(kw)
        return {"status": "ok", "name": "gate_x"}
    monkeypatch.setattr(gate_cycles, "run_gate_cycles", fake_gate)
    r = CliRunner().invoke(cli.app, ["bench", "campaign", "gate-confirm", "--root", str(tmp_path)])
    assert r.exit_code == 0 and (seen["margin"], seen["seed"], seen["reps"]) == (0.03, 43, 5)
