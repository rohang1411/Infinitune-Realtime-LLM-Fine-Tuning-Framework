import json
import zipfile

from infinitune.bench import ledger


def _res(preset="imdb-distilgpt2", acc=0.9, code="abc1234def", quick=False, status="ok"):
    m = {"accuracy": {"value": acc, "ci95": [acc - 0.02, acc + 0.02], "status": "ok"}}
    return {"status": status, "preset": preset, "task": "imdb", "model": "distilgpt2", "quick": quick, "seed": 42, "device": "cuda", "wall_seconds": 120.0,
            "provenance": {"code_sha": code, "hardware": {"gpu": "Tesla T4"}},
            "steps": {"train": {"steps": 10, "tokens_per_second": 1000.0, "peak_gpu_gb": 2.0}, "fit_check": {"predicted_peak_gb": 5.0}},
            "evaluation": {"n_eval_rows": 100, "primary_metric": "accuracy", "tuned": m, "base": {"accuracy": {"value": 0.1, "ci95": None, "status": "ok"}},
                           "paired_comparison": {"delta_tuned_minus_base": acc - 0.1, "ci95": [0.7, 0.9], "n": 100}}}


def test_ingest_is_idempotent_keeps_the_original_file_and_shows_the_change_between_runs(tmp_path):
    led = tmp_path / "ledger"
    z1 = tmp_path / "a.zip"
    with zipfile.ZipFile(z1, "w") as z:
        z.writestr("bench/imdb-distilgpt2/result.json", json.dumps(_res(acc=0.90)))
        z.writestr("bench/imdb-distilgpt2/telemetry/train_metrics.jsonl", json.dumps({"step": 1}))
        z.writestr("bench/other/result.json", json.dumps({"not": "a bench result"}))
    r1 = ledger.ingest(z1, led, label="baseline", tags=["t"])
    assert len(r1["added"]) == 1 and (led / "artifacts" / r1["added"][0] / "telemetry" / "train_metrics.jsonl").is_file()
    assert len(r1["added"]) == 1 and ledger.ingest(z1, led)["added"] == []                       # same file twice adds nothing
    d = tmp_path / "run2"; d.mkdir()
    (d / "result.json").write_text(json.dumps(_res(acc=0.93, code="fff9999aaa")), encoding="utf-8")
    ledger.ingest(d, led, label="higher lr")
    ledger.ingest(d.parent / "run2" / "result.json", led)                                          # a single file path works too, still no duplicate
    (tmp_path / "bad").mkdir(); (tmp_path / "bad" / "result.json").write_text(json.dumps(_res(status="error")), encoding="utf-8")
    ledger.ingest(tmp_path / "bad", led, label="broken")                                           # failures are kept
    entries = ledger.load(led)
    assert [e["label"] for e in entries] == ["baseline", "higher lr", "broken"]
    assert (led / "artifacts" / entries[0]["entry_id"] / "result.json").is_file()
    md = ledger.render_results_md(entries)
    assert "+0.0300" in md and "higher lr" in md and "broken" in md and "`fff9999`" in md and "abc1234 -> fff9999" in md


def test_the_original_zip_is_archived_untouched_once_with_a_labelled_manifest(tmp_path):
    z = tmp_path / "download.zip"
    with zipfile.ZipFile(z, "w") as zz:
        zz.writestr("bench/imdb-distilgpt2/result.json", json.dumps(_res()))
    res = ledger.ingest(z, tmp_path / "led", label="core session")
    raw = tmp_path / "raw"
    kept = ledger.archive_raw(z, raw, "Core session", ["colab"], res)
    assert kept is not None and kept.read_bytes() == z.read_bytes() and "core-session" in kept.name
    line = json.loads((raw / "MANIFEST.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["entries_added"] == res["added"] and line["label"] == "Core session" and len(line["sha256"]) == 64
    assert ledger.archive_raw(z, raw, "again", [], res) is None and len((raw / "MANIFEST.jsonl").read_text(encoding="utf-8").splitlines()) == 1     # same file twice: nothing new
