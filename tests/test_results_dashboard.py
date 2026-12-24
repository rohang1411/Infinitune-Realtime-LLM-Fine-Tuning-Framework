"""Results dashboard: loader (formats), headline numbers against the documented results, registry consistency, API, static export."""

import io
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from infinitune.fit.doctor import cpu_machine
from infinitune.results import build_bundle, compute_fact, load_registry, select
from infinitune.results.readers import discover, fingerprint
from infinitune.results.static_export import render_static
from infinitune.service import create_app

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
STATIC = REPO / "infinitune" / "service" / "static"
TOKEN = "results-token-1"
H = {"X-Infinitune-Token": TOKEN}


@pytest.fixture(scope="module")
def repo_bundle():
    if not (REPORTS / "ledger" / "runs.jsonl").is_file():
        pytest.skip("reports/ not in this checkout")
    return build_bundle([REPORTS])


# ---------------------------------------------------------------------------------------------------------- readers

def _generic(b, fname):
    return next(t["rows"] for n, t in b["tables"].items() if fname in n)


def test_csv_tsv_and_percent_values_are_read_as_numbers(tmp_path):
    (tmp_path / "a.csv").write_text("model,acc,ok\nA,91.5%,true\nB,0.5,false\n")
    (tmp_path / "b.tsv").write_text("a\tb\n1\t2\n")
    b = build_bundle([tmp_path])
    assert [{k: r[k] for k in ("model", "acc", "ok")} for r in _generic(b, "a.csv")] == [{"model": "A", "acc": 0.915, "ok": True}, {"model": "B", "acc": 0.5, "ok": False}]
    assert [{k: r[k] for k in ("a", "b")} for r in _generic(b, "b.tsv")] == [{"a": 1, "b": 2}]


def test_unknown_files_in_nested_zips_become_generic_tables(tmp_path):
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("metrics.csv", "step,loss\n1,2.5\n2,1.9\n")
        z.writestr("log.jsonl", '{"step": 1, "eval": {"acc": 0.7}}\n{"step": 2, "eval": {"acc": 0.8}}\n')
    with zipfile.ZipFile(tmp_path / "results.zip", "w") as z:
        z.writestr("run1/inner.zip", inner.getvalue())
        z.writestr("summary.json", json.dumps({"runs": [{"name": "r1", "score": 3}, {"name": "r2", "score": 4}]}))
    b = build_bundle([tmp_path])
    names = [n for n, t in b["tables"].items() if t["generic"]]
    assert any("metrics.csv" in n for n in names) and any("log.jsonl" in n for n in names) and any("summary.json" in n for n in names)
    log = next(t for n, t in b["tables"].items() if "log.jsonl" in n)
    assert [r["eval.acc"] for r in log["rows"]] == [0.7, 0.8]          # nested JSON is flattened to dotted columns
    assert not b["warnings"]


def test_excel_sheets_are_read_without_openpyxl_at_runtime(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")                        # only to WRITE the test file; the reader is stdlib
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "runs"
    ws.append(["model", "accuracy", "seed"])
    ws.append(["Qwen", 0.81, 42])
    ws.append(["Qwen", 0.83, 43])
    wb.create_sheet("notes").append(["text"])
    wb.save(tmp_path / "sheet.xlsx")
    b = build_bundle([tmp_path])
    t = next(t for n, t in b["tables"].items() if "sheet.xlsx" in n and "runs" in n)
    assert [r["accuracy"] for r in t["rows"]] == [0.81, 0.83] and t["rows"][0]["seed"] == 42


def test_fingerprint_changes_when_a_file_changes(tmp_path):
    (tmp_path / "a.csv").write_text("x,y\n1,2\n")
    fp1 = fingerprint([tmp_path])
    (tmp_path / "a.csv").write_text("x,y\n1,2\n3,4\n")
    assert fingerprint([tmp_path]) != fp1


def test_excluded_and_oversized_patterns_are_skipped(tmp_path):
    (tmp_path / "predictions_seed42.jsonl").write_text('{"a": 1}\n')
    (tmp_path / "keep.csv").write_text("a\n1\n")
    names = [f.name for f in discover([tmp_path])]
    assert names == ["keep.csv"]


# ---------------------------------------------------------------------------------------------------------- facts

def test_fact_aggregations():
    rows = {"t": [{"k": "a", "v": 0.2, "ok": True}, {"k": "a", "v": 0.4, "ok": False}, {"k": "b", "v": 1.0, "ok": True}]}
    assert compute_fact({"table": "t", "where": {"k": "a"}, "agg": "mean", "field": "v"}, rows)["value"] == pytest.approx(0.3)
    r = compute_fact({"table": "t", "agg": "range", "field": "v"}, rows)
    assert (r["lo"], r["hi"]) == (0.2, 1.0)
    f = compute_fact({"table": "t", "agg": "count_true", "field": "ok"}, rows)
    assert (f["k"], f["n"]) == (2, 3)
    assert compute_fact({"table": "t", "where": {"k": "zzz"}, "agg": "mean", "field": "v"}, rows) is None   # absent rows -> not shown
    assert select(rows["t"], {"v": {"gte": 0.3}, "k": ["a", "b"]}) == rows["t"][1:]


# The documented results (docs/GateStream_Results.md, docs/Infinitune_Project_Context_v2.md section 0.1): the dashboard must
# compute the same numbers from the raw files.
DOCUMENTED = {
    "ft_imdb_tuned": 0.9177, "ft_imdb_fewshot": 0.5313, "ft_imdb_gain": 0.3863, "ft_imdb_bow16": 0.911, "ft_imdb_bow25": 0.921, "ft_e2e_gain": 0.1602, "ft_gsm8k_gain": 0.0211,
    "drift_2012": 0.798, "drift_2017": 0.465, "drift_recent_2017": 0.727, "speed_asrun": 1.085, "speed_adopted": 0.452,
    "kafka_answers": 2105, "kafka_failed": 0, "trunc_right": 0.8265, "trunc_left": 0.9055, "ft_gsm8k_ci_zero": 3,
}
DOCUMENTED_KOFN = {"gate_heavy": (0, 15), "gate_clean": (4, 5), "gate_flip10": (1, 5), "stream_harm_gated": (0, 19), "stream_harm_nogate": (14, 14),
                   "stream_good_refused": (39, 42), "stream_hyp_held": (0, 3), "kafka_checks": (10, 10), "kafka_decisions": (120, 120),
                   "kafka_digests": (124, 124)}


def test_headline_numbers_match_the_documented_results(repo_bundle):
    f = repo_bundle["facts"]
    for fid, want in DOCUMENTED.items():
        assert fid in f, fid
        assert f[fid]["value"] == pytest.approx(want, abs=6e-4), (fid, f[fid]["value"])
    for fid, (k, n) in DOCUMENTED_KOFN.items():
        got = (f[fid].get("k", f[fid]["value"]), f[fid].get("n", f[fid].get("count")))
        assert got == (k, n), (fid, got)
    assert (round(f["stream_served_C"]["lo"], 3), round(f["stream_served_C"]["hi"], 3)) == (0.671, 0.672)
    assert f["loose_promotions"]["value"] == [1, 1]
    assert f["speed_distance"]["value"] == 0.0


def test_every_number_traces_to_a_file(repo_bundle):
    for fid, fact in repo_bundle["facts"].items():
        assert fact["sources"], fid
        for i in fact["sources"]:
            assert (REPORTS / repo_bundle["sources"][i]["path"].split("!")[0]).exists(), fid
    for name, t in repo_bundle["tables"].items():
        if not t["generic"]:
            assert all("_src" in r for r in t["rows"]), name


def test_no_reader_warnings_on_the_repository_results(repo_bundle):
    assert repo_bundle["warnings"] == []


def test_registry_is_consistent_with_the_data(repo_bundle):
    for fid in repo_bundle["registry"]["facts"]:
        assert fid in repo_bundle["facts"], f"fact {fid} computes to nothing on the repository results"
    assert [r["id"] for r in repo_bundle["tables"]["headline_numbers"]["rows"]] == list(repo_bundle["facts"])


def test_the_v2_run_is_shown_for_the_one_seed_that_ran_and_is_never_mixed_into_the_first_experiment(repo_bundle):
    arms = repo_bundle["tables"]["stream_arms"]["rows"]
    assert {r["experiment"] for r in arms} == {"gate-stream-huffpost-v1", "gate-stream-huffpost-v2"}
    v2 = [r for r in arms if r["experiment"] == "gate-stream-huffpost-v2"]
    assert {r["seed"] for r in v2} == {45}                                     # seeds 46 and 47 were not run (budget rule): nothing is invented for them
    hyp = [r for r in repo_bundle["tables"]["stream_hypotheses"]["rows"] if r["experiment"] == "gate-stream-huffpost-v2"]
    assert sorted(r["id"] for r in hyp) == ["H4", "H5", "H6"] and not any(r["holds"] for r in hyp)
    v1_hyp = [r for r in repo_bundle["tables"]["stream_hypotheses"]["rows"] if r["experiment"] == "gate-stream-huffpost-v1"]
    assert len(v1_hyp) == 3                                                    # the first experiment's H1-H3 are untouched by the second run


def test_a_user_registry_adds_a_fact_and_chart_without_code(tmp_path):
    (tmp_path / "my_eval.csv").write_text("model,metric,score\nA,acc,0.7\nB,acc,0.9\n")
    (tmp_path / "results_registry.yaml").write_text(yaml.safe_dump({
        "facts": {"best_score": {"label": "best score", "table": "file: my_eval.csv", "agg": "max", "field": "score", "format": "pct"}},
        "charts": [{"id": "my_chart", "type": "bar", "table": "file: my_eval.csv", "y": "model", "x": "score", "x_format": "pct", "where": {"score": {"gte": 0.8}}}],
        "kpis": [{"fact": "best_score", "title": "best"}],
    }))
    b = build_bundle([tmp_path])
    assert b["facts"]["best_score"]["value"] == 0.9
    assert any(r["id"] == "best_score" and r["value"] == 0.9 for r in b["tables"]["headline_numbers"]["rows"])   # shown on Data, Tables
    (chart,) = b["charts"]
    assert chart["id"] == "my_chart" and chart["x_format"] == "pct" and [r["model"] for r in chart["rows"]] == ["B"]
    assert any("kpis are no longer shown" in w for w in b["warnings"])


# ---------------------------------------------------------------------------------------------------------- figures that must not mislead

def test_damage_windows_are_the_injected_steps_not_the_merged_rollback_spans(repo_bundle):
    rows = repo_bundle["tables"]["stream_windows"]["rows"]
    main = [r for r in rows if r["experiment"] == "gate-stream-huffpost-v1" and r["run"] == "main_run"]
    for seed in (42, 43, 44):
        assert sorted((r["start_step"], r["end_step"]) for r in main if r["seed"] == seed) == [(1200, 1400), (1900, 2100), (2500, 2700)], seed
    # the series keeps its wider flag (damage or its rollback distance), which covers far more checks than the windows
    series = [r for r in repo_bundle["tables"]["stream_series"]["rows"] if r["run"] == "main_run" and r["seed"] == 42 and r["arm_id"] == "A"]
    assert sum(r["damaged_span"] for r in series) == 17 and len(series) == 21


def test_the_kafka_repeat_of_the_main_run_is_marked(repo_bundle):
    arms = repo_bundle["tables"]["stream_arms"]["rows"]
    repeats = [r for r in arms if r["duplicate_of"]]
    assert sorted((r["run"], r["seed"], r["arm_id"], r["duplicate_of"]) for r in repeats) == [("kafka_run", 42, a, "main_run") for a in "ABCD"]
    shown = [(r["experiment"], r["seed"], r["arm"]) for r in arms if not r["duplicate_of"]]
    assert len(shown) == len(set(shown))                                     # no arm appears twice once repeats are left out
    assert {r["arm_id"] for r in arms if r["run"] == "kafka_run" and not r["duplicate_of"]} == {"E1", "E2"}   # only run through Kafka


def test_a_different_decision_is_not_marked_as_a_repeat():
    from infinitune.results import extractors as ex
    ctx = ex.Ctx([], {}, [])
    base = {"experiment": "fixture", "seed": 1, "arm": "C_two_set", "served_acc": 0.5, "promotions": 1, "refusals": 2,
            "harmful_promoted": 0, "harmful_total": 3, "good_refused": 1, "good_total": 2}
    ctx.tables["stream_arms"] = [{**base, "run": "main_run", "transport": "in-process"}, {**base, "run": "kafka_run", "transport": "kafka", "promotions": 2}]
    ex.mark_duplicate_arms(ctx)
    assert [r["duplicate_of"] for r in ctx.tables["stream_arms"]] == [None, None]


def test_imdb_headline_names_the_simple_method_that_matches_it(repo_bundle):
    imdb = next(t for t in repo_bundle["tests"] if t["id"] == "imdb")
    assert imdb["verdict"]["key"] == "matched_by_simple" and "91.1%" in imdb["summary"]


def test_local_benchmark_runs_are_skipped_unless_that_folder_is_loaded_itself(tmp_path):
    heavy = tmp_path / "benchmark_runs"
    heavy.mkdir()
    (heavy / "x.json").write_text('{"score": 1}')
    (tmp_path / "keep.csv").write_text("a\n1\n")
    b = build_bundle([tmp_path])
    assert not any("x.json" in n for n in b["tables"]) and b["warnings"] == []
    (entry,) = b["skipped"]
    assert entry["folder"] == str(heavy) and entry["files"] == 1 and entry["bytes"] == (heavy / "x.json").stat().st_size
    assert str(heavy) in entry["include"]
    fp = fingerprint([tmp_path])
    (heavy / "y.json").write_text("{}")
    assert fingerprint([tmp_path]) == fp                                     # a folder that is not read does not trigger a reload
    for roots in ([heavy], [tmp_path, heavy]):                               # named by its own path: read, and nothing is left out
        b = build_bundle(roots)
        assert any("x.json" in n for n in b["tables"]) and b["skipped"] == [], roots


def test_runs_carry_their_configuration_and_whether_answers_were_saved(repo_bundle):
    runs = repo_bundle["tables"]["finetune_runs"]["rows"]
    full = [r for r in runs if r["protocol"] == "v2" and not r["quick"]]
    for r in full:
        assert r["eval_sha"] and r["scorer_version"] == 2
        assert r["config_key"] == (",".join(f"{k}={v}" for k, v in sorted(r["config_diff"].items())) or "default")
    assert {"default", "lora_r=64", "learning_rate=0.0001", "label_masking=False"} <= {r["config_key"] for r in full}
    saved = {r["entry_id"] for r in full if r["has_rows"]}
    on_disk = {r["entry_id"] for r in full if (REPORTS / "ledger" / "artifacts" / r["entry_id"] / "telemetry" / "predictions.jsonl").is_file()}
    assert saved == on_disk and saved
    # the first runs of the three small-model presets did not keep their answers
    assert not any(r["has_rows"] for r in full if r["seed"] == 42 and r["config_key"] == "default" and r["preset"] in ("imdb-distilgpt2", "e2e-gpt2-medium", "gsm8k-qwen0.5b"))


def test_a_run_of_a_preset_without_a_few_shot_baseline_is_current_even_without_the_tag(repo_bundle):
    """The run-all results were ingested without the "protocol-v2" tag; the instruction preset has no few-shot baseline either."""
    runs = [r for r in repo_bundle["tables"]["finetune_runs"]["rows"] if r["preset"] == "alpaca-qwen0.5b" and r["seed"] == 42 and not r["quick"]]
    assert sorted(r["protocol"] for r in runs) == ["v1", "v2", "v2"]
    newest = max(runs, key=lambda r: r["ingested_at"])
    assert newest["protocol"] == "v2" and newest["has_rows"]


def test_the_untuned_maths_scores_shown_are_the_corrected_ones(repo_bundle):
    """The recorded 5.3% came from a scorer that read numbers out of a question the model invented after its answer; ledger/corrections.jsonl holds the scores from the same saved outputs."""
    runs = [r for r in repo_bundle["tables"]["finetune_runs"]["rows"] if r["preset"] == "gsm8k-qwen0.5b" and not r["quick"]]
    assert len(runs) == 4 and all(r["base"] == pytest.approx(107 / 300) for r in runs)
    assert all(r["delta_base"] is None or abs(r["delta_base"]) < 0.03 for r in runs)


def test_the_package_ships_the_results_registry():
    import tomllib
    data = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]["infinitune"]
    assert "results/*.yaml" in data


# ---------------------------------------------------------------------------------------------------------- service

@pytest.fixture
def client(tmp_path):
    res = tmp_path / "res"
    res.mkdir()
    (res / "a.csv").write_text("x,y\n1,2\n")
    app = create_app(tmp_path / "svc", token=TOKEN, local_machine=cpu_machine(16), allow_network=False, results_dirs=[str(res)])
    with TestClient(app, base_url="http://localhost") as c:
        yield c, tmp_path


def test_results_page_is_csp_safe_and_api_needs_the_token(client):
    c, _ = client
    r = c.get("/results")
    assert r.status_code == 200 and "script-src 'self'" in r.headers["content-security-policy"]
    assert "<script>" not in r.text and "style=" not in r.text and "onclick" not in r.text
    assert c.get("/api/results").status_code == 401
    r = c.get("/results?token=" + TOKEN, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/results"


def test_results_api_upload_folder_and_reset(client):
    c, tmp = client
    b = c.get("/api/results", headers=H).json()
    assert any("a.csv" in n for n in b["tables"])
    fp = c.get("/api/results/fingerprint", headers=H).json()["fingerprint"]
    r = c.post("/api/results/upload?filename=extra.csv", content=b"m,v\nq,1\n", headers={**H, "Content-Type": "application/octet-stream"})
    assert r.status_code == 200, r.text
    assert c.get("/api/results/fingerprint", headers=H).json()["fingerprint"] != fp
    assert any("extra.csv" in n for n in c.get("/api/results", headers=H).json()["tables"])
    assert c.post("/api/results/upload?filename=evil.exe", content=b"x", headers={**H, "Content-Type": "application/octet-stream"}).status_code == 415
    other = tmp / "other"
    other.mkdir()
    (other / "b.csv").write_text("p\n1\n")
    assert c.post("/api/results/folder", json={"path": str(other)}, headers=H).status_code == 200
    assert any("b.csv" in n for n in c.get("/api/results", headers=H).json()["tables"])
    assert c.post("/api/results/folder", json={"path": str(tmp / "missing")}, headers=H).status_code == 400
    assert c.post("/api/results/reset", json={}, headers=H).status_code == 200
    names = c.get("/api/results", headers=H).json()["tables"]
    assert not any("extra.csv" in n or "b.csv" in n for n in names)


# ---------------------------------------------------------------------------------------------------------- static export

def test_static_export_inlines_everything_and_cannot_be_broken_out_of(tmp_path):
    (tmp_path / "x.csv").write_text('name,v\n"</script><script>alert(1)</script>",1\n')
    html = render_static(build_bundle([tmp_path]))
    assert 'src="/static/' not in html and 'href="/static/' not in html
    data = re.search(r'<script type="application/json" id="results-data">(.*?)</script>', html, re.S).group(1)
    assert "<" not in data and "alert(1)" in data
    assert json.loads(data)["tables"]


def test_builtin_registry_loads_alone():
    reg = load_registry([], [])
    assert reg["facts"] and reg["tests"] and "charts" not in reg


def test_the_worked_example_of_how_to_add_a_test_still_works(tmp_path):
    """The two files in the how-to page are used as written, so the page cannot drift from the code."""
    text = (REPO / "docs" / "Dashboard_How_To_Add_A_Test.md").read_text(encoding="utf-8")
    result = re.search(r"```json\n(.*?)```", text, re.S).group(1)
    registry = re.search(r"```yaml\n(.*?)```", text, re.S).group(1)
    (tmp_path / "result.json").write_text(result, encoding="utf-8")
    (tmp_path / "results_registry.yaml").write_text(registry, encoding="utf-8")
    b = build_bundle([tmp_path])
    test = next(t for t in b["tests"] if t["id"] == "tickets")
    assert test["verdict"]["label"] == "Clear gain, one run" and test["short"] == "Tickets"
    assert test["summary"] == "Fine-tuning took the model from 41.0% to 84.0% of tickets sent to the right team."
    assert [p["title"] for p in test["points"]] == ["The prompted model was weaker."] and not b["warnings"]
