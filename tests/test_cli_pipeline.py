import json
import sys

import pytest
from typer.testing import CliRunner

from infinitune.cli import app
from infinitune.data.pipeline import profile_source

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from schema_fixtures import SCHEMAS  # noqa: E402

runner = CliRunner()

CFG_YAML = """schema_version: 2
model:
  name: distilgpt2
  precision: fp32
  max_seq_length: 128
dataset:
  name: {data}
training:
  batch_size: 2
"""


def _csv(path, n=60):
    lines = ["text,label"] + [f'"this is review number {i} with a few words",{"pos" if i % 2 else "neg"}' for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ pipeline

@pytest.mark.parametrize("name", ["imdb", "alpaca", "openai_messages", "wikitext", "hh_rlhf", "sharegpt", "gsm8k"])
def test_profile_source_ok_for_every_supported_layout(name):
    r = profile_source(SCHEMAS[name][0], max_seq_length=512)
    assert r["status"] == "ok" and r["detection"]["canonical"] == SCHEMAS[name][1][1]
    assert r["profile"]["p99_tokens"] > 0 and "inspection" in r


def test_profile_source_does_not_guess_when_ambiguous_and_reports_why():
    r = profile_source(SCHEMAS["squad"][0])
    assert r["status"] == "ask" and r["detection"]["questions"] and "profile" not in r
    assert profile_source(SCHEMAS["empty_file"][0])["status"] == "empty"
    assert profile_source(SCHEMAS["llava_vision"][0])["status"] == "unsupported"


def test_profile_source_stops_when_too_many_rows_are_unreadable(tmp_path):
    p = tmp_path / "broken.jsonl"
    good = [json.dumps({"text": f"row {i} " * 5, "label": i % 2}) for i in range(60)]
    bad = ["{not json"] * 40
    p.write_text("\n".join(good + bad), encoding="utf-8")
    r = profile_source(p)
    assert r["status"] == "error" and "rejected" in r["error"] and r["dlq_read"]["by_reason"]


def test_profile_source_missing_file_is_a_structured_error():
    r = profile_source("C:/no/such/data.csv")
    assert r["status"] == "error" and "no such file" in r["error"]


def test_response_length_is_measured_with_a_tokenizer_and_estimated_without():
    class Tok:
        def encode(self, t, add_special_tokens=False):
            return list(range(len(t.split())))
    rows, _ = SCHEMAS["alpaca"]
    measured = profile_source(rows, tokenizer=Tok(), max_seq_length=64)
    est = profile_source(rows, max_seq_length=64)
    assert measured["profile"]["response_source"] == "measured" and measured["profile"]["tokens_source"] == "measured"
    assert est["profile"]["tokens_source"].startswith("estimated")


def test_label_map_from_user_is_used(tmp_path):
    p = _csv(tmp_path / "d.csv")
    r = profile_source(p, label_map={"pos": "positive", "neg": "negative"})
    assert r["label_map"]["frozen"] is True and set(r["label_map"]["mapping"].values()) == {"positive", "negative"}


# ------------------------------------------------------------------ cli

def test_cli_data_inspect_exit_codes(tmp_path):
    ok = runner.invoke(app, ["data", "inspect", str(_csv(tmp_path / "d.csv"))])
    assert ok.exit_code == 0 and "classification" in ok.output
    ask = tmp_path / "weird.csv"
    ask.write_text("foo,bar\n" + "\n".join(f"{i},{i * 2}" for i in range(20)), encoding="utf-8")
    r = runner.invoke(app, ["data", "inspect", str(ask)])
    assert r.exit_code == 2 and "question" in r.output
    js = runner.invoke(app, ["data", "inspect", str(_csv(tmp_path / "e.csv")), "--json"])
    assert json.loads(js.output)["status"] == "ok"


def test_cli_check_runs_prints_contract_and_uses_exit_code_two_for_wont_run(tmp_path):
    data = _csv(tmp_path / "d.csv")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(CFG_YAML.format(data=data.as_posix()), encoding="utf-8")
    r = runner.invoke(app, ["check", str(cfg), "--machine", "t4", "--offline"])
    assert r.exit_code == 0 and "Verdict" in r.output and "RUNS" in r.output
    big = tmp_path / "big.yaml"
    big.write_text(CFG_YAML.format(data=data.as_posix()).replace("distilgpt2", "Qwen/Qwen2.5-7B-Instruct").replace("fp32", "bf16").replace("128", "4096"), encoding="utf-8")
    w = runner.invoke(app, ["check", str(big), "--machine", "cpu", "--ram-gb", "8", "--offline"])
    assert w.exit_code == 2 and "WON'T" in w.output
    js = runner.invoke(app, ["check", str(cfg), "--machine", "t4", "--offline", "--json"])
    assert json.loads(js.output)["advice"]["verdict"] == "RUNS"


def test_cli_check_reports_config_typos_with_suggestions(tmp_path):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("model:\n  name: x\ntrainnig:\n  batch_size: 2\ndataset:\n  name: y\n", encoding="utf-8")
    r = runner.invoke(app, ["check", str(cfg)])
    assert r.exit_code == 2 and "did you mean 'training'" in r.output


def test_cli_check_unknown_model_offline_is_a_clear_error(tmp_path):
    cfg = tmp_path / "u.yaml"
    cfg.write_text(CFG_YAML.format(data="hf://x/y").replace("distilgpt2", "nobody/nothing-here"), encoding="utf-8")
    r = runner.invoke(app, ["check", str(cfg), "--machine", "t4", "--offline"])
    assert r.exit_code == 1 and "cannot find an architecture" in r.output


def test_cli_config_validate_migrates_v1_without_rewriting(tmp_path):
    v1 = tmp_path / "v1.yaml"
    body = "model:\n  name: distilgpt2\ndataset:\n  name: imdb\n"
    v1.write_text(body, encoding="utf-8")
    r = runner.invoke(app, ["config", "validate", str(v1)])
    assert r.exit_code == 0 and "config hash" in r.output
    assert v1.read_text(encoding="utf-8") == body


def test_cli_config_explain_and_schema_and_eval_plan(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(CFG_YAML.format(data="imdb"), encoding="utf-8")
    ex = runner.invoke(app, ["config", "explain", str(cfg), "--only", "training"])
    assert ex.exit_code == 0 and "training.batch_size" in ex.output and "[file]" in ex.output
    assert "properties" in json.loads(runner.invoke(app, ["config", "schema"]).output)
    pl = runner.invoke(app, ["eval", "plan", str(cfg), "--canonical", "classification"])
    assert pl.exit_code == 0 and "Primary" in pl.output and "Not Applicable" in pl.output or "Recommended" in pl.output


def test_cli_doctor_and_runs_on_empty_store(tmp_path):
    d = runner.invoke(app, ["doctor", "--no-probe", "--json"])
    assert d.exit_code == 0 and json.loads(d.output)["device"]["kind"] in ("cpu", "cuda", "mps", "xpu")
    r = runner.invoke(app, ["runs", "list", "--root", str(tmp_path / "runs")])
    assert r.exit_code == 0 and "no runs" in r.output
    assert runner.invoke(app, ["runs", "show", "nope", "--root", str(tmp_path / "runs")]).exit_code == 1


def test_cli_quickstart_writes_files_and_checks(tmp_path):
    r = runner.invoke(app, ["quickstart", "--directory", str(tmp_path / "qs")])
    assert (tmp_path / "qs" / "reviews.csv").is_file() and (tmp_path / "qs" / "config.yaml").is_file()
    assert "Verdict" in r.output
