"""Test 2b logic: the scoring rules, the oracle bound, the harness result parser and the pass rule, with generation and the harness stubbed."""
import json
from pathlib import Path

from infinitune.credibility import gsm8k_calibration as G


def test_harness_rules_match_their_definitions():
    assert G.harness_strict("blah #### 1,234.") == "1234" and G.harness_strict("no marker 12") == ""
    assert G.harness_flexible("so 3 + 4 = 7 apples, total $1,200.") == "1200" and G.harness_flexible("none") == ""
    assert G.project_extract("work 5 #### 18\n\nQuestion: next 7 #### 9") == "18"       # a run-on next question is cut before the number is read


def test_oracle_is_an_upper_bound_of_the_project_scorer_and_counts_misses():
    outs = ["Tom has 3 apples. 3 + 4 = 7 #### 7", "the answer is 12 but then 99", "#### 5\n\nQuestion: x\nAnswer: 12 #### 12"]
    golds = ["7", "12", "12"]
    s = G.score_outputs(outs, golds)
    assert s["all"]["project"]["k"] == 1 and s["all"]["oracle"]["k"] == 2          # row 2: the gold number is in the text but is not the last one
    assert s["all"]["oracle"]["k"] >= s["all"]["project"]["k"] and s["disagreements"]["oracle_right_but_project_wrong"] == 1
    assert s["all"]["strict"]["k"] == 1 and s["all"]["strict"]["n"] == 3


def _harness_file(tmp_path, strict, flex):
    p = tmp_path / "lm_eval" / "m" / "results_2026.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"results": {"gsm8k": {"exact_match,strict-match": strict, "exact_match_stderr,strict-match": 0.01, "exact_match,flexible-extract": flex, "exact_match_stderr,flexible-extract": 0.01}},
                             "n-samples": {"gsm8k": {"effective": 1319}}, "configs": {"gsm8k": {"num_fewshot": 4}}, "lm_eval_version": "0.4.9", "config": {"model_args": "pretrained=x"}}))
    return p


def test_parse_harness_results(tmp_path):
    r = G.parse_harness_results(_harness_file(tmp_path, 0.31, 0.40))
    assert r["strict"]["accuracy"] == 0.31 and r["flexible"]["accuracy"] == 0.40 and r["n_samples"] == 1319 and r["num_fewshot"] == 4


def _loaders(n=320):
    rows = [{"prompt": f"Question: q{i}\nAnswer:", "gold": str(i)} for i in range(n)]
    train = [{"prompt": "Question: t\nAnswer:", "completion": " 1 + 1 = 2 #### 2"}] * 8
    return {"gsm8k_full": lambda: (train, rows)}


def _gen(right_fraction):
    def gen(model, rows, train, k, **kw):
        outs = [f"work #### {r['gold']}" if i < right_fraction * len(rows) else "work #### -1" for i, r in enumerate(rows)]
        return {"outputs": outs, "few_shot": {"k": k}, "prefix_tokens": 10, "device": "cpu", "tok_len": len}
    return gen


def test_run_passes_when_within_three_points_and_fails_otherwise(tmp_path):
    ok = G.run(tmp_path / "a", loaders=_loaders(), generate=_gen(0.5), harness=lambda *a, **k: G.parse_harness_results(_harness_file(tmp_path / "h1", 0.5, 0.51)))
    assert ok["status"] == "ok" and ok["comparison"]["passes"] and abs(ok["comparison"]["gap_points"]) < 3
    bad = G.run(tmp_path / "b", loaders=_loaders(), generate=_gen(0.34), harness=lambda *a, **k: G.parse_harness_results(_harness_file(tmp_path / "h2", 0.40, 0.416)))
    assert bad["comparison"]["passes"] is False and bad["comparison"]["gap_points"] < -3
    assert (tmp_path / "b" / G.FILENAME).is_file() and "FAIL" in (tmp_path / "b" / "report.md").read_text() and "(incomplete)" not in (tmp_path / "b" / "report.md").read_text()
    assert bad["project_side"]["scores"]["subset"]["project"]["n"] == 300 and (tmp_path / "b" / "project_outputs.jsonl").is_file()


def test_harness_failure_is_recorded_not_hidden_and_skip_is_not_a_pass(tmp_path):
    def boom(*a, **k):
        raise RuntimeError("lm_eval is not installed")
    r = G.run(tmp_path / "c", loaders=_loaders(), generate=_gen(0.5), harness=boom)
    assert r["status"] == "ok" and "comparison" not in r and "lm_eval is not installed" in r["not_run"]["lm_eval"]
    s = G.run(tmp_path / "d", loaders=_loaders(), generate=_gen(0.5), skip_harness=True)
    assert "comparison" not in s and "lm_eval" in s["not_run"]


def test_run_harness_builds_the_command_and_reads_the_file(tmp_path):
    out = tmp_path / "lm"
    out.mkdir()
    calls = []

    class P:
        returncode, stdout, stderr = 0, "", ""

    def fake(cmd, **kw):
        calls.append(cmd)
        _harness_file(tmp_path / "lm", 0.2, 0.3)
        return P()
    r = G.run_harness("Qwen/Qwen2.5-0.5B", 4, out, runner=fake)
    assert "--num_fewshot" in calls[0] and calls[0][calls[0].index("--num_fewshot") + 1] == "4" and r["flexible"]["accuracy"] == 0.3
