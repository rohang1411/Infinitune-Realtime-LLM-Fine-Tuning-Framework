"""Test 5 (adapter propagation over many promotions): the analysis of a finished live run, the pass rules, the configurable publisher, and the real one-promotion run of the repo."""
import json
from pathlib import Path

import pytest

from infinitune.credibility import propagation as PG
from infinitune.streaming import kafka_live as KL

REAL = Path(__file__).resolve().parents[1] / "reports/studies/gate-stream-huffpost-v1/kafka_run/seed_42/live"


def _live(tmp_path, n=24, transport=4.0, load=1.0, fail=0, passed=True):
    live = tmp_path / "live"
    live.mkdir()
    hist, client = [], []
    t = 1000.0
    for i in range(n):
        t0 = t + 40 * i
        hist.append({"version": f"step_{100 * (i + 1)}", "seq": 100 * (i + 1), "t_publish_start": t0, "t_assembled": t0 + transport + 0.1 * i, "t_applied": t0 + transport + 0.1 * i + load})
    (live / "adapter_history.json").write_text(json.dumps({"history": hist}))
    for k in range(n * 40):
        ts = 1000.0 + k
        i = min(int((ts - 1000.0) // 40), n - 1)
        v = hist[i]["version"] if ts >= hist[i]["t_applied"] else (hist[i - 1]["version"] if i else "v0_base")
        client.append({"i": k, "t": ts, "latency_ms": 300.0, "status": 200 if k >= fail else 500, "version_header": v})
    (live / "client.jsonl").write_text("\n".join(json.dumps(c) for c in client) + "\n")
    (live / "verification.json").write_text(json.dumps({"verdict": {"passed": passed, "checks": [{"id": "V0", "ok": passed}]}}))
    return live


def test_percentiles_and_phases_are_computed_from_the_timestamps(tmp_path):
    a = PG.analyze_run(_live(tmp_path))
    assert a["n_promotions"] == 24 and a["passed"] is True
    assert a["end_to_end_s"]["p50"] == pytest.approx(4.0 + 1.0 + 0.1 * 11.5, abs=0.2)
    assert a["transport_s"]["n"] == 24 and a["load_s"]["p95"] == pytest.approx(1.0)
    assert a["end_to_end_s"]["max"] >= a["end_to_end_s"]["p95"] >= a["end_to_end_s"]["p50"]
    assert a["first_answer_s"]["n"] == 24


@pytest.mark.parametrize("kw,rule", [({"n": 19}, "enough_promotions"), ({"transport": 20.0}, "p95_end_to_end"), ({"fail": 3}, "no_failed_requests"), ({"passed": False}, "delivery_checks")])
def test_each_pass_rule_can_fail_alone(tmp_path, kw, rule):
    a = PG.analyze_run(_live(tmp_path, **kw))
    assert a["rules"][rule]["ok"] is False and a["passed"] is False
    assert all(v["ok"] for k, v in a["rules"].items() if k != rule)


def test_missing_verification_is_not_a_pass(tmp_path):
    live = _live(tmp_path)
    (live / "verification.json").unlink()
    a = PG.analyze_run(live)
    assert a["rules"]["delivery_checks"]["ok"] is False and a["passed"] is False


def test_answers_during_a_swap_are_separated_from_steady_ones(tmp_path):
    live = _live(tmp_path, n=3)
    rows = [json.loads(ln) for ln in (live / "client.jsonl").read_text().splitlines()]
    rows[6]["latency_ms"] = 9000.0                                                     # an answer at t=1006, inside the first swap window (1004..1005 padded)
    (live / "client.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    lat = PG.analyze_run(live)["answer_latency"]
    assert lat["during_swap_ms"]["n"] >= 1 and lat["during_swap_ms"]["max"] == 9000.0 and lat["steady_ms"]["max"] == 300.0


def test_a_missing_run_is_reported_as_not_run(tmp_path):
    res = PG.run(tmp_path / "nothing", tmp_path / "out")
    assert res["status"] == "not_run" and "NOT RUN" in (tmp_path / "out" / "report.md").read_text()


def test_the_real_one_promotion_run_fails_the_count_rule_and_says_so(tmp_path):
    if not REAL.is_dir():
        pytest.skip("the Kafka run folder is not in this checkout")
    a = PG.analyze_run(REAL)
    assert a["n_promotions"] == 1 and a["rules"]["enough_promotions"]["ok"] is False and a["passed"] is False
    assert 10.0 < a["end_to_end_s"]["p50"] < 11.0                                       # the figure in the results documents: about 10.4 s


def test_the_publishing_policy_is_a_setting_not_a_constant():
    base = {"training": {}, "model": {}, "project": {}, "gate": {"policies": [{"name": "A_no_gate", "type": "publish_all"}, {"name": "C_two_set", "type": "two_set"}]}}
    cfg = KL.live_config(base, stream=Path("s.jsonl"), run_dir=Path("r"), bootstrap="b:1", rid="x", port=1, server_device=None, publisher="A_no_gate")
    assert [p["publish"] for p in cfg["gate"]["policies"]] == [True, False]
    cfg = KL.live_config(base, stream=Path("s.jsonl"), run_dir=Path("r"), bootstrap="b:1", rid="x", port=1, server_device=None)
    assert [p["publish"] for p in cfg["gate"]["policies"]] == [False, True]             # the default is unchanged: the first experiment's C_two_set
    assert KL.LiveSettings().publisher == KL.PUBLISHER == "C_two_set"


def test_every_credibility_kind_is_ingested_and_rendered_in_studies_md(tmp_path):
    """The six new result files (each with a summary_table) go through the same ingest as the older studies, and the generated STUDIES.md shows their table and verdict."""
    from infinitune.bench import studies as S
    from infinitune.credibility import baselines, clean_stream, e2e_repro, gate_curve, gsm8k_calibration
    kinds = {baselines.KIND: baselines.FILENAME, gsm8k_calibration.KIND: gsm8k_calibration.FILENAME, gate_curve.KIND: gate_curve.FILENAME, PG.KIND: PG.FILENAME,
             clean_stream.KIND: clean_stream.FILENAME, e2e_repro.KIND: e2e_repro.FILENAME}
    assert set(kinds) <= set(S.KINDS) and all(S.KINDS[k] == f for k, f in kinds.items())
    src = tmp_path / "src"
    for i, (kind, fname) in enumerate(kinds.items()):
        d = src / kind
        d.mkdir(parents=True)
        res = {"kind": kind, "status": "ok", "quick": False, "config": {}, "environment": {}, "provenance": {"code_sha": "abc"}, "summary_table": {"columns": ["a", "b"], "rows": [[kind, i]]}}
        if kind == "propagation":
            res["passed"] = False
        if kind == "clean_stream":
            res["hypotheses"] = {"primary_holds": True}
        if kind == "e2e_repro":
            res["verdict"] = "CLOSE"
        (d / fname).write_text(json.dumps(res))
        (d / "report.md").write_text("report")
    out = S.ingest_studies(src, tmp_path / "studies")
    assert len(out["added"]) == 6
    md = S.render_studies_md(tmp_path / "studies")
    for needle in ("Classical baselines", "GSM8K scorer calibration", "Gate operating curve", "Adapter propagation", "Continual learning on a clean stream", "E2E reproduction",
                   "Verdict: **FAIL**", "Verdict: **K1 HOLDS**", "Verdict: **CLOSE**", "| a | b |"):
        assert needle in md


def test_the_results_dashboard_loads_credibility_results_without_warnings(tmp_path):
    """A clean-stream result looks like a gate-in-stream result (per_seed, hypotheses); the dashboard must not try to read it as one, and must show every credibility file as a table."""
    from infinitune.results.bundle import build_bundle
    d = tmp_path / "credibility"
    d.mkdir()
    (d / "clean_stream_result.json").write_text(json.dumps({"kind": "clean_stream", "status": "ok", "included_seeds": [51], "per_seed": {"51": {"arms": {}, "diffs": {}}},
                                                           "hypotheses": {"K1": {"holds": True, "per_seed": []}, "primary_holds": True}, "summary_table": {"columns": ["arm"], "rows": [["A"]]}}))
    (d / "propagation_result.json").write_text(json.dumps({"kind": "propagation", "status": "ok", "n_promotions": 24, "passed": True, "summary_table": {"columns": ["phase"], "rows": [["load"]]}}))
    b = build_bundle([tmp_path])
    assert b["warnings"] == []
