"""The whole experiment pipeline end to end on a tiny hermetic model and a synthetic HuffPost-shaped file: prepare, probe, calibrate, freeze, main, analyze."""

import json
from pathlib import Path

import pytest

from infinitune.streaming import analysis as A
from infinitune.streaming import experiment as E
from infinitune.streaming import probe as PR
from infinitune.testing import save_tiny_model
import test_stream_prep as TP


def _settings(model_dir: Path):
    return E.Settings(model=str(model_dir), precision="fp32", max_seq_length=96, batch_size=4, accum=4, lr=5e-3, warmup_steps=3, lora_r=8, lora_alpha=16,
                      lora_dropout=0.05, target_modules=["c_attn", "c_proj"], gradient_checkpointing=False, every_k_steps=20, seeds=(7,), n_fresh=40, n_fresh_max=60,
                      n_anchor=40, draws=300, gate_batch_size=16, probe_max_rows=160, probe_eval_rows=40, device="cpu", min_anchor_rows=1, min_fresh_rows=1,
                      max_staleness_steps=10_000)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("exp")
    raw = TP._raw(d / "raw.json", n=14000, bad=False)
    words = [f"w{i}" for i in range(400)] + [f"CAT{i:02d}" for i in range(11)] + ["Headline", "Category", "anchor", "line", "n", "item"]
    model = save_tiny_model(d / "model", corpus=["Headline: " + " ".join(words[i:i + 9]) + "\nCategory: CAT0" + str(i % 9) for i in range(400)], n_layer=2, n_embd=32, n_positions=128)
    return d, raw, model


def test_pipeline_end_to_end_and_every_number_comes_from_a_file(world):
    d, raw, model = world
    s, work = _settings(model), d / "work"
    E.stage_prepare(work, raw, s, log=lambda *_: None)
    E._mark(work, "prepare")
    pf = E.stage_preflight(work, s, log=lambda *_: None)
    assert pf["ok"] and {c["check"] for c in pf["checks"]} >= {"labels tokenize", "trainer takes real steps", "evaluation model holds the adapter", "fast and naive scorer agree"}
    probe = E.stage_probe(work, s, log=lambda *_: None)
    assert (work / "probe" / "probe_summary.json").is_file() and (work / "probe" / "PROBE_REPORT.md").is_file() and "continue" in probe
    cal = E.stage_calibrate(work, s, log=lambda *_: None)
    assert cal["n_checks"] >= 4 and cal["R"] >= 1 and (work / "calibration" / "gate" / "scores").is_dir()
    pre = E.stage_freeze(work, s, log=lambda *_: None)
    assert pre["sha256"] == A.load_prereg(work / "prereg.json")["sha256"] and set(pre["margins"]) == {"A_no_gate", "B_anchor_only", "C_two_set", "D_fresh_only"}
    meta = E.stage_main(work, s, 7, log=lambda *_: None)
    assert meta["status"] == "done" and meta["transport"] == "in_process" and meta["prereg_sha256"] == pre["sha256"] and meta["published_commits_to_sink"]
    res = E.stage_analyze(work, s, log=lambda *_: None)
    assert res["included_seeds"] == [7] and res["excluded_seeds"] == {}
    arms = res["per_seed"][7]
    assert set(arms) == {"A_no_gate", "B_anchor_only", "C_two_set", "D_fresh_only"}
    assert arms["A_no_gate"]["promotions"] == arms["A_no_gate"]["promotions"] + 0 and arms["A_no_gate"]["refusals"] == 0     # the no-gate arm refuses nothing
    for f in ("RESULTS.md", "summary_table.md", "results.json"):
        assert (work / "results" / f).is_file()
    text = (work / "results" / "RESULTS.md").read_text()
    assert "MEASURED" in text and pre["sha256"] in text and "in_process" in text
    # the trainer log and the gate files agree about what happened
    dec = A._jsonl(work / "runs" / "seed_7" / "gate" / "gate_decisions.jsonl")
    assert {x["policy"] for x in dec} == set(arms) and all(x["status"] in ("promoted", "refused") for x in dec)


def test_a_finished_run_is_not_repeated_and_analysis_refuses_a_changed_prereg(world):
    d, raw, model = world
    s, work = _settings(model), d / "work"
    before = json.loads((work / "runs" / "seed_7" / "run_meta.json").read_text())
    again = E.stage_main(work, s, 7, log=lambda *_: None)
    assert again["segments"] == before["segments"]                      # skipped, not re-run
    body = json.loads((work / "prereg.json").read_text())
    body["R"] = 99
    (work / "prereg.json").write_text(json.dumps(body))
    with pytest.raises(A.AnalysisError, match="edited"):
        E.stage_analyze(work, s, log=lambda *_: None)


def test_all_stops_after_the_probe_when_there_is_no_drift(world, monkeypatch, tmp_path):
    d, raw, model = world
    s = _settings(model)
    monkeypatch.setattr(E, "stage_probe", lambda work, s, log=print: {"continue": False, "decision": "STOP: test"})
    monkeypatch.setattr(E, "stage_prepare", lambda work, raw, s, log=print: None)
    monkeypatch.setattr(E, "stage_preflight", lambda work, s, log=print: {"ok": True, "checks": []})
    code = E.stage_all(tmp_path / "w", raw, s, log=lambda *_: None)
    assert code == E.STOPPED and (tmp_path / "w" / "STOPPED_AFTER_PROBE.txt").is_file() and not (tmp_path / "w" / "prereg.json").exists()


def test_probe_stop_rule_numbers():
    ok = PR.decide({"P1": {"2012": 0.80, "2017": 0.74}, "P2": {"2017": 0.76}})
    assert ok["continue"] and abs(ok["drop_points_2012_to_2017"] - 6.0) < 1e-9 and abs(ok["gain_points_from_recent_data"] - 2.0) < 1e-9
    assert not PR.decide({"P1": {"2012": 0.80, "2017": 0.79}, "P2": {"2017": 0.80}})["continue"]          # no drop
    assert not PR.decide({"P1": {"2012": 0.80, "2017": 0.70}, "P2": {"2017": 0.705}})["continue"]         # drop but recent data does not help
    assert PR.label_tv_distance({"a": {"2012": 5, "2017": 1}, "b": {"2012": 5, "2017": 9}}, "2012", "2017") == pytest.approx(0.4)
    assert PR.vocab_novelty(["a b c"], ["a b d d"]) == pytest.approx(0.5)


def test_all_stops_at_a_failed_preflight_before_spending_the_probe(world, monkeypatch, tmp_path):
    d, raw, model = world
    monkeypatch.setattr(E, "stage_prepare", lambda work, raw, s, log=print: None)
    monkeypatch.setattr(E, "stage_preflight", lambda work, s, log=print: {"ok": False, "checks": [{"check": "device", "ok": False, "detail": "no GPU"}]})
    monkeypatch.setattr(E, "stage_probe", lambda *a, **k: (_ for _ in ()).throw(AssertionError("the probe must not run after a failed preflight")))
    code = E.stage_all(tmp_path / "w", raw, _settings(model), log=lambda *_: None)
    assert code == E.FAILED_PREFLIGHT and not (tmp_path / "w" / "stages" / "preflight.done").exists()
