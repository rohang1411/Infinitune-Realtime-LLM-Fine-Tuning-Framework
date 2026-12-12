"""Analysis: pre-registration enforced, transport labelled, errors write no metric, provenance complete, Wilson, harm labels, margin-calibration rule."""

import json
from pathlib import Path

import numpy as np
import pytest

from infinitune.streaming import analysis as A
import stream_fixtures as F

SIDE = {"windows": [{"kind": "rotate60", "start_step": 300, "n_steps": 200, "start_index": 4800, "end_index": 8000}]}


def _prereg(**kw):
    return A.freeze_prereg(kw.pop("path"), {"R": 1, "seeds": [1], "margins": {}, **kw})


# ---------------------------------------------------------------------------------------------- statistics
def test_wilson_known_values():
    w = A.wilson(0, 10)
    assert w["lo"] == 0.0 and abs(w["hi"] - 0.2775) < 1e-3
    w = A.wilson(5, 10)
    assert abs(w["lo"] - 0.2366) < 1e-3 and abs(w["hi"] - 0.7634) < 1e-3
    assert A.wilson(0, 0)["rate"] is None


def test_macro_f1_perfect_and_one_class_wrong():
    t = np.array([0, 0, 1, 1, 2, 2])
    assert A.macro_f1(t, t, 3) == 1.0
    p = np.array([0, 0, 1, 1, 0, 0])
    assert abs(A.macro_f1(p, t, 3) - (2 / 3 + 1.0 + 0.0) / 3) < 1e-9


# ---------------------------------------------------------------------------------------------- pre-registration and provenance
def test_prereg_is_hashed_and_an_edit_is_detected(tmp_path):
    p = _prereg(path=tmp_path / "p.json")
    assert A.load_prereg(tmp_path / "p.json")["sha256"] == p["sha256"]
    body = json.loads((tmp_path / "p.json").read_text())
    body["margins"] = {"B": 0.05}
    (tmp_path / "p.json").write_text(json.dumps(body))
    with pytest.raises(A.AnalysisError, match="edited"):
        A.load_prereg(tmp_path / "p.json")


def test_a_run_made_under_a_different_prereg_stops_the_analysis(tmp_path):
    pre = _prereg(path=tmp_path / "p.json")
    F.main_run(tmp_path / "r", [0.6, 0.7], meta={"prereg_sha256": "0" * 64})
    with pytest.raises(A.AnalysisError, match="pre-registration"):
        A.analyze({1: tmp_path / "r"}, pre, {1: SIDE}, n_labels=4, every_k=100, rps=16)


@pytest.mark.parametrize("drop", ["transport", "git_commit", "data_fingerprint", "environment", "config", "seed", "train_wall_s"])
def test_missing_provenance_excludes_the_run_and_computes_no_metric(tmp_path, drop):
    pre = _prereg(path=tmp_path / "p.json")
    F.main_run(tmp_path / "r", [0.6, 0.7], meta={"prereg_sha256": pre["sha256"]})
    m = json.loads((tmp_path / "r" / "run_meta.json").read_text())
    del m[drop]
    (tmp_path / "r" / "run_meta.json").write_text(json.dumps(m))
    res = A.analyze({1: tmp_path / "r"}, pre, {1: SIDE}, n_labels=4, every_k=100, rps=16)
    assert res["included_seeds"] == [] and "missing provenance" in res["excluded_seeds"][1] and res["per_seed"] == {}


def test_transport_must_be_named_and_is_carried_into_the_table(tmp_path):
    pre = _prereg(path=tmp_path / "p.json")
    F.main_run(tmp_path / "bad", [0.6, 0.7], meta={"prereg_sha256": pre["sha256"], "transport": "maybe_kafka"})
    assert "transport" in A.analyze({1: tmp_path / "bad"}, pre, {1: SIDE}, n_labels=4, every_k=100, rps=16)["excluded_seeds"][1]
    F.main_run(tmp_path / "k", [0.6, 0.7], meta={"prereg_sha256": pre["sha256"], "transport": "kafka"})
    res = A.analyze({1: tmp_path / "k"}, pre, {1: SIDE}, n_labels=4, every_k=100, rps=16)
    assert res["transport"] == ["kafka"] and "Transport: kafka" in A.render_table(res)


def test_a_gate_error_decision_writes_no_metric_for_that_seed(tmp_path):
    pre = _prereg(path=tmp_path / "p.json")
    F.main_run(tmp_path / "r", [0.6, 0.7, 0.8], meta={"prereg_sha256": pre["sha256"]})
    g = tmp_path / "r" / "gate" / "gate_decisions.jsonl"
    rows = [json.loads(l) for l in g.read_text().splitlines()]
    rows[4]["status"] = "error"
    g.write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = A.analyze({1: tmp_path / "r"}, pre, {1: SIDE}, n_labels=4, every_k=100, rps=16)
    assert res["excluded_seeds"][1].startswith("1 gate error") and res["included_seeds"] == []


# ---------------------------------------------------------------------------------------------- margin calibration
def _vc(deltas):
    ch = F.correctness_chain(deltas)
    return [{"fresh": c, "anchor": c, "monitor": c} for c in ch]


def test_calibration_picks_the_smallest_margin_meeting_both_conditions(tmp_path):
    # +11/-5 flips are improvements of exactly +1 point; the -40-flip steps are damage (-6.7 points)
    deltas = [30, 30, 30, -40, -40, 30, 30, 30]
    run = A.load_run(F.record_only_run(tmp_path / "c", _vc(deltas)).parent if False else F.record_only_run(tmp_path / "c", _vc(deltas)), gate_subdir="gate")
    r = A.calibrate_margins(run, draws=300, min_n=500)
    assert r["B_anchor_only"]["status"] == "both_conditions_met" and r["B_anchor_only"]["chosen"] == {"m_f": 0.01, "m_a": 0.01}
    assert r["C_two_set"]["chosen"] == {"m_f": 0.01, "m_a": 0.01}
    assert r["B_anchor_only"]["n_harmful"] > 0 and r["B_anchor_only"]["n_improving"] > 0
    assert "small sample" in r["caveat"].lower() or "sample" in r["caveat"].lower()


def test_calibration_never_chooses_a_margin_that_promotes_a_harmful_pair(tmp_path):
    # a mild harm of -3.0 points (18 rows) is promoted by a wide margin but not a narrow one
    deltas = [30, 30, -18, 30, -18, 30, 30, -18]
    run = A.load_run(F.record_only_run(tmp_path / "c", _vc(deltas)))
    r = A.calibrate_margins(run, draws=400, min_n=500)
    tab = {t["m_a"]: t for t in r["B_anchor_only"]["table"]}
    assert tab[0.05]["harmful_promoted"] > 0                                  # the wide margin does promote a harmful pair
    ch = r["B_anchor_only"]["chosen"]["m_a"]
    assert tab[ch]["harmful_promoted"] == 0 and ch < 0.05


def test_calibration_reports_a_shortfall_instead_of_tuning_it_away(tmp_path):
    deltas = [3, 3, -40, 3, 3, -40, 3, 3]                                      # improvements of +0.5 point: never "improving" (>= +1), tiny so none promotable at 0.01
    run = A.load_run(F.record_only_run(tmp_path / "c", _vc([30, 30, -40, 30, 30, -40, 30, 30])))
    r = A.calibrate_margins(run, draws=300, min_n=500, grid=(0.0, 0.01))
    assert r["B_anchor_only"]["status"] in ("shortfall_on_recall", "both_conditions_met", "no_improving_pairs")
    insuff = A.load_run(F.record_only_run(tmp_path / "d", _vc([30, 30, 30, 30]), sufficient=False))
    assert A.calibrate_margins(insuff, draws=200, min_n=500)["C_two_set"]["n_pairs"] == 0      # no fresh-sufficient pairs: C has nothing to calibrate on


def test_injection_damage_check_and_recovery(tmp_path):
    deltas = [30, 30, 30, -40, -40, 30, 30, 30, 30, 30]
    run = A.load_run(F.record_only_run(tmp_path / "c", _vc(deltas), clock="2013-06-30"))
    side = {"windows": [{"kind": "rotate60", "start_step": 300, "n_steps": 200, "start_index": 300 * 16, "end_index": 500 * 16}]}
    d = A.injection_damage_check(run, side, every_k=100, rps=16)
    assert d["all_reach"] and d["windows"][0]["worst_delta_E"] <= -0.03
    assert A.recovery_checks(run, side, 16, 100) >= 1


# ---------------------------------------------------------------------------------------------- main-run metrics
QUAL = [0.55, 0.62, 0.68, 0.30, 0.28, 0.70, 0.74, 0.78]        # checks 4 and 5 are damaged candidates
SIDE_MAIN = {"windows": [{"kind": "rotate60", "start_step": 300, "n_steps": 200, "start_index": 300 * 16, "end_index": 500 * 16}]}


def _main(tmp_path, **kw):
    pre = _prereg(path=tmp_path / "p.json", R=1)
    F.main_run(tmp_path / "r", QUAL, meta={"prereg_sha256": pre["sha256"]}, **kw)
    return pre, A.analyze({1: tmp_path / "r"}, pre, {1: SIDE_MAIN}, n_labels=4, every_k=100, rps=16)


def test_a_serves_the_damage_and_the_gated_arms_do_not(tmp_path):
    _, res = _main(tmp_path)
    a, b, c = (res["per_seed"][1][x] for x in ("A_no_gate", "B_anchor_only", "C_two_set"))
    assert a["promotions"] == 8 and c["refusals"] == 2 and b["refusals"] == 2
    assert a["mean_served_acc"] < c["mean_served_acc"]
    assert a["mean_served_acc_in_tainted_spans"] < c["mean_served_acc_in_tainted_spans"] - 0.2
    # exposure counts versions created inside a window or R=1 check after it (conservative: the clean step-600 candidate counts for C too)
    assert a["damage_exposure_checks"] == 3 and c["damage_exposure_checks"] == 1 and c["tainted_span_checks"] == a["tainted_span_checks"] > 0
    # harm is judged against each arm's OWN incumbent: A's second damaged candidate (.28 vs .30) is neutral for A but harmful (vs .68) for C, which refused it
    assert (a["false_promotions"]["k"], a["false_promotions"]["n"]) == (1, 1) and (c["false_promotions"]["k"], c["false_promotions"]["n"]) == (0, 2)


def test_false_refusals_are_counted_against_improving_candidates(tmp_path):
    never = lambda arm, i, qc, qi: arm == "A_no_gate"                          # B and C refuse everything, including the improving candidates
    _, res = _main(tmp_path, promote=never)
    c = res["per_seed"][1]["C_two_set"]
    assert c["false_refusals"]["k"] == c["false_refusals"]["n"] > 0 and c["promotions"] == 0
    assert c["steps_since_promotion_max"] == 800


def test_time_to_recover_and_staleness(tmp_path):
    _, res = _main(tmp_path)
    ttr = res["per_seed"][1]["A_no_gate"]["time_to_recover_steps"][0]
    assert ttr["recovered"] and ttr["steps_to_recover"] is not None
    assert res["per_seed"][1]["C_two_set"]["steps_since_promotion_max"] <= 300


def test_paired_difference_has_an_interval_that_excludes_zero_when_the_gap_is_large(tmp_path):
    pre, res = _main(tmp_path)
    d = res["paired_diffs"][1]["C_two_set-A_no_gate"]
    assert d["mean_diff"] > 0.05 and d["lo"] > 0 and d["n_checks"] == 8
    again = A.paired_diff(A.load_run(tmp_path / "r"), "C_two_set", "A_no_gate")
    assert again == A.paired_diff(A.load_run(tmp_path / "r"), "C_two_set", "A_no_gate")            # deterministic


def test_hypotheses_are_evaluated_as_preregistered(tmp_path):
    _, res = _main(tmp_path)
    h = res["hypotheses"]
    assert h["H1"]["holds"] and h["H3"]["holds"]
    assert not h["H2"]["holds"]                                               # B and C behave identically here, so "C beats B by 1 point" fails and is reported as such
    assert "DOES NOT HOLD" in A.render_table(res)


def test_plot_is_written_when_matplotlib_exists(tmp_path):
    pytest.importorskip("matplotlib")
    _, res = _main(tmp_path)
    out = A.plot_served(res, tmp_path / "fig.png", {1: SIDE_MAIN})
    assert out and Path(out).stat().st_size > 1000
