"""The evidence ledger reads measurements; it never supplies them (WP-0.2)."""

import json
from pathlib import Path

import pytest

from benchmarks.claims import CLAIMS, build_evidence_ledger, evaluate_threshold, generate_claims_markdown

ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _manifest(run_dir: Path) -> None:
    _write(run_dir / "run_manifest.json", {"code_fingerprint": "abc123", "provenance": {"commit": "deadbeef" * 5}})


def by_claim(ledger):
    return {e["claim_id"]: e for e in ledger}


def test_evaluate_threshold():
    assert evaluate_threshold(5.0, "<", 8.0) is True
    assert evaluate_threshold(8.0, "<", 8.0) is False
    assert evaluate_threshold(140.0, "<=", 140.0) is True
    assert evaluate_threshold(0.85, ">=", 0.85) is True
    assert evaluate_threshold(0, "==", 0) is True and evaluate_threshold(1, "==", 0) is False
    assert evaluate_threshold(None, "==", 0) is False
    assert evaluate_threshold(True, ">=", 0) is False  # a bool is not a measurement
    assert evaluate_threshold("n/a", "<", 1) is False


def test_empty_reports_give_all_not_run_and_no_numbers(tmp_path):
    ledger = build_evidence_ledger([tmp_path])
    assert len(ledger) == len(CLAIMS)
    for e in ledger:
        assert e["status"] == "NOT RUN"
        assert e["measured_value"] is None and e["statement"] is None and e["ci95"] is None
    md = generate_claims_markdown(ledger)
    assert "0.8265" not in md and "0.6894" not in md and "0.8637" not in md and "4000" not in md


def test_values_with_run_provenance_pass_and_are_attributed(tmp_path):
    run = tmp_path / "run_a"
    _manifest(run)
    _write(run / "propagation" / "summary.json", {"propagation_s_p95": 6.42, "matched_count": 25})
    _write(run / "swap_stress" / "summary.json", {"swap_lock_held_ms_p50": 94.2, "requests": 500})
    _write(run / "fault_injection" / "summary.json", {"corrupted_states": 0, "request_failures": 0})
    got = by_claim(build_evidence_ledger([run]))
    assert got["SDE-1"]["status"] == "PASS" and got["SDE-1"]["measured_value"] == 6.42 and got["SDE-1"]["n"] == 25
    assert got["SDE-2_swap"]["status"] == "PASS" and got["SDE-3"]["status"] == "PASS" and got["SDE-5"]["status"] == "PASS"
    assert "n=25" in got["SDE-1"]["statement"] and "deadbeef" in got["SDE-1"]["statement"]
    md = generate_claims_markdown(list(got.values()))
    assert "**PASS**" in md


def test_value_without_provenance_is_unverified_never_pass(tmp_path):
    _write(tmp_path / "propagation" / "summary.json", {"propagation_s_p95": 1.0, "matched_count": 25})
    e = by_claim(build_evidence_ledger([tmp_path]))["SDE-1"]
    assert e["status"] == "UNVERIFIED" and e["measured_value"] == 1.0


def test_errored_or_not_run_suites_carry_no_number(tmp_path):
    _write(tmp_path / "rescore" / "summary.json",
           {"suite": "rescore", "status": "error", "reason": "weights could not be loaded", "final_mcc": 0.9})
    e = by_claim(build_evidence_ledger([tmp_path]))["DS-3_mcc"]
    assert e["status"] == "ERROR" and e["measured_value"] is None
    assert "weights" in e["reason"]


def test_mcc_interval_is_the_mcc_interval_not_the_accuracy_wilson(tmp_path):
    _write(tmp_path / "rescore" / "summary.json", {
        "suite": "rescore", "status": "ok", "final_mcc": 0.69, "final_mcc_ci_95": [0.67, 0.71],
        "final_wilson_ci_95": [0.8145, 0.8379], "total": 4000,
        "provenance": {"code_sha": "c0ffee", "n": 4000, "metric_version": "rescore/2"}})
    e = by_claim(build_evidence_ledger([tmp_path]))["DS-3_mcc"]
    assert e["ci95"] == [0.67, 0.71] and e["status"] == "PASS"
    assert "0.8145" not in e["statement"]


def test_dropped_claims_are_gone():
    assert "DS-4" not in CLAIMS and "DS-6" not in CLAIMS
