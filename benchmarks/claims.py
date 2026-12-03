"""
InfiniTune: Evidence ledger (WP-29, rewritten for WP-0.2).

The ledger maps each performance target (SDE-1..6, DS-1..5) to a measured value read from a summary
file. It never contains a value of its own:

* No summary, or a summary whose status is not ``ok`` -> ``NOT RUN`` / ``ERROR``, no number.
* A value with no provenance (neither a ``provenance`` block in the summary nor an enclosing
  ``run_manifest.json`` with a code fingerprint) -> ``UNVERIFIED``. It is shown but never counts as PASS.
* Statements are plain descriptions of what was measured. There are no resume templates, and nothing is
  filled in from constants. Confidence intervals come from the interval fields named in each claim.

Dropped from v3: the "macro-F1 dilution" claim (a 3-label macro average with an empty class is 1/3 for
any model, so it is not a result) and the dataset-size "integrity" claim (size is not integrity).
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from infinitune.provenance import require_provenance

ROOT = Path(__file__).resolve().parents[1]

# target thresholds are the author's goals; `ci_key` names the interval field of the SAME statistic
CLAIMS = {
    "SDE-1": {"title": "Adapter propagation over Kafka (p95)", "suite": "propagation",
              "metric": "propagation_s_p95", "operator": "<", "threshold": 8.0, "unit": "s", "n_keys": ("matched_count", "n")},
    "SDE-2_swap": {"title": "In-memory adapter swap, write-lock hold (p50)", "suite": "swap_stress",
                   "metric": "swap_lock_held_ms_p50", "operator": "<=", "threshold": 140.0, "unit": "ms", "n_keys": ("requests", "n")},
    "SDE-2_cold_start": {"title": "Cold-start delay eliminated", "suite": "cold_start",
                         "metric": "cold_start_delay_eliminated_s", "operator": ">=", "threshold": 50.0, "unit": "s", "n_keys": ("trials", "n")},
    "SDE-3": {"title": "Corrupted states after fault injection", "suite": "fault_injection",
              "metric": "corrupted_states", "operator": "==", "threshold": 0, "unit": "", "n_keys": ("scenarios", "n")},
    "SDE-4_eval_speed": {"title": "Batched qualitative evaluation time reduction", "suite": "eval_speed",
                         "metric": "reduction_pct", "operator": ">=", "threshold": 0.85, "unit": "fraction", "n_keys": ("n", "samples")},
    "SDE-4_audit": {"title": "Offline checkpoint audit latency (p95)", "suite": "eval_watch",
                    "metric": "eval_latency_s_p95", "operator": "<=", "threshold": 30.0, "unit": "s", "n_keys": ("n", "checkpoints")},
    "SDE-5": {"title": "Request failures under fault injection", "suite": "fault_injection",
              "metric": "request_failures", "operator": "==", "threshold": 0, "unit": "", "n_keys": ("requests", "n")},
    "SDE-6": {"title": "Spam recall of the stream filter", "suite": "filter_benchmark",
              "metric": "spam_recall", "operator": ">=", "threshold": 0.99, "unit": "fraction", "n_keys": ("n", "total")},
    "DS-1": {"title": "Final accuracy of scored checkpoints", "suite": "streaming_quality",
             "metric": "final_accuracy", "operator": ">=", "threshold": 0.820, "unit": "fraction",
             "ci_key": "final_wilson_ci_95", "n_keys": ("total", "pool_count")},
    "DS-2_coverage": {"title": "E2E slot coverage", "suite": "e2e_facts",
                      "metric": "final_slot_coverage", "operator": ">=", "threshold": 0.85, "unit": "fraction",
                      "ci_key": "final_slot_coverage_ci_95", "n_keys": ("total", "n")},
    "DS-2_inversion": {"title": "Family-friendly inversion rate", "suite": "e2e_facts",
                       "metric": "family_friendly_inversion_rate", "operator": "<=", "threshold": 0.025, "unit": "fraction",
                       "ci_key": "family_friendly_inversion_ci_95", "n_keys": ("family_friendly_n", "total")},
    "DS-3_mcc": {"title": "Matthews correlation coefficient (off-format counted as errors)", "suite": "rescore",
                 "metric": "final_mcc", "operator": ">=", "threshold": 0.68, "unit": "",
                 "ci_key": "final_mcc_ci_95", "n_keys": ("total", "pool_count")},
    "DS-3_aauc": {"title": "Normalised area under the accuracy curve (checkpoints scored)", "suite": "rescore",
                  "metric": "aauc_trapezoidal", "operator": ">=", "threshold": 0.78, "unit": "", "n_keys": ("steps_scored",)},
    "DS-5": {"title": "ADWIN detection delay on real predictions", "suite": "continual",
             "metric": "drift_delay_steps", "operator": "<=", "threshold": 100, "unit": "examples", "n_keys": ("n",)},
}


def evaluate_threshold(val: Any, op: str, threshold: Any) -> bool:
    """Evaluate a metric against its target. Missing or non-numeric values never pass."""
    if val is None or isinstance(val, bool):
        return False
    try:
        if op == "<":
            return float(val) < float(threshold)
        if op == "<=":
            return float(val) <= float(threshold)
        if op == ">":
            return float(val) > float(threshold)
        if op == ">=":
            return float(val) >= float(threshold)
        if op == "==":
            return val == threshold
    except (TypeError, ValueError):
        return False
    return False


def _load_json(path: Path) -> Optional[dict]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _run_manifest_provenance(summary_path: Path) -> Optional[dict]:
    """A run directory manifest with a code fingerprint backs the summaries beneath it."""
    for parent in summary_path.parents:
        manifest = parent / "run_manifest.json"
        if manifest.is_file():
            data = _load_json(manifest) or {}
            commit = (data.get("provenance") or {}).get("commit")
            if data.get("code_fingerprint") and commit:
                return {"code_sha": commit, "code_fingerprint": data["code_fingerprint"], "source": "run_manifest.json"}
            return None
        if parent == ROOT:
            break
    return None


def _backing(summary_path: Path, data: dict) -> Optional[dict]:
    own = data.get("provenance")
    if isinstance(own, dict) and own.get("code_sha"):
        return own
    return _run_manifest_provenance(summary_path)


def _collect_summaries(search_dirs: List[Path]) -> Dict[str, dict]:
    found: Dict[str, dict] = {}
    for d in search_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for sf in p.rglob("summary.json"):
            data = _load_json(sf)
            if data is None:
                continue
            suite = data.get("suite") or sf.parent.name
            mtime = sf.stat().st_mtime
            if suite not in found or mtime > found[suite]["mtime"]:
                found[suite] = {"data": data, "path": sf, "mtime": mtime}
    return found


def _first(data: dict, keys) -> Any:
    for k in keys or ():
        if data.get(k) is not None:
            return data[k]
    return None


def build_evidence_ledger(run_dirs: Optional[List[Path]] = None) -> List[Dict[str, Any]]:
    """Audit every claim against summaries on disk. Values are read, never supplied."""
    search = list(run_dirs) if run_dirs else [ROOT / "reports" / "benchmark_runs", ROOT / "reports" / "rescore"]
    summaries = _collect_summaries(search)
    ledger: List[Dict[str, Any]] = []

    for claim_id, spec in CLAIMS.items():
        entry: Dict[str, Any] = {
            "claim_id": claim_id, "title": spec["title"], "threshold": f"{spec['operator']} {spec['threshold']}",
            "measured_value": None, "n": None, "ci95": None, "artifact_path": None, "statement": None,
            "provenance": None, "reason": None,
        }
        found = summaries.get(spec["suite"])
        if not found:
            entry.update(status="NOT RUN", reason=f"no summary.json for suite '{spec['suite']}'")
            ledger.append(entry)
            continue
        data = found["data"]
        entry["artifact_path"] = str(found["path"])
        status = data.get("status")
        if status not in (None, "ok"):
            label = "ERROR" if status == "error" else "NOT RUN"
            entry.update(status=label, reason=data.get("reason") or f"suite status is '{status}'")
            ledger.append(entry)
            continue
        val = data.get(spec["metric"])
        if val is None and isinstance(data.get("results"), dict):
            val = data["results"].get(spec["metric"])
        if val is None:
            entry.update(status="NOT RUN", reason=f"summary has no '{spec['metric']}'")
            ledger.append(entry)
            continue
        backing = _backing(found["path"], data)
        n = _first(data, spec.get("n_keys"))
        ci = data.get(spec["ci_key"]) if spec.get("ci_key") else None
        entry.update(measured_value=val, n=n, ci95=ci if isinstance(ci, list) else None, provenance=backing)
        if backing is None:
            entry.update(status="UNVERIFIED", reason="no provenance (no code sha in the summary or an enclosing run manifest)")
        else:
            entry["status"] = "PASS" if evaluate_threshold(val, spec["operator"], spec["threshold"]) else "FAIL"
        entry["statement"] = _statement(spec, val, n, entry["ci95"], backing)
        ledger.append(entry)
    return ledger


def _statement(spec: dict, val: Any, n: Any, ci: Optional[list], backing: Optional[dict]) -> str:
    parts = [f"{spec['title']}: {val}"]
    if spec.get("unit") and spec["unit"] not in ("fraction",):
        parts[0] += f" {spec['unit']}"
    if ci:
        parts.append(f"95% interval [{ci[0]}, {ci[1]}]")
    if n is not None:
        parts.append(f"n={n}")
    if backing and backing.get("code_sha"):
        parts.append(f"code {str(backing['code_sha'])[:10]}")
    return ", ".join(parts)


def generate_claims_markdown(ledger_entries: List[Dict[str, Any]]) -> str:
    """Render ledger entries into formatted GitHub Flavored Markdown."""
    lines = [
        "# InfiniTune — Master Benchmark Verification & Evaluation Ledger",
        "",
        "> Every value below is read from a summary file on disk. A row with no measurement says so and carries",
        "> no number. `UNVERIFIED` means a value exists but has no provenance, so it cannot count as PASS.",
        "",
        "## 1. Executive Summary Table",
        "",
        "| Metric ID | Specification Title | Target Threshold | Measured Value | Verification Status |",
        "|---|---|---|---|---|",
    ]

    for e in ledger_entries:
        meas_str = f"`{e['measured_value']}`" if e['measured_value'] is not None else "*none*"
        status_badge = f"**{e['status']}**" if e['status'] == "PASS" else e['status']
        lines.append(f"| **{e['claim_id']}** | {e['title']} | `{e['threshold']}` | {meas_str} | {status_badge} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Detailed Benchmark Audit & Metric Alignment",
        "",
    ])

    for e in ledger_entries:
        lines.append(f"### Specification {e['claim_id']}: {e['title']}")
        lines.append(f"- **Verification Status:** `{e['status']}`")
        lines.append(f"- **Target Threshold:** `{e['threshold']}`")
        lines.append(f"- **Empirical Value:** `{e['measured_value']}`")
        lines.append(f"- **Artifact Source:** `{e['artifact_path'] or 'N/A'}`")
        if e.get("reason"):
            lines.append(f"- **Reason:** {e['reason']}")
        if e.get("statement"):
            lines.append(f"- **Measured:** {e['statement']}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Build InfiniTune Master Evidence Ledger.")
    parser.add_argument("--runs", nargs="*", type=Path, default=None, help="Benchmark run directories to audit")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "claims" / "CLAIMS.md", help="Output Markdown ledger")
    args = parser.parse_args()

    ledger = build_evidence_ledger(args.runs)
    md_content = generate_claims_markdown(ledger)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md_content, encoding="utf-8")
    print(f"Master evidence ledger successfully compiled to {args.out}")


if __name__ == "__main__":
    main()
