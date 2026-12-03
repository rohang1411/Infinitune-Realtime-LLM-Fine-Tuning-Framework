"""
InfiniTune: Benchmark Suite: Streaming quality, scored on real checkpoints (WP-20, rewritten for WP-0.1).

What this suite does: it scores the checkpoints that a streaming (or offline) training run left on
disk, on a fixed evaluation pool, with per-example predictions and confidence intervals.

What it does NOT do: it does not train, it does not touch Kafka, and it cannot tell by itself whether
the checkpoints came from a Kafka run. Provenance of the checkpoints (run manifest, config) is recorded,
and a claim about "Kafka ingestion" needs the trainer's own run log, not this suite.

Real-or-fail: with no checkpoints the suite reports ``status: not_run``. A checkpoint that cannot be
scored is recorded as ``status: error``. Nothing here draws a curve from a formula.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from benchmarks.rescore_run import (  # shared, tested scoring primitives
    metrics_from_predictions,
    percentile_bootstrap_ci,
    rescore_run,
    wilson_score_interval,
)
from infinitune.eval import stats
from infinitune.provenance import STATUS_NOT_RUN, STATUS_OK, write_summary
from utils.checkpoint_manager import CheckpointManager

ROOT = Path(__file__).resolve().parents[1]

# Reference point read from output/imdb/outputs/run10/offline_metrics.csv (3,306 of 4,000 correct).
RUN10_CORRECT = 3306
RUN10_N = 4000
RUN10_FINAL_ACCURACY = RUN10_CORRECT / RUN10_N
RUN10_ACCURACY_WILSON_CI_95 = tuple(wilson_score_interval(RUN10_CORRECT, RUN10_N))
# Kept for older imports; this is the Wilson interval of the run10 reference, not a bootstrap interval.
RUN10_ACCURACY_BOOTSTRAP_CI_95 = RUN10_ACCURACY_WILSON_CI_95


def compute_streaming_metrics(predictions: List[Dict[str, Any]], bootstrap_draws: int = 100) -> Dict[str, Any]:
    """Metrics for ``{id, gold, pred, raw, correct}`` rows (string labels).

    Kept for callers that already hold string predictions. ``other`` is any prediction outside the
    gold label set.
    """
    from sklearn.metrics import f1_score, matthews_corrcoef

    total = len(predictions)
    if total == 0:
        return {}
    correct = sum(1 for p in predictions if p["correct"])
    golds = [p["gold"].lower() for p in predictions]
    preds = [p["pred"].lower() for p in predictions]
    target_classes = sorted(set(golds))
    other_count = sum(1 for p in preds if p not in target_classes)

    filtered = [(g, p) for g, p in zip(golds, preds) if p in target_classes]
    f1_macro = float(f1_score(*zip(*filtered), labels=target_classes, average="macro", zero_division=0)) if filtered else 0.0
    all_classes = sorted(set(target_classes + ["other"]))
    f1_with_other = float(f1_score(golds, preds, labels=all_classes, average="macro", zero_division=0))
    dilution = max(0.0, 1.0 - f1_with_other / f1_macro) if f1_macro > 0 else 0.0

    mcc_preds = []
    for g, p in zip(golds, preds):
        if p in target_classes or len(target_classes) < 2:
            mcc_preds.append(p)
        else:
            mcc_preds.append(target_classes[1] if g == target_classes[0] else target_classes[0])
    mcc = float(matthews_corrcoef(golds, mcc_preds))

    f1_ci = percentile_bootstrap_ci(
        golds, preds,
        lambda yt, yp: f1_score(yt, [p if p in target_classes else target_classes[0] for p in yp],
                                labels=target_classes, average="macro", zero_division=0),
        draws=bootstrap_draws)
    mcc_ci = percentile_bootstrap_ci(golds, mcc_preds, lambda yt, yp: matthews_corrcoef(yt, yp), draws=bootstrap_draws)
    return {
        "total": total, "correct": correct, "accuracy": round(correct / total, 4),
        "wilson_ci_95": list(wilson_score_interval(correct, total)),
        "f1_macro": round(f1_macro, 4), "f1_macro_ci_95": list(f1_ci) if f1_ci else None,
        "f1_with_other": round(f1_with_other, 4), "dilution_pct": round(dilution, 4),
        "other_rate": round(other_count / total, 4),
        "mcc": round(mcc, 4), "mcc_ci_95": list(mcc_ci) if mcc_ci else None,
    }


def check_parity_bounds(accuracy: float, reference_ci: Sequence[float] = RUN10_ACCURACY_WILSON_CI_95,
                        mode: str = "non_inferior") -> bool:
    """Compare a measured accuracy with the run10 reference interval.

    ``non_inferior`` (default): True unless accuracy is below the reference's lower bound. A better
    model must not be reported as a failure. ``equivalent`` reproduces the old two-sided check, which
    is the right test only for "did we reproduce the same run".
    """
    low, high = reference_ci
    if mode == "non_inferior":
        return accuracy >= low
    if mode == "equivalent":
        return low <= accuracy <= high
    raise ValueError(f"unknown parity mode: {mode}")


def _checkpoint_root(checkpoints: List[dict]) -> Optional[str]:
    parents = {os.path.dirname(c["path"]) for c in checkpoints if c.get("path")}
    return parents.pop() if len(parents) == 1 else None


def run_streaming_quality_suite(run, args, *, rows: Optional[List[dict]] = None,
                                evaluator=None) -> Dict[str, Any]:
    """Score discovered checkpoints for real, or report that nothing could be scored."""
    out_dir = Path(run.directory) / "streaming_quality"
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = getattr(args, "profile", "smoke")

    live_cfg_path = Path(args.live_config)
    if not live_cfg_path.is_absolute():
        live_cfg_path = ROOT / live_cfg_path
    cfg = yaml.safe_load(live_cfg_path.read_text(encoding="utf-8")) or {}

    checkpoints = CheckpointManager(cfg).list_checkpoints()
    if not checkpoints:
        summary = {"suite": "streaming_quality", "status": STATUS_NOT_RUN, "profile": profile,
                   "reason": "no checkpoints found for this config; train first, then score",
                   "config": str(live_cfg_path)}
        write_summary(out_dir / "summary.json", summary)
        return summary

    root = _checkpoint_root(checkpoints)
    if root is None:
        summary = {"suite": "streaming_quality", "status": STATUS_NOT_RUN, "profile": profile,
                   "reason": "checkpoints span several run directories; pass a single run's checkpoints",
                   "config": str(live_cfg_path)}
        write_summary(out_dir / "summary.json", summary)
        return summary

    scored = rescore_run(
        checkpoint_root=root, config_path=str(live_cfg_path), offline_metrics_path=None,
        out_dir=str(out_dir), include_base=True, enforce_gate=False,
        max_samples={"smoke": 200, "standard": 1000}.get(profile, 4000),
        rows=rows, evaluator=evaluator, bootstrap_draws={"smoke": 50, "standard": 200}.get(profile, 1000))

    summary = dict(scored)
    summary["suite"] = "streaming_quality"
    summary["profile"] = profile
    summary["checkpoint_root"] = root
    summary["kafka_verified"] = False
    summary["note"] = "scores existing checkpoints; does not verify Kafka ingestion"
    if scored["status"] == STATUS_OK and "final_accuracy" in scored:
        summary["parity_with_run10"] = {
            "mode": "non_inferior", "reference": "run10 final (3306/4000)",
            "reference_wilson_ci_95": list(RUN10_ACCURACY_WILSON_CI_95),
            "passed": check_parity_bounds(scored["final_accuracy"]),
            "caveat": "only comparable when the evaluation pool is the same 4,000 rows",
        }
    write_summary(out_dir / "summary.json", summary, max_bytes=200_000)
    return summary
