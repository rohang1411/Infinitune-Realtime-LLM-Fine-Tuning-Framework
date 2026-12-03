"""
InfiniTune: Benchmark Suite: Rescore saved checkpoints (WP-20A, rewritten for WP-0.1/0.6).

Re-scores saved checkpoints (plus the base model) on a fixed evaluation pool and writes
per-example predictions, Wilson and bootstrap CIs, MCC, target-class F1, the off-format
("other") rate and AAUC.

Real-or-fail semantics (plan principle 1):
  * Every number comes from a model forward/generate pass over the pool, or it is absent.
  * A checkpoint that cannot be loaded or scored is recorded as ``status: error`` with the
    reason. No prediction file is left behind for it, and no metric is written.
  * The evaluation pool is never synthesised. If the dataset cannot be loaded the suite stops
    with ``EvalDataUnavailable``.
  * The reproduction gate compares measured accuracy with the original CSV and reports
    ``passed`` / ``failed`` / ``not_evaluated``. It is never hard-coded.
  * Prompts are built and truncated exactly as in training (left-truncation keeps the
    ``Sentiment:`` cue), via ``benchmarks.repro_eval.evaluate_rows``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml
from sklearn.metrics import f1_score, matthews_corrcoef

from infinitune.eval import stats
from infinitune.provenance import (
    STATUS_ERROR, STATUS_NOT_RUN, STATUS_OK, Provenance, sha256_file, stable_hash, write_summary,
)
from utils.eval_metrics_train import _normalized_aauc_from_history, aauc_uniform_mean

METRIC_VERSION = "rescore/2"
LABELS = ("negative", "positive")


class ReproductionGateError(Exception):
    """Raised when re-scored metrics do not match the published offline_metrics.csv."""


class EvalDataUnavailable(RuntimeError):
    """The evaluation pool could not be loaded. The suite never substitutes made-up rows."""


def file_sha256(path: Union[str, Path]) -> str:
    return sha256_file(path)


def wilson_score_interval(correct: int, total: int, z: float = stats.Z95) -> Optional[Tuple[float, float]]:
    """95% Wilson interval, rounded to 4 places; ``None`` when there are no rows."""
    ci = stats.wilson_interval(correct, total, z)
    if ci is None:
        return None
    return round(ci[0], 4), round(ci[1], 4)


def percentile_bootstrap_ci(y_true, y_pred, metric_fn, draws: int = 2000, seed: int = 0):
    ci = stats.bootstrap_ci(y_true, y_pred, metric_fn, draws=draws, seed=seed)
    return None if ci is None else (round(ci[0], 4), round(ci[1], 4))


def compute_step_mcc(y_true: List[str], y_pred: List[str]) -> float:
    """Binary MCC on target classes. Off-format predictions count as errors."""
    mapped_pred = []
    for t, p in zip(y_true, y_pred):
        if p == "positive":
            mapped_pred.append(1)
        elif p == "negative":
            mapped_pred.append(0)
        else:
            mapped_pred.append(0 if t == "positive" else 1)
    mapped_true = [1 if t == "positive" else 0 for t in y_true]
    return float(matthews_corrcoef(mapped_true, mapped_pred))


def compute_f1_pair(y_true: List[str], y_pred: List[str]) -> Tuple[float, float, float]:
    """Return (target-class macro F1, legacy 3-class F1 with 'other', dilution percent)."""
    f1_macro = float(f1_score(y_true, y_pred, labels=["negative", "positive"], average="macro", zero_division=0))
    f1_with_other = float(f1_score(y_true, y_pred, labels=["negative", "positive", "other"],
                                   average="macro", zero_division=0))
    dilution_pct = 1.0 - (f1_with_other / f1_macro) if f1_macro > 0 else 0.0
    return round(f1_macro, 4), round(f1_with_other, 4), round(dilution_pct * 100.0, 2)


def load_eval_pool(config: dict, count: int = 4000) -> List[dict]:
    """The first ``count`` rows of the IMDb test split shuffled with seed 42.

    Raises ``EvalDataUnavailable``. It never falls back to invented rows.
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("imdb", split="test").shuffle(seed=42)
    except Exception as exc:
        raise EvalDataUnavailable(f"could not load the IMDb test split: {exc}") from exc
    rows = []
    for i in range(min(count, len(ds))):
        item = ds[i]
        rows.append({"id": i, "text": item["text"], "label": int(item["label"])})
    if not rows:
        raise EvalDataUnavailable("the IMDb test split is empty")
    return rows


def _default_evaluator(rows, pred_path, model_name, adapter, max_seq_length):
    from benchmarks.repro_eval import evaluate_rows
    return evaluate_rows(rows, pred_path, model_name, adapter=adapter, max_seq_length=max_seq_length)


def _read_predictions(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def metrics_from_predictions(records: Sequence[dict], bootstrap_draws: int = 1000) -> Dict[str, Any]:
    """All headline metrics from per-example records ``{label:int, prediction:str}``."""
    n = len(records)
    if n == 0:
        raise ValueError("no predictions to score")
    gold = [LABELS[int(r["label"])] for r in records]
    pred = [str(r["prediction"]) for r in records]
    correct = sum(g == p for g, p in zip(gold, pred))
    f1_macro, f1_with_other, dilution = compute_f1_pair(gold, pred)
    mcc = compute_step_mcc(gold, pred)
    other_n = sum(1 for p in pred if p not in LABELS)
    acc_fn = lambda yt, yp: float(np.mean(yt == yp))
    f1_fn = lambda yt, yp: float(f1_score(yt, yp, labels=list(LABELS), average="macro", zero_division=0))
    return {
        "correct_count": int(correct), "total_samples": n,
        "accuracy": round(correct / n, 4),
        "wilson_ci": list(wilson_score_interval(correct, n)),
        "accuracy_bootstrap_ci": list(percentile_bootstrap_ci(gold, pred, acc_fn, bootstrap_draws)),
        "f1_macro": f1_macro,
        "f1_macro_bootstrap_ci": list(percentile_bootstrap_ci(gold, pred, f1_fn, bootstrap_draws)),
        "f1_with_other": f1_with_other, "dilution_pct": dilution,
        "mcc": round(mcc, 4),
        "mcc_bootstrap_ci": list(percentile_bootstrap_ci(gold, pred, compute_step_mcc, bootstrap_draws)),
        "other_count": other_n, "other_rate": round(other_n / n, 4),
        "other_rate_wilson_ci": list(wilson_score_interval(other_n, n)),
    }


def _discover_checkpoints(checkpoint_root: str) -> List[dict]:
    found = []
    if os.path.isdir(checkpoint_root):
        for entry in os.scandir(checkpoint_root):
            if entry.is_dir() and (entry.name.startswith("step_") or entry.name == "final"):
                found.append({"name": entry.name, "path": entry.path})

    def key(c):
        n = c["name"]
        if n == "final":
            return (1, 0)
        try:
            return (0, int(n[5:]))
        except ValueError:
            return (0, 0)

    found.sort(key=key)
    return found


def _read_offline_metrics(path: Optional[str]) -> Dict[str, dict]:
    truth: Dict[str, dict] = {}
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    truth[str(row.get("step"))] = {"accuracy": float(row["accuracy"])}
                except (ValueError, KeyError, TypeError):
                    continue
    return truth


def rescore_run(
    checkpoint_root: str = "output/imdb/checkpoints/distilgpt2__imdb",
    config_path: str = "output/imdb/outputs/run10/config_snapshot.yaml",
    offline_metrics_path: Optional[str] = "output/imdb/outputs/run10/offline_metrics.csv",
    out_dir: str = "reports/rescore",
    include_base: bool = True,
    device: str = "auto",
    max_samples: Optional[int] = None,
    enforce_gate: bool = True,
    *,
    rows: Optional[List[dict]] = None,
    evaluator: Optional[Callable] = None,
    model_name: Optional[str] = None,
    max_seq_length: Optional[int] = None,
    final_step: Optional[int] = None,
    only: Optional[Sequence[str]] = None,
    bootstrap_draws: int = 1000,
) -> dict:
    """Score each checkpoint for real. ``rows`` and ``evaluator`` are injectable for tests."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pred_dir = out_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    config: dict = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

    if rows is None:
        rows = load_eval_pool(config, count=max_samples or 4000)
    elif max_samples:
        rows = rows[:max_samples]
    if not rows:
        raise EvalDataUnavailable("no evaluation rows")

    pool_records = [{"id": r["id"], "label": r["label"]} for r in rows]
    pool_sha = stable_hash(pool_records)
    (out_path / "pool_ids.json").write_text(json.dumps({
        "count": len(rows), "sha256": pool_sha,
        "class_balance": {LABELS[0]: sum(1 for r in rows if r["label"] == 0),
                          LABELS[1]: sum(1 for r in rows if r["label"] == 1)},
        "pool_ids": [r["id"] for r in rows]}, indent=2), encoding="utf-8")

    truth = _read_offline_metrics(offline_metrics_path)
    model_name = model_name or config.get("model", {}).get("name", "distilgpt2")
    max_seq_length = int(max_seq_length or config.get("model", {}).get("max_seq_length", 512))
    evaluator = evaluator or _default_evaluator

    ckpts = _discover_checkpoints(checkpoint_root)
    if final_step is None:
        final_step = int(config.get("training", {}).get("max_steps", 0)) or None
    targets = []
    if include_base:
        targets.append({"name": "step_000000", "step": 0, "path": None})
    for c in ckpts:
        if c["name"] == "final":
            step = final_step
        else:
            try:
                step = int(c["name"].split("_")[-1])
            except ValueError:
                step = None
        targets.append({"name": c["name"], "step": step, "path": c["path"]})
    if only:
        wanted = set(only)
        targets = [t for t in targets if t["name"] in wanted]

    curve: List[dict] = []
    gate_checks: List[dict] = []
    gold_by_id = {r["id"]: r["label"] for r in rows}

    for target in targets:
        name = target["name"]
        pred_file = pred_dir / f"{name}.jsonl"
        record: Dict[str, Any] = {"checkpoint": name, "step": target["step"]}
        try:
            if target["path"] is not None and not os.path.isdir(target["path"]):
                raise FileNotFoundError(f"checkpoint directory missing: {target['path']}")
            if pred_file.exists():
                pred_file.unlink()
            evaluator(rows, pred_file, model_name, target["path"], max_seq_length)
            records = _read_predictions(pred_file)
            if len(records) != len(rows):
                raise RuntimeError(f"expected {len(rows)} predictions, got {len(records)}")
            if any(gold_by_id.get(r["id"]) != r["label"] for r in records):
                raise RuntimeError("prediction labels do not match the evaluation pool")
            record.update(metrics_from_predictions(records, bootstrap_draws))
            record["status"] = STATUS_OK
            record["predictions_path"] = str(pred_file)
            record["predictions_sha256"] = sha256_file(pred_file)
        except Exception as exc:  # recorded, never papered over
            record = {"checkpoint": name, "step": target["step"], "status": STATUS_ERROR,
                      "reason": f"{type(exc).__name__}: {exc}"}
            try:
                if pred_file.exists():
                    pred_file.unlink()
            except OSError:
                pass
        curve.append(record)

        if record["status"] == STATUS_OK:
            gt = truth.get(str(target["step"])) if target["step"] is not None else None
            if gt is not None and len(rows) == 4000:
                delta = abs(record["accuracy"] - gt["accuracy"])
                gate_checks.append({"checkpoint": name, "expected": gt["accuracy"],
                                    "measured": record["accuracy"], "abs_diff": round(delta, 4),
                                    "passed": delta <= 0.005})

    ok_points = [c for c in curve if c["status"] == STATUS_OK and c.get("step") is not None]
    aauc_trap = aauc_mean = None
    if len(ok_points) >= 2:
        history = [(c["step"], c["accuracy"]) for c in ok_points]
        aauc_trap = round(_normalized_aauc_from_history(history), 4)
        aauc_mean = round(aauc_uniform_mean(history), 4)

    if not gate_checks:
        gate = {"status": "not_evaluated",
                "reason": "no original metrics for the scored steps, or the pool is not the 4,000-row pool"}
    else:
        failed = [g for g in gate_checks if not g["passed"]]
        gate = {"status": "failed" if failed else "passed", "checks": gate_checks}
    if enforce_gate and gate["status"] == "failed":
        raise ReproductionGateError("; ".join(
            f"{g['checkpoint']}: measured {g['measured']:.4f} vs original {g['expected']:.4f}"
            for g in gate["checks"] if not g["passed"]))

    curve_csv = out_path / "curve.csv"
    fields = ["checkpoint", "step", "status", "correct_count", "total_samples", "accuracy", "f1_macro",
              "f1_with_other", "dilution_pct", "mcc", "other_rate", "reason"]
    with open(curve_csv, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(curve)

    n_ok = sum(1 for c in curve if c["status"] == STATUS_OK)
    n_err = len(curve) - n_ok
    if not curve:
        status = STATUS_NOT_RUN
    elif n_ok == len(curve):
        status = STATUS_OK
    elif n_ok == 0:
        status = STATUS_ERROR
    else:
        status = "partial"

    final_rec = next((c for c in reversed(curve) if c["checkpoint"] == "final" and c["status"] == STATUS_OK), None)
    prov = Provenance.capture(
        config_hash=stable_hash(config), dataset_sha=pool_sha, eval_set_sha=pool_sha,
        model_revision=_pinned_revision(model_name), n=len(rows), seed=42, metric_version=METRIC_VERSION)
    summary: Dict[str, Any] = {
        "suite": "rescore", "status": status, "dataset": "imdb", "pool_count": len(rows),
        "pool_ids_path": str(out_path / "pool_ids.json"), "curve_path": str(curve_csv),
        "steps_attempted": len(curve), "steps_scored": n_ok, "steps_failed": n_err,
        "curve": [_slim(c) for c in curve],
        "aauc_trapezoidal": aauc_trap, "aauc_uniform_mean": aauc_mean,
        "reproduction_gate": gate,
        "calibration": {"status": STATUS_NOT_RUN, "reason": "not requested; run the calibration suite"},
        "provenance": prov.to_dict(),
    }
    if final_rec:
        summary.update({
            "final_accuracy": final_rec["accuracy"], "final_wilson_ci_95": final_rec["wilson_ci"],
            "final_mcc": final_rec["mcc"], "final_mcc_ci_95": final_rec["mcc_bootstrap_ci"],
            "final_f1_macro": final_rec["f1_macro"], "final_other_rate": final_rec["other_rate"],
            "final_other_rate_ci_95": final_rec["other_rate_wilson_ci"],
            "dilution_pct": final_rec["dilution_pct"], "total": final_rec["total_samples"],
        })
    if status == STATUS_ERROR:
        summary["reason"] = "; ".join(sorted({c.get("reason", "") for c in curve if c["status"] == STATUS_ERROR}))[:500]
    write_summary(out_path / "summary.json", summary, max_bytes=200_000)
    return summary


def _slim(rec: dict) -> dict:
    keep = ("checkpoint", "step", "status", "reason", "accuracy", "wilson_ci", "mcc", "f1_macro",
            "other_rate", "total_samples", "predictions_sha256")
    return {k: rec[k] for k in keep if k in rec}


def _pinned_revision(model_name: str) -> Optional[str]:
    try:
        from benchmarks.repro_eval import MODEL_REVISIONS
        return MODEL_REVISIONS.get(model_name)
    except Exception:
        return None


def run_rescore_suite(run, args) -> dict:
    """Entry point for the runner suite ``rescore``. Smoke profile never enforces the gate."""
    out_dir = run.directory / "rescore"
    profile = getattr(args, "profile", "smoke")
    return rescore_run(
        out_dir=str(out_dir), include_base=True,
        enforce_gate=(profile != "smoke"),
        max_samples=200 if profile == "smoke" else 4000,
    )


def main():
    parser = argparse.ArgumentParser(description="InfiniTune: re-score saved checkpoints on a fixed pool")
    parser.add_argument("--checkpoint-root", default="output/imdb/checkpoints/distilgpt2__imdb")
    parser.add_argument("--config", default="output/imdb/outputs/run10/config_snapshot.yaml")
    parser.add_argument("--offline-metrics", default="output/imdb/outputs/run10/offline_metrics.csv")
    parser.add_argument("--out", default="reports/rescore")
    parser.add_argument("--no-base", action="store_true", help="skip the base-model row")
    parser.add_argument("--only", nargs="*", help="checkpoint names to score, e.g. final step_000600")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-gate", action="store_true")
    args = parser.parse_args()
    summary = rescore_run(
        checkpoint_root=args.checkpoint_root, config_path=args.config,
        offline_metrics_path=args.offline_metrics, out_dir=args.out,
        include_base=not args.no_base, max_samples=args.max_samples,
        enforce_gate=not args.no_gate, only=args.only,
    )
    print(f"Rescore status={summary['status']} scored={summary['steps_scored']}/{summary['steps_attempted']} "
          f"gate={summary['reproduction_gate']['status']} out={args.out}")


if __name__ == "__main__":
    main()
