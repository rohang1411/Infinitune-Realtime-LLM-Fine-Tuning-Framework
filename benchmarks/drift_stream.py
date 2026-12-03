"""Drift detection scored on a model's own per-example outcomes (WP-0.1 / WP-2.3).

The old continual suite fed ADWIN a hand-written accuracy script, so the "detection delay" it reported
described the script. Here ADWIN sees a 0/1 correctness stream that came from real predictions: the
adapter trained on domain k is run over domain k's rows and then over domain k+1's rows. If the model
really degrades after the boundary ADWIN can notice; if it does not (similar domains), the report says
"not detected", which is a legitimate finding.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from utils.continual_engine import ADWINDriftDetector

LABELS = ("negative", "positive")


def correctness_from_predictions(path: Path) -> List[int]:
    """0/1 per row from a predictions JSONL written by the evaluator (order preserved)."""
    out: List[int] = []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            rec = json.loads(line)
            out.append(int(rec["prediction"] == LABELS[int(rec["label"])]))
    return out


def drift_report(segments: Sequence[Tuple[str, Sequence[int]]], *, delta: float = 0.002,
                 min_window_size: int = 10, max_window_size: int = 500) -> Dict[str, Any]:
    """Run ADWIN over concatenated segments and score detections against the real boundaries.

    ``segments`` are (name, correctness) in stream order. A detection inside the first segment is a false
    alarm. A detection inside a later segment counts as a true detection of that boundary; the first one
    gives the delay in examples after the boundary.
    """
    if len(segments) < 2 or any(len(s[1]) == 0 for s in segments):
        return {"status": "not_run", "reason": "need at least two non-empty segments of real predictions"}
    detector = ADWINDriftDetector(delta=delta, min_window_size=min_window_size, max_window_size=max_window_size)
    bounds: List[Tuple[str, int, int]] = []
    pos = 0
    for name, vals in segments:
        bounds.append((name, pos, pos + len(vals)))
        pos += len(vals)
    detections: List[int] = []
    index = 0
    for _, vals in segments:
        for v in vals:
            if v not in (0, 1):
                raise ValueError("correctness values must be 0 or 1")
            if detector.update(float(v)):
                detections.append(index)
            index += 1
    per_boundary: Dict[str, Dict[str, Any]] = {}
    false_alarms = 0
    for d in detections:
        seg = next((b for b in bounds if b[1] <= d < b[2]), None)
        if seg is None or seg is bounds[0]:
            false_alarms += 1
            continue
        entry = per_boundary.setdefault(seg[0], {"first_detection": d, "delay_examples": d - seg[1], "detections": 0})
        entry["detections"] += 1
    seg_acc = {name: round(sum(vals) / len(vals), 4) for name, vals in segments}
    return {
        "status": "ok", "segments": [{"name": n, "start": s, "end": e} for n, s, e in bounds],
        "segment_accuracy": seg_acc, "detections": detections, "false_alarms": false_alarms,
        "boundaries": {b[0]: per_boundary.get(b[0], {"first_detection": None, "delay_examples": None, "detections": 0})
                       for b in bounds[1:]},
        "underpowered": any(len(v) < 2 * min_window_size for _, v in segments),
        "params": {"delta": delta, "min_window_size": min_window_size, "max_window_size": max_window_size},
    }
