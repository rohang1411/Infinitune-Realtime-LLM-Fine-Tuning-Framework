"""One continual-learning cycle: train a candidate, score it and the incumbent on the SAME trusted rows, gate, promote or refuse.

    train (executor) -> export bundle (manifest + digests) -> score candidate and incumbent per example
        -> evaluate_gate (paired test, guardrails) -> register -> promote only if the gate says so

Design decisions that matter:
  * The incumbent is RE-SCORED on this cycle's evaluation rows, never reused from an earlier cycle. Scores from a different
    row set are not comparable, and the gate refuses on an eval-hash mismatch.
  * The candidate is scored from its exported bundle on disk, not from the in-memory model, so a broken save/load round trip
    fails here and not in serving.
  * ``eval_records`` lets the caller supply a TRUSTED evaluation set that never feeds training. Without it the run's own dev
    split is used. This is what makes a poisoned feedback batch detectable: if the training labels are wrong, the trusted
    rows still say so. Rows whose input also appears in the training data are removed from the evaluation set (and counted).
  * With no promoted version the incumbent is the BASE model (no adapter): the first model must beat doing nothing.
  * Per-example scores are 0/1 correctness for classification and negative per-row loss otherwise (higher is better, paired).
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from infinitune.eval.gate import GateConfig, GateDecision, ModelRegistry, evaluate_gate
from infinitune.export.adapter import export_adapter, verify_adapter
from infinitune.store.runs import RunStore
from infinitune.train.executor import RunFailed, canonical_of, execute_run, make_run_splits


@dataclass
class ScoreSet:
    metric: str                       # "accuracy" (1/0 per row) or "neg_loss"
    scores: List[float]
    eval_sha: str
    n: int
    other_rate: Optional[float] = None
    overlap_dropped: int = 0
    higher_is_better: bool = True


@dataclass
class CycleResult:
    run_id: str
    version: Optional[str]
    ok: bool
    promoted: bool
    reason: str
    incumbent: str                    # "base" or a version id
    candidate_score: Optional[float] = None
    incumbent_score: Optional[float] = None
    decision: Optional[GateDecision] = None
    summary: Dict[str, Any] = field(default_factory=dict)
    candidate_scores: Optional[List[float]] = None     # per-example scores on the trusted rows, kept so a decision can be re-made offline under another gate setting
    incumbent_scores: Optional[List[float]] = None
    eval_sha: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"run_id": self.run_id, "version": self.version, "ok": self.ok, "promoted": self.promoted, "reason": self.reason, "incumbent": self.incumbent,
                "candidate_score": self.candidate_score, "incumbent_score": self.incumbent_score,
                "decision": self.decision.to_dict() if self.decision else None}


def _key(rec: Dict[str, Any]) -> str:
    """What counts as 'the same example' when checking that evaluation rows are not also training rows: the input, not the label
    (a poisoned copy of an evaluation row has a different label but is still leakage)."""
    for k in ("input", "prompt", "text"):
        if isinstance(rec.get(k), str):
            return hashlib.sha1(rec[k].strip().lower().encode("utf-8")).hexdigest()
    return hashlib.sha1(json.dumps(rec, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _eval_rows(cfg: Dict[str, Any], records: Sequence[Dict[str, Any]], eval_records: Optional[Sequence[Dict[str, Any]]], max_rows: Optional[int]):
    canonical = canonical_of(records)
    dropped = 0
    if eval_records is not None:
        train_keys = {_key(r) for r in records}
        rows = []
        for r in eval_records:
            if _key(r) in train_keys:
                dropped += 1
            else:
                rows.append(dict(r))
        if not rows:
            raise RunFailed("every trusted evaluation row also appears in the training data; supply rows the model has not trained on")
    else:
        _, sp = make_run_splits(cfg, records, canonical)
        rows = [records[i] for i in sp.indices("dev")]
        if not rows:
            raise RunFailed("the run has no dev rows to score; add data or raise splits.dev_frac")
    rows = rows[:max_rows] if max_rows else rows
    return canonical, rows, dropped


def score_model(cfg: Dict[str, Any], records: Sequence[Dict[str, Any]], *, adapter_dir: Optional[Path] = None,
                eval_records: Optional[Sequence[Dict[str, Any]]] = None, max_rows: Optional[int] = None, tokenizer=None, model=None) -> ScoreSet:
    """Per-example scores for the base model (``adapter_dir=None``) or a base model with the adapter in ``adapter_dir``."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infinitune.data.templates import TemplateEngine
    from infinitune.train.executor import _device, _dtype, dev_predictions
    from infinitune.train.objectives import get_objective
    canonical, rows, dropped = _eval_rows(cfg, records, eval_records, max_rows)
    mdl, obj_cfg = cfg["model"], cfg["objective"]
    device = _device(mdl.get("device"))
    dtype, _ = _dtype(mdl["precision"], device)
    tok = tokenizer or AutoTokenizer.from_pretrained(mdl["name"], revision=mdl.get("revision"))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = copy.deepcopy(model) if model is not None else AutoModelForCausalLM.from_pretrained(mdl["name"], revision=mdl.get("revision"), torch_dtype=dtype)
    base = base.to(device)
    if adapter_dir is not None:
        from peft import PeftModel
        net = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    else:
        net = base
    net.eval()
    engine = TemplateEngine(tok, max_seq_length=mdl["max_seq_length"], label_masking=obj_cfg["label_masking"], truncation_side=obj_cfg["truncation_side"])
    sha = hashlib.sha256(json.dumps([[_key(r) for r in rows], json.dumps([r.get("label") for r in rows], default=str)], sort_keys=True).encode("utf-8")).hexdigest()
    if obj_cfg["type"] == "classification" and canonical == "classification":
        preds = dev_predictions(net, tok, engine, rows, cfg, device)
        return ScoreSet("accuracy", [float(p == r["label"]) for p, r in zip(preds, rows)], sha + ":acc", len(rows),
                        other_rate=sum(p is None for p in preds) / len(rows), overlap_dropped=dropped)
    obj = get_objective(obj_cfg["type"], response_only=obj_cfg["response_only_logits"])
    obj.pad_id = tok.pad_token_id
    pairs = obj_cfg["type"] in ("dpo", "orpo")
    encode, collate = (obj.encode_pair, obj.collate_pairs) if pairs else (obj.encode, obj.collate)
    if obj_cfg["type"] == "classification":
        obj.prompt_template, obj.response_template = cfg["preprocessing"]["prompt_template"], cfg["preprocessing"]["response_template"]
    scores: List[float] = []
    with torch.no_grad():
        for r in rows:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in collate([encode(engine, r)]).items()}
            scores.append(-float(obj.loss(net, b)))
    return ScoreSet("neg_loss", scores, sha + ":nll", len(rows), overlap_dropped=dropped)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_cycle(store: RunStore, registry: ModelRegistry, cfg: Dict[str, Any], *, records: List[Dict[str, Any]], gate: GateConfig,
              eval_records: Optional[Sequence[Dict[str, Any]]] = None, max_eval_rows: Optional[int] = 200, version: Optional[str] = None,
              tokenizer=None, model=None, registry_path: Optional[Path] = None, manual_promote: bool = False) -> CycleResult:
    """Train, score, gate. The candidate is always registered (so a refusal is on the record); it is promoted only if the gate allows it."""
    rid = store.create_run(cfg, name=version)
    for st in ("validating", "fit_check", "queued"):
        store.transition(rid, st)
    summary = execute_run(store, rid, records=records, tokenizer=tokenizer, model=copy.deepcopy(model) if model is not None else None, max_dev_gen=0)
    incumbent_id = registry.promoted
    inc_name = incumbent_id or "base"
    if summary.get("status") != "ok":
        return CycleResult(rid, None, False, False, f"training did not complete: {summary.get('reason')}", inc_name, summary=summary)
    d = store.path(rid)
    final = d / "checkpoints" / "final"
    if not final.is_dir():
        return CycleResult(rid, None, False, False, "the run saved no final checkpoint (training.save_checkpoints.save_final is off)", inc_name, summary=summary)
    version = version or registry.next_version()
    bundle = export_adapter(final, d / "bundle", base_model=cfg["model"]["name"], base_revision=cfg["model"].get("revision"), template_hash=summary["template_hash"],
                            config=cfg, metrics={k: summary.get(k) for k in ("last_loss", "dev_loss", "steps", "train_rows")}, provenance=summary.get("provenance"))
    problems = verify_adapter(d / "bundle")
    if problems:
        return CycleResult(rid, version, False, False, "exported bundle failed verification: " + "; ".join(problems), inc_name, summary=summary)

    cand = score_model(cfg, records, adapter_dir=d / "bundle", eval_records=eval_records, max_rows=max_eval_rows, tokenizer=tokenizer, model=model)
    inc_dir = Path(registry.versions[incumbent_id]["adapter_path"]) if incumbent_id and registry.versions[incumbent_id].get("adapter_path") else None
    inc = score_model(cfg, records, adapter_dir=inc_dir, eval_records=eval_records, max_rows=max_eval_rows, tokenizer=tokenizer, model=model)
    gate_cfg = GateConfig(**{**gate.__dict__, "primary": gate.primary if gate.primary != "auto" else cand.metric})
    decision = evaluate_gate(cand.scores, inc.scores, gate_cfg, candidate_eval_sha=cand.eval_sha, incumbent_eval_sha=inc.eval_sha)
    store.emit(rid, "gate_decision", {"version": version, "incumbent": inc_name, **decision.to_dict()})
    (d / "gate_decision.json").write_text(json.dumps({"version": version, "incumbent": inc_name, "metric": cand.metric, "n": cand.n,
                                                      "overlap_dropped": cand.overlap_dropped, **decision.to_dict()}, indent=2, default=str), encoding="utf-8")
    registry.register(version, adapter_sha=_sha256(d / "bundle" / "adapter_model.safetensors"), template_hash=summary["template_hash"], base_model=cfg["model"]["name"],
                      metrics={cand.metric: sum(cand.scores) / len(cand.scores), "incumbent_" + cand.metric: sum(inc.scores) / len(inc.scores), "n_eval": cand.n,
                               "other_rate": cand.other_rate, "gate_promote": decision.promote},
                      adapter_path=str(d / "bundle"), run_id=rid)
    promoted, reason = False, "; ".join(decision.reasons)
    try:
        if decision.promote or manual_promote:
            registry.promote(version, decision, manual=manual_promote and not decision.promote, actor="manual" if manual_promote and not decision.promote else "gate")
            promoted = True
    except PermissionError as exc:
        reason = str(exc)
    if registry_path:
        registry.save(registry_path)
    return CycleResult(rid, version, True, promoted, reason, inc_name, candidate_score=sum(cand.scores) / len(cand.scores),
                       incumbent_score=sum(inc.scores) / len(inc.scores), decision=decision, summary=summary,
                       candidate_scores=list(cand.scores), incumbent_scores=list(inc.scores), eval_sha=cand.eval_sha)
