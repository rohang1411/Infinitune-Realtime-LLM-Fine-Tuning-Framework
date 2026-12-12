"""Forced-choice scoring and the separate evaluation model instance used by the streaming gate.

Scorer ``forced_choice_logprob_v1``: for each row, score every label string by the SUM of the log-probabilities of its
tokens given the prompt (no end-of-sequence token in the scored span), and predict the argmax. It is deterministic,
has no output-format failures and works for the untuned base model. The prompt is rendered and tokenized exactly as in
training (separate prompt and response tokenization), and over-long prompts are truncated from the LEFT so the task cue
survives.

Two implementations give the same answer: ``score_rows_naive`` (one forward pass per row-label pair; the reference used by
tests) and ``score_rows`` (one prompt pass per batch, the key/value cache repeated once per label).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

SCORER_ID = "forced_choice_logprob_v1"


class AdapterLoadError(RuntimeError):
    """The evaluation model does not hold exactly the adapter it was asked to load."""


@dataclass
class ScorerSpec:
    labels: List[str]
    prompt_template: str = "Headline: {{ input }}\nCategory:"
    response_template: str = " {{ target }}"
    max_seq_length: int = 128
    scorer: str = SCORER_ID
    score_eos: bool = True      # score the end-of-sequence token after the label, as training does (the target ends with EOS); makes token-prefix labels unambiguous

    def __post_init__(self) -> None:
        if len(set(self.labels)) != len(self.labels) or len(self.labels) < 2:
            raise ValueError("labels must be at least two distinct strings")
        if self.scorer != SCORER_ID:
            raise ValueError(f"unknown scorer {self.scorer!r}")

    def render_prompt(self, text: str) -> str:
        from jinja2 import Template
        return Template(self.prompt_template).render(input=text)

    def render_label(self, label: str) -> str:
        from jinja2 import Template
        return Template(self.response_template).render(target=label)


@dataclass
class ScoreResult:
    labels: List[str]
    pred: np.ndarray                  # index into labels, per row
    true: np.ndarray                  # index into labels, per row (-1 when the row's label is not in the label set)
    logp: np.ndarray                  # [n, n_labels] summed log-probabilities
    correct: np.ndarray = field(default_factory=lambda: np.zeros(0))
    set_sha: str = ""

    def __post_init__(self) -> None:
        self.correct = (self.pred == self.true).astype(float)

    @property
    def n(self) -> int:
        return int(self.pred.size)

    @property
    def accuracy(self) -> float:
        return float(self.correct.mean()) if self.n else float("nan")

    def per_class(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for i, lab in enumerate(self.labels):
            tp = int(((self.pred == i) & (self.true == i)).sum())
            fp = int(((self.pred == i) & (self.true != i)).sum())
            fn = int(((self.pred != i) & (self.true == i)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": int((self.true == i).sum()), "predicted": int((self.pred == i).sum())}
        return out

    @property
    def macro_f1(self) -> float:
        pc = self.per_class()
        return float(np.mean([v["f1"] for v in pc.values()]))

    def summary(self) -> Dict[str, Any]:
        pc = self.per_class()
        return {"n": self.n, "accuracy": self.accuracy, "macro_f1": self.macro_f1, "set_sha": self.set_sha,
                "per_class_recall": {k: v["recall"] for k, v in pc.items()}, "predicted_histogram": {k: v["predicted"] for k, v in pc.items()}}


# ------------------------------------------------------------------------------------------------ tokenization (as in training)
def _uses_eos(tokenizer, spec: ScorerSpec) -> bool:
    return bool(spec.score_eos) and tokenizer.eos_token_id is not None


def label_token_ids(tokenizer, spec: ScorerSpec) -> List[List[int]]:
    ids = [tokenizer.encode(spec.render_label(lab), add_special_tokens=False) for lab in spec.labels]
    for lab, t in zip(spec.labels, ids):
        if not t:
            raise ValueError(f"label {lab!r} has no tokens")
    if _uses_eos(tokenizer, spec):
        return [t + [tokenizer.eos_token_id] for t in ids]
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if i != j and len(a) <= len(b) and b[:len(a)] == a:
                raise ValueError(f"label {spec.labels[i]!r} is a token-prefix of {spec.labels[j]!r}: forced-choice scores would be ambiguous")
    return ids


def prompt_token_ids(tokenizer, spec: ScorerSpec, text: str, max_label_len: int) -> List[int]:
    """Same prompt tokenization as training; left-truncated so the cue survives. Room is kept for the longest label plus one EOS
    (the room training reserves), so every label sees the same prompt."""
    ids = tokenizer.encode(spec.render_prompt(text), add_special_tokens=True)
    room = spec.max_seq_length - (max_label_len + (0 if _uses_eos(tokenizer, spec) else 1))   # training reserves label tokens + one EOS
    if room < 1:
        raise ValueError("max_seq_length leaves no room for the prompt")
    if len(ids) > room:
        bos = tokenizer.bos_token_id
        if bos is not None and ids and ids[0] == bos and room > 1:
            ids = [bos] + ids[-(room - 1):]
        else:
            ids = ids[-room:]
    return ids


def tokenizer_fingerprint(tokenizer, spec: ScorerSpec) -> str:
    payload = {"name": getattr(tokenizer, "name_or_path", ""), "size": len(tokenizer), "labels": label_token_ids(tokenizer, spec),
               "probe": tokenizer.encode(spec.render_prompt("probe text"), add_special_tokens=True), "pad": tokenizer.pad_token_id, "eos": tokenizer.eos_token_id}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def set_sha(rows: Sequence[Dict[str, Any]], spec: ScorerSpec, tokenizer) -> str:
    """Identity of an evaluation: which rows (in order), which labels, which scorer, template, truncation and tokenizer."""
    h = hashlib.sha256()
    for r in rows:
        h.update(f"{r['id']}\t{r['target']}\n".encode("utf-8"))
    h.update(json.dumps({"scorer": spec.scorer, "prompt": spec.prompt_template, "response": spec.response_template, "max_seq_length": spec.max_seq_length,
                         "truncation": "left_prompt", "labels": spec.labels, "tokenizer": tokenizer_fingerprint(tokenizer, spec)}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _true_index(rows: Sequence[Dict[str, Any]], spec: ScorerSpec) -> np.ndarray:
    pos = {lab: i for i, lab in enumerate(spec.labels)}
    return np.array([pos.get(r["target"], -1) for r in rows], dtype=int)


# ------------------------------------------------------------------------------------------------ scorers
@torch.no_grad()
def score_rows_naive(model, tokenizer, rows: Sequence[Dict[str, Any]], spec: ScorerSpec, device) -> ScoreResult:
    """Reference scorer: one full forward pass per (row, label)."""
    lab_ids = label_token_ids(tokenizer, spec)
    max_len = max(len(x) for x in lab_ids)
    logp = np.zeros((len(rows), len(lab_ids)), dtype=np.float64)
    for i, r in enumerate(rows):
        p = prompt_token_ids(tokenizer, spec, r["input"], max_len)
        for j, lab in enumerate(lab_ids):
            ids = torch.tensor([p + lab], device=device)
            lp = torch.log_softmax(model(input_ids=ids).logits[0].float(), dim=-1)
            logp[i, j] = sum(float(lp[len(p) - 1 + t, tok]) for t, tok in enumerate(lab))
    return ScoreResult(list(spec.labels), logp.argmax(axis=1), _true_index(rows, spec), logp, set_sha=set_sha(rows, spec, tokenizer))


@torch.no_grad()
def score_rows(model, tokenizer, rows: Sequence[Dict[str, Any]], spec: ScorerSpec, device, batch_size: int = 32) -> ScoreResult:
    """Fast scorer: left-padded prompt batch, then the key/value cache is repeated once per label and the label tokens are scored together."""
    lab_ids = label_token_ids(tokenizer, spec)
    n_lab, max_len = len(lab_ids), max(len(x) for x in lab_ids)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    first = torch.tensor([x[0] for x in lab_ids], device=device)
    # label inputs: all but the last token of each label, right-padded; targets: all tokens, right-padded with a mask
    inp = torch.full((n_lab, max(max_len - 1, 0)), pad, dtype=torch.long)
    tgt = torch.full((n_lab, max_len), pad, dtype=torch.long)
    tmask = torch.zeros((n_lab, max_len), dtype=torch.bool)
    for j, x in enumerate(lab_ids):
        tgt[j, :len(x)] = torch.tensor(x)
        tmask[j, :len(x)] = True
        if len(x) > 1:
            inp[j, :len(x) - 1] = torch.tensor(x[:-1])
    inp, tgt, tmask = inp.to(device), tgt.to(device), tmask.to(device)
    logp = np.zeros((len(rows), n_lab), dtype=np.float64)
    prompts = [prompt_token_ids(tokenizer, spec, r["input"], max_len) for r in rows]
    for lo in range(0, len(rows), batch_size):
        chunk = prompts[lo:lo + batch_size]
        b, lp_max = len(chunk), max(len(p) for p in chunk)
        ids = torch.full((b, lp_max), pad, dtype=torch.long)
        mask = torch.zeros((b, lp_max), dtype=torch.long)
        for k, p in enumerate(chunk):
            ids[k, lp_max - len(p):] = torch.tensor(p)
            mask[k, lp_max - len(p):] = 1
        ids, mask = ids.to(device), mask.to(device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        last = torch.log_softmax(out.logits[:, -1, :].float(), dim=-1)                  # [b, V] predicts label token 0
        score = last[:, first]                                                         # [b, n_lab]
        if max_len > 1:
            cache = out.past_key_values
            cache.batch_repeat_interleave(n_lab)
            m2 = mask.repeat_interleave(n_lab, dim=0)
            n_real = m2.sum(-1, keepdim=True)                                          # real prompt tokens per sequence
            li = inp.repeat(b, 1)                                                      # [b*n_lab, max_len-1]
            attn = torch.cat([m2, torch.ones((b * n_lab, li.shape[1]), dtype=m2.dtype, device=device)], dim=1)
            lpos = n_real + torch.arange(li.shape[1], device=device).unsqueeze(0)
            out2 = model(input_ids=li, attention_mask=attn, position_ids=lpos, past_key_values=cache, use_cache=True)
            lp2 = torch.log_softmax(out2.logits.float(), dim=-1)                       # [b*n_lab, max_len-1, V]; position t predicts label token t+1
            tg = tgt.repeat(b, 1)[:, 1:]
            tok_lp = lp2.gather(-1, tg.unsqueeze(-1)).squeeze(-1)
            tok_lp = tok_lp * tmask.repeat(b, 1)[:, 1:]
            score = score + tok_lp.sum(-1).view(b, n_lab)
        logp[lo:lo + b] = score.double().cpu().numpy()
    return ScoreResult(list(spec.labels), logp.argmax(axis=1), _true_index(rows, spec), logp, set_sha=set_sha(rows, spec, tokenizer))


# ------------------------------------------------------------------------------------------------ the evaluation model instance
def snapshot_adapter(peft_model) -> Dict[str, torch.Tensor]:
    """CPU clone of the adapter state in the trainer's export format. The training model is only read."""
    from peft import get_peft_model_state_dict
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(peft_model).items()}


def adapter_digest(state: Dict[str, torch.Tensor]) -> str:
    from utils.serving_router import compute_adapter_state_digest
    return compute_adapter_state_digest(state)


class EvalModel:
    """A SEPARATE instance of the base model plus an adapter of the same shape, always in eval mode, never trained.
    Adapters are loaded with ``set_peft_model_state_dict`` (the exported keys have no ``.default.``, so a plain
    ``load_state_dict(strict=False)`` would silently load nothing) and the load is verified by digest."""

    def __init__(self, base_model, peft_config, tokenizer, spec: ScorerSpec, device) -> None:
        from peft import get_peft_model
        self.tokenizer, self.spec, self.device = tokenizer, spec, device
        self.model = get_peft_model(base_model, copy.deepcopy(peft_config))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.loaded_digest: Optional[str] = None

    def current_digest(self) -> str:
        from peft import get_peft_model_state_dict
        return adapter_digest(get_peft_model_state_dict(self.model))

    def load_adapter(self, state: Dict[str, torch.Tensor], expect_digest: Optional[str] = None) -> str:
        from peft import set_peft_model_state_dict
        want = expect_digest or adapter_digest(state)
        result = set_peft_model_state_dict(self.model, state)
        unexpected = list(getattr(result, "unexpected_keys", []) or [])
        self.model.eval()
        got = self.current_digest()
        if unexpected or got != want:
            raise AdapterLoadError(f"evaluation model does not hold the requested adapter (digest {got[:12]} != {want[:12]}; unexpected keys: {unexpected[:3]})")
        self.loaded_digest = got
        return got

    def score(self, rows: Sequence[Dict[str, Any]], batch_size: int = 32) -> ScoreResult:
        if self.model.training:
            raise RuntimeError("the evaluation model is in train mode (dropout would be active); refusing to score")
        if self.loaded_digest is not None and self.current_digest() != self.loaded_digest:
            raise AdapterLoadError("the evaluation model's adapter changed after it was loaded")
        return score_rows(self.model, self.tokenizer, rows, self.spec, self.device, batch_size=batch_size)
