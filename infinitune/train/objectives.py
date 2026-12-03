"""Objectives as plugins (WP-1.10): ``sft``, ``cpt``, ``classification``, ``dpo``, ``orpo``, ``kto``.

An objective turns canonical records into ``Encoded`` examples (``encode``) and a batch into a scalar loss
(``loss``). The loss math for the preference objectives is implemented here (a few lines each, unit-tested) rather
than imported, so behaviour does not drift with a trainer library's API; TRL remains an optional alternative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from infinitune.data.templates import IGNORE, Encoded, TemplateEngine, pad_batch
from infinitune.train.lm_head import choose_response_only, full_loss, response_only_loss, sequence_logps, supports_response_only

REGISTRY: Dict[str, "type[Objective]"] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        REGISTRY[name] = cls
        return cls
    return deco


def get_objective(name: str, **kw: Any) -> "Objective":
    if name not in REGISTRY:
        raise KeyError(f"unknown objective {name!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[name](**kw)


class Objective:
    name = "base"
    canonical: Sequence[str] = ()

    def __init__(self, response_only: str = "auto", pad_id: int = 0):
        self.response_only_mode = response_only
        self.pad_id = pad_id
        self.last_path: Optional[str] = None          # 'response_only' | 'full', recorded for the run manifest

    def encode(self, engine: TemplateEngine, record: Dict[str, Any], **opts: Any) -> Encoded:
        raise NotImplementedError

    def collate(self, encoded: Sequence[Encoded]) -> Dict[str, Any]:
        return pad_batch(encoded, self.pad_id)

    def loss(self, model, batch: Dict[str, Any]) -> torch.Tensor:
        raise NotImplementedError


class _TokenLoss(Objective):
    """Shared by every objective whose loss is next-token cross-entropy over unmasked labels."""

    def loss(self, model, batch: Dict[str, Any]) -> torch.Tensor:
        ids, att, lab = batch["input_ids"], batch["attention_mask"], batch["labels"]
        labeled = float((lab[:, 1:] != IGNORE).sum()) / max(float(att[:, 1:].sum()), 1.0)
        supported, _ = supports_response_only(model)
        if choose_response_only(self.response_only_mode, labeled, supported):
            out = response_only_loss(model, ids, att, lab)
            if out is not None:
                self.last_path = "response_only"
                return out
        self.last_path = "full"
        return full_loss(model, ids, att, lab)


@register("sft")
class SFT(_TokenLoss):
    canonical = ("prompt_completion", "conversational")

    def encode(self, engine: TemplateEngine, record: Dict[str, Any], **opts: Any) -> Encoded:
        if "messages" in record:
            return engine.encode_messages(record["messages"])
        return engine.encode_prompt_completion(record["prompt"], record["completion"])


@register("cpt")
class CPT(_TokenLoss):
    canonical = ("language_modeling",)

    def encode(self, engine: TemplateEngine, record: Dict[str, Any], **opts: Any) -> Encoded:
        return engine.encode_text(record["text"])


@register("classification")
class Classification(_TokenLoss):
    canonical = ("classification",)

    def __init__(self, prompt_template: Optional[str] = None, response_template: Optional[str] = None, **kw: Any):
        super().__init__(**kw)
        self.prompt_template, self.response_template = prompt_template, response_template

    def encode(self, engine: TemplateEngine, record: Dict[str, Any], **opts: Any) -> Encoded:
        kw = {}
        if self.prompt_template:
            kw["prompt_template"] = self.prompt_template
        if self.response_template:
            kw["response_template"] = self.response_template
        return engine.encode_classification(record, **kw)


# ------------------------------------------------------------------ preference objectives

def _pair_examples(engine: TemplateEngine, record: Dict[str, Any]):
    p, c, r = record["prompt"], record["chosen"], record["rejected"]
    if isinstance(c, list):                              # conversational preference: prompt turns + final assistant answer
        base = p if isinstance(p, list) else []
        return engine.encode_messages(base + c), engine.encode_messages(base + r)
    return engine.encode_prompt_completion(p, c), engine.encode_prompt_completion(p, r)


def dpo_loss(pi_c, pi_r, ref_c, ref_r, beta: float = 0.1) -> torch.Tensor:
    """Sigmoid DPO (Rafailov et al., 2023)."""
    logits = (pi_c - pi_r) - (ref_c - ref_r)
    return -F.logsigmoid(beta * logits).mean()


def orpo_loss(avg_c, avg_r, nll_c, lam: float = 0.1) -> torch.Tensor:
    """ORPO (Hong et al., 2024): SFT on chosen plus a log-odds-ratio penalty; no reference model."""
    def log_odds(avg):
        p = torch.exp(avg).clamp(max=1 - 1e-6)
        return avg - torch.log1p(-p)
    ratio = log_odds(avg_c) - log_odds(avg_r)
    return (nll_c - lam * F.logsigmoid(ratio)).mean()


def kto_loss(pi, ref, desirable: torch.Tensor, beta: float = 0.1, lam_d: float = 1.0, lam_u: float = 1.0) -> torch.Tensor:
    """KTO (Ethayarajh et al., 2024) with a batch KL estimate (mean log-ratio, clamped at 0, detached)."""
    r = pi - ref
    z = r.detach().mean().clamp(min=0)
    loss_d = lam_d * (1 - torch.sigmoid(beta * (r - z)))
    loss_u = lam_u * (1 - torch.sigmoid(beta * (z - r)))
    return torch.where(desirable, loss_d, loss_u).mean()


class _RefMixin:
    @staticmethod
    def _ref_logps(model, batch):
        ctx = model.disable_adapter() if hasattr(model, "disable_adapter") else _NullCtx()
        with ctx, torch.no_grad():
            return sequence_logps(model, batch["input_ids"], batch["attention_mask"], batch["labels"])[0]


class _NullCtx:
    def __enter__(self): return self
    def __exit__(self, *a): return False


@register("dpo")
class DPO(Objective, _RefMixin):
    canonical = ("preference",)

    def __init__(self, beta: float = 0.1, **kw: Any):
        super().__init__(**kw)
        self.beta = beta

    def encode(self, engine: TemplateEngine, record: Dict[str, Any], **opts: Any) -> Encoded:
        raise TypeError("preference objectives encode pairs; call encode_pair")

    def encode_pair(self, engine: TemplateEngine, record: Dict[str, Any]):
        return _pair_examples(engine, record)

    def collate_pairs(self, pairs: Sequence[tuple]) -> Dict[str, Any]:
        enc = [c for c, _ in pairs] + [r for _, r in pairs]
        b = pad_batch(enc, self.pad_id)
        b["n_pairs"] = len(pairs)
        return b

    def loss(self, model, batch: Dict[str, Any]) -> torch.Tensor:
        n = batch["n_pairs"]
        pi, _ = sequence_logps(model, batch["input_ids"], batch["attention_mask"], batch["labels"])
        ref = self._ref_logps(model, batch)
        self.last_path = "full"
        return dpo_loss(pi[:n], pi[n:], ref[:n], ref[n:], self.beta)


@register("orpo")
class ORPO(DPO):
    def __init__(self, lam: float = 0.1, **kw: Any):
        super().__init__(**kw)
        self.lam = lam

    def loss(self, model, batch: Dict[str, Any]) -> torch.Tensor:
        n = batch["n_pairs"]
        pi, cnt = sequence_logps(model, batch["input_ids"], batch["attention_mask"], batch["labels"])
        avg = pi / cnt.clamp(min=1)
        self.last_path = "full"
        return orpo_loss(avg[:n], avg[n:], -avg[:n], self.lam)


@register("kto")
class KTO(Objective, _RefMixin):
    canonical = ("unpaired_preference",)

    def __init__(self, beta: float = 0.1, **kw: Any):
        super().__init__(**kw)
        self.beta = beta

    def encode(self, engine: TemplateEngine, record: Dict[str, Any], **opts: Any) -> Encoded:
        p, c = record["prompt"], record["completion"]
        enc = engine.encode_messages(p + c) if isinstance(c, list) else engine.encode_prompt_completion(p, c)
        enc.desirable = bool(record["label"])                       # type: ignore[attr-defined]
        return enc

    def collate(self, encoded: Sequence[Encoded]) -> Dict[str, Any]:
        b = pad_batch(encoded, self.pad_id)
        b["desirable"] = torch.tensor([bool(getattr(e, "desirable", True)) for e in encoded])
        return b

    def loss(self, model, batch: Dict[str, Any]) -> torch.Tensor:
        pi, _ = sequence_logps(model, batch["input_ids"], batch["attention_mask"], batch["labels"])
        ref = self._ref_logps(model, batch)
        self.last_path = "full"
        return kto_loss(pi, ref, batch["desirable"], self.beta)
