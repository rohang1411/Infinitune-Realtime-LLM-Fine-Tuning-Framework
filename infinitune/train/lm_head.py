"""Response-only lm_head (WP-1.9): apply the vocabulary projection only where the loss needs it.

For classification and short-answer tasks the response is 1 to 10 tokens of a several-hundred-token sequence, yet
the standard path materialises ``[batch, seq, vocab]`` logits (3 GB at seq 512, micro-batch 4, 150k vocabulary,
fp32 upcast and gradient included). This module runs the backbone to hidden states, gathers the positions whose
shifted label is not -100, and applies the lm_head and cross-entropy only there. The loss is mathematically the
same as the full path (mean over unmasked tokens); tests assert equality to 1e-5 on values and gradients.

``loss_fn`` returns ``None`` (never a wrong number) when the architecture cannot be handled, and the caller falls
back to the full-logits path. Models with logit scaling or soft-capping are handled explicitly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

IGNORE = -100


def _unwrap(model):
    """PEFT wrappers expose the underlying HF model; LoRA layers are injected in place so they stay active."""
    for attr in ("get_base_model",):
        fn = getattr(model, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    return model


def find_backbone(model) -> Optional[torch.nn.Module]:
    m = _unwrap(model)
    prefix = getattr(m, "base_model_prefix", "")
    if prefix and hasattr(m, prefix) and isinstance(getattr(m, prefix), torch.nn.Module):
        return getattr(m, prefix)
    for name in ("model", "transformer", "gpt_neox", "backbone"):
        sub = getattr(m, name, None)
        if isinstance(sub, torch.nn.Module):
            return sub
    return None


def supports_response_only(model) -> Tuple[bool, str]:
    m = _unwrap(model)
    if find_backbone(m) is None:
        return False, "no recognisable backbone module"
    head = m.get_output_embeddings() if hasattr(m, "get_output_embeddings") else None
    if head is None:
        return False, "no output embedding (lm_head)"
    cfg = getattr(m, "config", None)
    if getattr(cfg, "final_logit_softcapping", None) is None and getattr(cfg, "logit_scale", None) in (None, 1.0, 1):
        return True, "ok"
    return True, "ok (with logit scaling/soft-capping applied)"


def _postprocess_logits(m, logits: torch.Tensor) -> torch.Tensor:
    cfg = getattr(m, "config", None)
    scale = getattr(cfg, "logit_scale", None)
    if scale not in (None, 1.0, 1):
        logits = logits * scale
    cap = getattr(cfg, "final_logit_softcapping", None)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits


def response_only_loss(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor,
                       return_count: bool = False):
    """Mean cross-entropy over labeled positions, with the lm_head applied to those positions only."""
    ok, why = supports_response_only(model)
    if not ok:
        return None
    m = _unwrap(model)
    backbone = find_backbone(m)
    out = backbone(input_ids=input_ids, attention_mask=attention_mask)
    hidden = out[0] if not hasattr(out, "last_hidden_state") else out.last_hidden_state
    shift_labels = labels[:, 1:]
    mask = shift_labels != IGNORE
    n = int(mask.sum())
    if n == 0:
        zero = hidden.sum() * 0.0                     # keeps the graph alive, contributes no gradient signal
        return (zero, 0) if return_count else zero
    h = hidden[:, :-1][mask]                          # [N, H]
    logits = _postprocess_logits(m, m.get_output_embeddings()(h))
    loss = F.cross_entropy(logits.float(), shift_labels[mask], reduction="mean")
    return (loss, n) if return_count else loss


def full_loss(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Reference path: full logits, the loss HF computes."""
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    return out.loss


def choose_response_only(mode: str, labeled_fraction: float, supported: bool) -> bool:
    """``auto`` turns it on when under a third of positions carry loss; ``on`` demands support; ``off`` never."""
    if mode == "off":
        return False
    if mode == "on":
        if not supported:
            raise RuntimeError("response_only_logits=on but this model cannot expose hidden states; use 'auto' or 'off'")
        return True
    return supported and labeled_fraction < 0.33


def sequence_logps(model, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Sum of log-probabilities of labeled tokens per sequence (used by preference objectives)."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1].float()
    tgt = labels[:, 1:]
    mask = tgt != IGNORE
    logp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (logp * mask).sum(-1), mask.sum(-1)
