"""Static fit estimator (WP-3.2): memory, FLOPs, disk and ETA from a model's ``config.json``. No weights are read.

The memory model is ``reference/memory_model.md`` turned into code and covered by tests against that document's worked
numbers. It is a SCREEN, not a verdict: the probe run replaces it, and every real run should append predicted vs
measured peak memory to the calibration log so the per-machine correction (``Calibration``) can be fitted.

    peak ~= 1.10 * (W + S + A + G) + overhead
      W  frozen base weights   S  LoRA state (fp32 param, grad, Adam m, v)   A  activations   G  logits (+fp32 upcast + grad)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from infinitune.catalog import load_catalog

GB = 1e9
BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "int8": 1.0, "nf4": 0.516,       # nf4 includes double-quant constants (QLoRA)
         "mlx4": 0.5625}                                                        # MLX 4-bit, group 64: fp16 scale + bias per group (4 + 32/64 bits)
UNGATED_TYPES = {"gpt2", "gpt_neox", "opt", "gptj", "bloom", "falcon"}            # non-SwiGLU MLP families
MOE_KEYS = ("num_local_experts", "num_experts", "n_routed_experts", "moe_intermediate_size")


class UnsupportedModel(ValueError):
    pass


@dataclass
class Arch:
    name: str
    params: float
    L: int
    h: int
    heads: int
    kv_heads: int
    inter: int
    vocab: int
    tied: bool
    gated_mlp: bool = True
    max_positions: Optional[int] = None
    source: str = "config"

    @property
    def head_dim(self) -> int:
        return self.h // self.heads

    @property
    def kv(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def emb_params(self) -> float:
        return self.vocab * self.h * (1 if self.tied else 2)

    def derived_params(self) -> float:
        attn = 2 * self.h * self.h + 2 * self.h * self.kv
        mlp = (3 if self.gated_mlp else 2) * self.h * self.inter
        return self.L * (attn + mlp) + self.emb_params


def arch_from_hf_config(cfg: Dict[str, Any], name: str = "", params: Optional[float] = None) -> Arch:
    """Build an ``Arch`` from a Hugging Face ``config.json`` dict. MoE and encoder-decoder models are refused clearly."""
    mt = str(cfg.get("model_type", ""))
    if any(k in cfg for k in MOE_KEYS):
        raise UnsupportedModel(f"{name or mt}: mixture-of-experts models are out of scope in v1 (expert memory is not modelled)")
    if cfg.get("is_encoder_decoder"):
        raise UnsupportedModel(f"{name or mt}: encoder-decoder models are not supported (causal LMs only)")
    def pick(*keys, default=None):
        for k in keys:
            if cfg.get(k) is not None:
                return cfg[k]
        return default
    h = pick("hidden_size", "n_embd", "d_model")
    L = pick("num_hidden_layers", "n_layer", "num_layers")
    heads = pick("num_attention_heads", "n_head")
    if not all((h, L, heads)):
        raise UnsupportedModel(f"{name or mt}: config.json lacks hidden size / layers / heads")
    kv = pick("num_key_value_heads", "num_kv_heads", default=heads)
    inter = pick("intermediate_size", "n_inner", "ffn_dim") or 4 * h
    vocab = pick("vocab_size")
    tied = bool(cfg.get("tie_word_embeddings", mt in ("gpt2", "gpt_neo", "opt")))
    a = Arch(name or str(cfg.get("_name_or_path", mt)), 0.0, int(L), int(h), int(heads), int(kv), int(inter), int(vocab), tied,
             gated_mlp=mt not in UNGATED_TYPES, max_positions=pick("max_position_embeddings", "n_positions", "n_ctx"))
    a.params = float(params) if params else a.derived_params()
    a.source = "config+size" if params else "config (parameter count derived from shapes)"
    return a


def arch_from_catalog(name: str) -> Arch:
    spec = load_catalog("model_catalog")["models"].get(name)
    if spec is None:
        raise KeyError(f"{name!r} is not in the model catalog")
    return Arch(name, float(spec["params"]), spec["layers"], spec["hidden"], spec["heads"], spec["kv_heads"], spec["intermediate"],
                spec["vocab"], bool(spec["tied_embeddings"]), gated_mlp=spec.get("mlp") != "gelu", source="catalog (not re-verified against Hub)")


def lora_params(a: Arch, r: int, targets: Any = "all-linear") -> Tuple[int, Dict[str, Tuple[int, int]]]:
    h, kv, i = a.h, a.kv, a.inter
    attn = {"q": (h, h), "k": (h, kv), "v": (h, kv), "o": (h, h)}
    mlp = {"gate": (h, i), "up": (h, i), "down": (i, h)} if a.gated_mlp else {"fc": (h, i), "proj": (i, h)}
    if targets == "all-linear":
        mods = {**attn, **mlp}
    else:                                       # name-based targets: map common aliases, fall back to attention q/v
        names = {str(t).lower() for t in targets}
        picked = {k: v for k, v in {**attn, **mlp}.items() if k in names or f"{k}_proj" in names}
        if {"c_attn"} & names:                  # GPT-2 fused qkv: one (h, 3h) matrix
            picked["c_attn"] = (h, 3 * h)
        if {"c_proj"} & names:
            picked["c_proj"] = (h, h)
        mods = picked or {k: attn[k] for k in ("q", "v")}
    return a.L * sum(r * (din + dout) for din, dout in mods.values()), mods


@dataclass
class Calibration:
    """Per-machine correction fitted from (predicted, measured) peaks: measured ~= scale * predicted + offset_gb."""
    scale: float = 1.0
    offset_gb: float = 0.0
    n: int = 0
    median_abs_error: Optional[float] = None

    def apply(self, total_bytes: float) -> float:
        return max(self.scale * total_bytes + self.offset_gb * GB, 0.0)

    @classmethod
    def fit(cls, pairs: Sequence[Tuple[float, float]]) -> "Calibration":
        """``pairs`` are (predicted_gb, measured_gb). Ratio fit (median) with no offset: robust with few points."""
        pairs = [(p, m) for p, m in pairs if p > 0 and m > 0]
        if not pairs:
            return cls()
        ratios = sorted(m / p for p, m in pairs)
        scale = ratios[len(ratios) // 2] if len(ratios) % 2 else (ratios[len(ratios) // 2 - 1] + ratios[len(ratios) // 2]) / 2
        errs = sorted(abs(scale * p - m) / m for p, m in pairs)
        return cls(scale=scale, n=len(pairs), median_abs_error=errs[len(errs) // 2])


def train_memory(a: Arch, *, base: str = "bf16", r: int = 16, targets: Any = "all-linear", seq: int = 512, mb: int = 1,
                 grad_ckpt: bool = True, logit_tokens: Optional[int] = None, lora_dropout: float = 0.05, device: str = "cuda",
                 calibration: Optional[Calibration] = None) -> Dict[str, float]:
    """Peak bytes for LoRA training with HF+PEFT execution. ``logit_tokens`` is the number of positions the lm_head sees
    per sequence (``seq`` by default; the response length with response-only logits)."""
    if base not in BYTES:
        raise ValueError(f"unknown precision {base!r}")
    act_bytes = 4.0 if base == "fp32" else 2.0
    nonemb = a.params - a.emb_params
    w = nonemb * BYTES[base] + a.emb_params * 2.0 if base in ("nf4", "mlx4") else a.params * BYTES[base]     # embeddings stay 16-bit (conservative)
    n_lora, mods = lora_params(a, r, targets)
    lora_state = n_lora * 16.0
    sb = seq * mb
    per_layer_full = sb * act_bytes * (5 * a.h + 2 * a.kv + (4 if a.gated_mlp else 2) * a.inter)
    if lora_dropout > 0:                         # dropout copies each adapted module's input
        per_layer_full += sb * act_bytes * sum(din for din, _ in mods.values())
    acts = (a.L * sb * a.h * act_bytes + per_layer_full) if grad_ckpt else a.L * per_layer_full
    lt = (logit_tokens if logit_tokens is not None else seq) * mb
    logits = lt * a.vocab * (act_bytes + 4 + 4)
    overhead = (0.6 if device == "cuda" else 0.45) * GB          # CPU: measured 0.39 GB resident after importing torch + transformers + peft
    total = (w + lora_state + acts + logits) * 1.10 + overhead
    out = dict(weights=w, lora_params=float(n_lora), lora_state=lora_state, activations=acts, logits=logits, overhead=overhead, total=total)
    if calibration and calibration.n:
        out["total_calibrated"] = calibration.apply(total)
    return out


def flops_per_token(a: Arch, seq: int, grad_ckpt: bool, response_only_fraction: Optional[float] = None) -> float:
    """Training FLOPs per token: forward 2P, input-gradient backward 2P, recompute +2P when checkpointing; attention 6*L*s*h.
    Response-only logits removes the lm_head share of forward/backward work for the unlabeled positions."""
    p = a.params - (a.emb_params if a.tied else a.emb_params / 2)       # embeddings are lookups, not matmuls (head matmul added back)
    head = a.vocab * a.h
    matmul_params = p + head
    mult = 6.0 if grad_ckpt else 4.0
    f = mult * matmul_params + 6.0 * a.L * seq * a.h
    if response_only_fraction is not None:
        f -= mult * head * (1.0 - response_only_fraction)
    return f


def eta_seconds(a: Arch, *, steps: int, tokens_per_step: int, seq: int, grad_ckpt: bool, matmul_tflops: float, mfu: float,
                response_fraction: Optional[float] = None) -> Dict[str, float]:
    """Range around the planning MFU (x0.6 to x1.5): an assumption until the probe measures a real step."""
    tokens = steps * tokens_per_step
    fpt = flops_per_token(a, seq, grad_ckpt, response_fraction)
    rate = matmul_tflops * 1e12 * mfu
    mid = tokens * fpt / rate
    return {"low": tokens * fpt / (matmul_tflops * 1e12 * mfu * 1.5), "mid": mid, "high": tokens * fpt / (matmul_tflops * 1e12 * mfu * 0.6),
            "tokens_per_s": rate / fpt, "flops_per_token": fpt}


def disk_estimate(a: Arch, *, base: str, r: int, targets: Any, retain: int = 3) -> Dict[str, float]:
    n_lora, _ = lora_params(a, r, targets)
    adapter = n_lora * 4.0                                                  # saved fp32
    return {"download_bytes": a.params * BYTES["bf16" if base in ("nf4", "int8", "mlx4") else base] if base != "fp32" else a.params * 2.0,
            "adapter_bytes": adapter, "checkpoint_bytes": adapter * 3.0, "checkpoints_total": adapter * 3.0 * retain}


def verdict(peak_bytes: float, usable_bytes: float, thresholds: Tuple[float, float] = (0.75, 0.95)) -> Tuple[str, float]:
    u = peak_bytes / usable_bytes if usable_bytes > 0 else float("inf")
    if u <= thresholds[0]:
        return "RUNS", u
    if u <= thresholds[1]:
        return "TIGHT", u
    return "WONT_RUN", u
