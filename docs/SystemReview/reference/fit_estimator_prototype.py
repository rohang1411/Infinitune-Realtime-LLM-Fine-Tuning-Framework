"""Prototype of the static fit estimator described in memory_model.md.

Reference only: this is the formula the plan's WP-3.2 turns into a tested module.
Static estimates are a first screen; the probe run (2 real steps) is the verdict.
Run: python fit_estimator_prototype.py
"""
from dataclasses import dataclass

GB = 1e9

@dataclass
class Arch:
    name: str
    params: float      # total params
    L: int             # layers
    h: int             # hidden size
    heads: int
    kv_heads: int
    inter: int         # MLP intermediate size
    vocab: int
    tied: bool         # tied input/output embeddings
    gated_mlp: bool = True  # SwiGLU (gate+up+down) vs GPT-2 style (fc+proj)

    @property
    def head_dim(self): return self.h // self.heads
    @property
    def kv(self): return self.kv_heads * self.head_dim
    @property
    def emb_params(self): return self.vocab * self.h * (1 if self.tied else 2)

BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "int8": 1.0, "nf4": 0.516}  # nf4 incl. double-quant constants (QLoRA)

def lora_params(a: Arch, r: int, targets="all-linear"):
    h, kv, i = a.h, a.kv, a.inter
    attn = {"q": (h, h), "k": (h, kv), "v": (h, kv), "o": (h, h)}
    mlp = {"gate": (h, i), "up": (h, i), "down": (i, h)} if a.gated_mlp else {"fc": (h, i), "proj": (i, h)}
    mods = {**attn, **mlp} if targets == "all-linear" else {k: attn[k] for k in ("q", "v")}
    return a.L * sum(r * (din + dout) for din, dout in mods.values()), mods

def train_memory(a: Arch, *, base="bf16", r=16, targets="all-linear", seq=512, mb=1,
                 grad_ckpt=True, logit_tokens=None, lora_dropout=0.05, device="cuda"):
    """Peak bytes for LoRA training with HF+PEFT style execution. Returns dict of parts."""
    act_bytes = 4.0 if base == "fp32" else 2.0
    nonemb = a.params - a.emb_params
    if base == "nf4":   # embeddings/lm_head stay 16-bit under bitsandbytes 4-bit
        w = nonemb * BYTES["nf4"] + a.emb_params * 2.0
    else:
        w = a.params * BYTES[base]
    n_lora, mods = lora_params(a, r, targets)
    lora_state = n_lora * 16.0               # fp32 param + grad + AdamW m, v
    sb = seq * mb
    per_layer_full = sb * act_bytes * (5 * a.h + 2 * a.kv + (4 if a.gated_mlp else 2) * a.inter)
    if lora_dropout > 0:                      # dropout makes a copy of each adapted module's input
        per_layer_full += sb * act_bytes * sum(din for din, _ in mods.values()) / 1.0
    if grad_ckpt:
        acts = a.L * sb * a.h * act_bytes + per_layer_full   # stored layer inputs + one recomputed layer
    else:
        acts = a.L * per_layer_full
    lt = (logit_tokens if logit_tokens is not None else seq) * mb
    logits = lt * a.vocab * (act_bytes + 4 + 4)   # model-dtype logits + fp32 upcast + grad
    overhead = (0.6 * GB if device == "cuda" else 0.3 * GB)  # context/workspace; calibrate per machine
    total = (w + lora_state + acts + logits) * 1.10 + overhead  # 10% allocator fragmentation
    return dict(weights=w, lora_params=n_lora, lora_state=lora_state, activations=acts,
                logits=logits, overhead=overhead, total=total)

def verdict(total, usable):
    u = total / usable
    if u <= 0.75: return "RUNS", u
    if u <= 0.95: return "TIGHT", u
    return "WONT_FIT", u

CATALOG = {
    "distilgpt2":        Arch("distilgpt2", 82e6, 6, 768, 12, 12, 3072, 50257, True, gated_mlp=False),
    "gpt2-medium":       Arch("gpt2-medium", 355e6, 24, 1024, 16, 16, 4096, 50257, True, gated_mlp=False),
    "Qwen2.5-0.5B":      Arch("Qwen2.5-0.5B", 494e6, 24, 896, 14, 2, 4864, 151936, True),
    "Qwen2.5-1.5B":      Arch("Qwen2.5-1.5B", 1.54e9, 28, 1536, 12, 2, 8960, 151936, True),
    "Qwen2.5-3B":        Arch("Qwen2.5-3B", 3.09e9, 36, 2048, 16, 2, 11008, 151936, True),
    "Qwen2.5-7B":        Arch("Qwen2.5-7B", 7.62e9, 28, 3584, 28, 4, 18944, 152064, False),
    "Llama-3.1-8B":      Arch("Llama-3.1-8B", 8.03e9, 32, 4096, 32, 8, 14336, 128256, False),
}

if __name__ == "__main__":
    print("Llama-3.1-8B, seq 2048, mb 1, r16 all-linear, grad ckpt, dropout 0")
    for base in ("bf16", "nf4"):
        m = train_memory(CATALOG["Llama-3.1-8B"], base=base, seq=2048, lora_dropout=0)
        m2 = train_memory(CATALOG["Llama-3.1-8B"], base=base, seq=2048, lora_dropout=0, logit_tokens=256)
        print(f"  {base}: total {m['total']/GB:5.1f} GB (logits {m['logits']/GB:.2f}); "
              f"response-only logits(256 tok): {m2['total']/GB:5.1f} GB")
    print("\nRun10-like IMDb config: seq 512, mb 4, r16, response = 2 tokens")
    for name in ("distilgpt2", "Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B"):
        a = CATALOG[name]
        for base, gc in (("fp32", False), ("bf16", False), ("bf16", True), ("nf4", True)):
            full = train_memory(a, base=base, seq=512, mb=4, grad_ckpt=gc)
            ro = train_memory(a, base=base, seq=512, mb=4, grad_ckpt=gc, logit_tokens=2)
            print(f"  {name:13s} {base:4s} gc={int(gc)}  total {full['total']/GB:5.2f} GB "
                  f"[w {full['weights']/GB:.2f} act {full['activations']/GB:.2f} logits {full['logits']/GB:.2f}]"
                  f"  -> response-only logits {ro['total']/GB:5.2f} GB")
