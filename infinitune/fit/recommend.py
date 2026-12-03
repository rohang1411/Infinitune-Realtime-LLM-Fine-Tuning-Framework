"""Recommend for me (WP-3.10): start from the machine, the data and the time budget, and offer only models that fit.

Ranking is by parameter count within the set that fits, which is a PROXY for quality (larger models of the same family
usually score higher on the same task); the output says so. A recommendation is a starting point, not a measured result:
the probe and the first eval decide.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from infinitune.catalog import load_catalog
from infinitune.fit.advisor import Settings, advise
from infinitune.fit.doctor import Machine
from infinitune.fit.estimator import arch_from_catalog

PROXY_NOTE = "ranked by parameter count within what fits: a proxy for expected quality, not a measurement"


def _base_for(machine: Machine) -> str:
    d = machine.device
    if d.kind in ("cuda", "mps", "xpu"):
        return "bf16" if d.bf16 else ("fp16" if d.kind == "cuda" else "fp32")
    return "fp32"


def recommend(machine: Machine, *, profile: Optional[Dict[str, Any]] = None, budget_hours: float = 8.0, steps: int = 1000, max_seq_length: int = 512,
              allow_gated: bool = False, hf_token_valid: Optional[bool] = None, limit: int = 5) -> Dict[str, Any]:
    profile = profile or {}
    p99 = profile.get("p99_tokens")
    seq = min(max_seq_length, max(64, int(math.ceil(p99 / 64.0) * 64))) if p99 else max_seq_length
    ok: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    for name, spec in load_catalog("model_catalog")["models"].items():
        if spec.get("role", "").startswith("test"):
            continue
        if spec.get("license_gate") and not (allow_gated or hf_token_valid or machine.hf_token_present):
            excluded.append({"model": name, "why": "gated model: needs a Hugging Face token and an accepted license"})
            continue
        arch = arch_from_catalog(name)
        best = None
        for mb in (8, 4, 2, 1):                                   # largest micro-batch that still runs: more throughput for the same memory class
            s = Settings(model=name, base=_base_for(machine), seq=seq, mb=mb, grad_accum=max(1, 16 // mb), grad_ckpt=True, response_only=bool(profile.get("response_tokens_max")),
                         response_tokens=profile.get("response_tokens_max"), steps=steps)
            adv = advise(arch, s, machine, data=profile, budget_hours=budget_hours, model_meta=spec, hf_token_valid=hf_token_valid)
            if adv.verdict == "RUNS":
                best = (mb, adv)
                break
            if best is None or adv.peak_bytes < best[1].peak_bytes:
                best = (mb, adv)
        mb, adv = best
        if adv.verdict in ("RUNS", "TIGHT"):
            ok.append({"model": name, "params": arch.params, "micro_batch": mb, "verdict": adv.verdict, "peak_gb": round(adv.peak_bytes / 1e9, 2),
                       "usable_gb": round(adv.usable_bytes / 1e9, 2), "eta_hours": (adv.eta or {}).get("hours_mid"), "eta_known": adv.eta is not None,
                       "settings": {"max_seq_length": seq, "batch_size": mb, "gradient_checkpointing": True, "precision": adv.effective["base"]}, "role": spec.get("role", "")})
        else:
            excluded.append({"model": name, "why": adv.headline})
    ok.sort(key=lambda r: (r["verdict"] != "RUNS", -r["params"]))
    suggestions: List[str] = []
    if profile.get("n_classes") and profile["n_classes"] > 50:
        suggestions.append(f"{profile['n_classes']} classes: a classification-head objective avoids generating the label as text (one forward pass, no generation).")
    if not ok:
        suggestions.append("Nothing in the catalog fits this machine. Options: free memory, use a what-if machine (Colab) with `check --machine`, or add a smaller model.")
    return {"recommended": ok[:limit], "excluded": excluded, "ranking": PROXY_NOTE, "suggestions": suggestions, "assumed_steps": steps, "budget_hours": budget_hours}
