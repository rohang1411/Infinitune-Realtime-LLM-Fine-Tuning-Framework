"""Everything the trainer needs to run the gate, kept out of ``trainer.py`` so the disabled path stays a handful of ``if gate is None`` lines.

* ``build_gate``      read + verify the evaluation sets, build the SEPARATE evaluation model, return a GateController (or None when disabled)
* ``save_run_state`` / ``load_run_state``   the resume file written at every gate check (atomic; a torn write can never replace a good file)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from infinitune.streaming import pools as P
from infinitune.streaming import scoring as S
from infinitune.streaming.controller import GateConfigError, GateController, GateSettings, parse_gate_config

RUN_STATE = "run_state.pt"
RUN_STATE_VERSION = 1


def build_gate(config: Dict[str, Any], *, tokenizer, device, load_base: Callable[[], Any], lora_config, model_name: str, log=print) -> Optional[GateController]:
    out_default = os.path.join(config.get("project", {}).get("output_dir", "./output"), "gate")
    settings: GateSettings = parse_gate_config(config.get("gate"), default_out_dir=out_default)
    if not settings.enabled:
        return None
    manifest = P.verify_pool_manifest(settings.eval_sets_dir)            # any file changed after prep -> refuse to start
    d = Path(settings.eval_sets_dir)
    fresh, anchor, monitor = (P.read_jsonl(d / f"{n}.jsonl") for n in ("fresh", "anchor", "monitor"))
    labels = list(manifest["labels"])
    pre = config["preprocessing"]
    spec = S.ScorerSpec(labels=labels, prompt_template=pre["prompt_template"], response_template=pre.get("response_template", " {{ target }}"),
                        max_seq_length=int(config["model"].get("max_seq_length", 512)))
    S.label_token_ids(tokenizer, spec)                                    # raises on ambiguous labels before any training happens
    # Building the evaluation model draws random numbers (adapter init). Fork the generators so the training run's randomness is untouched.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        ev = S.EvalModel(load_base(), lora_config, tokenizer, spec, device)
    tmpl = hashlib.sha256(json.dumps([spec.prompt_template, spec.response_template, spec.max_seq_length], sort_keys=True).encode("utf-8")).hexdigest()
    log(f"Gate enabled: every {settings.every_k_steps} steps, policies={[ (p.name, p.type, p.publish) for p in settings.policies ]}, "
        f"sets fresh={len(fresh)} anchor={len(anchor)} monitor={len(monitor)}, out_dir={settings.out_dir}")
    return GateController(settings, spec, tokenizer, ev, fresh_rows=fresh, anchor_rows=anchor, monitor_rows=monitor, base_model=model_name,
                          template_hash=tmpl, log=log)


def _rng_state() -> Dict[str, Any]:
    st = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: Dict[str, Any]) -> None:
    torch.set_rng_state(st["torch"])
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    if "cuda" in st and torch.cuda.is_available() and len(st["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(st["cuda"])      # a different GPU count (new Colab machine): keep the fresh generators, the run is flagged as resumed anyway


def save_run_state(path: Any, *, model_state, optimizer, scheduler, scaler, counters: Dict[str, Any], gate: Optional[GateController]) -> None:
    payload = {"version": RUN_STATE_VERSION, "model_state": model_state, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
               "scaler": scaler.state_dict() if scaler is not None else None, "counters": counters, "rng": _rng_state(),
               "gate": gate.state_dict() if gate is not None else None}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)


def load_run_state(path: Any) -> Optional[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return None
    st = torch.load(p, map_location="cpu", weights_only=False)
    if st.get("version") != RUN_STATE_VERSION:
        raise GateConfigError(f"{p} has run-state version {st.get('version')}, expected {RUN_STATE_VERSION}; delete it to start fresh")
    return st


def restore_into(st: Dict[str, Any], *, model, optimizer, scheduler, scaler, gate: Optional[GateController]) -> Dict[str, Any]:
    from peft import set_peft_model_state_dict
    res = set_peft_model_state_dict(model, st["model_state"])
    if getattr(res, "unexpected_keys", None):
        raise GateConfigError(f"run state does not fit this model (unexpected keys {list(res.unexpected_keys)[:3]})")
    optimizer.load_state_dict(st["optimizer"])
    scheduler.load_state_dict(st["scheduler"])
    if scaler is not None and st.get("scaler"):
        scaler.load_state_dict(st["scaler"])
    if gate is not None and st.get("gate"):
        gate.load_state_dict(st["gate"])
        gate.truncate_logs_after(int(st["counters"]["optimization_step"]))
    _set_rng_state(st["rng"])
    return st["counters"]
