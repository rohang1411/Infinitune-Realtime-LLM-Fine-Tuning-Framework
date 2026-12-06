"""Loading the base model for training and evaluation, including 4-bit (nf4, "QLoRA") weights.

One function so that training and the benchmark's evaluation load the model the same way. nf4 needs a CUDA GPU and the ``bitsandbytes`` package; when either is
missing the error says so before any weights are downloaded. The CPU-testable parts (the quantisation settings, the refusal) are unit tested; the quantised load
itself has NOT been run on a GPU yet.
"""
from __future__ import annotations

import importlib.util
from typing import Any, Dict, Optional



def quantization_kwargs(compute_dtype) -> Dict[str, Any]:
    """The QLoRA recipe: 4-bit NormalFloat weights, double quantisation of the scaling constants, 16-bit compute."""
    from transformers import BitsAndBytesConfig
    return {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute_dtype)}


def require_nf4(device: str) -> None:
    from infinitune.train.executor import RunFailed
    if device != "cuda":
        raise RunFailed(f"4-bit (nf4) training needs a CUDA GPU, but the device is {device!r}. Use fp16/bf16 LoRA with a smaller model here.")
    if importlib.util.find_spec("bitsandbytes") is None:
        raise RunFailed("4-bit (nf4) training needs the 'bitsandbytes' package: python -m pip install bitsandbytes")


def load_base(name: str, revision: Optional[str], dtype, precision: str, device: str):
    """The base model on ``device``. For nf4 the weights are quantised while loading and placed on the GPU by the loader (a quantised model cannot be moved afterwards)."""
    from transformers import AutoModelForCausalLM
    if precision == "nf4":
        require_nf4(device)
        return AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=dtype, device_map={"": 0}, **quantization_kwargs(dtype))
    return AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=dtype).to(device)
