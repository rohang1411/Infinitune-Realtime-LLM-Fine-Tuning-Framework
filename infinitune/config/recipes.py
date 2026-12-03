"""Recipes: starting configs for common tasks, and default hyperparameters with their sources.

A recipe is a PARTIAL config. ``apply_recipe`` layers it under the user's own values, so anything the user sets wins. Hyperparameter
defaults are heuristics from published practice, labelled as such; nothing here was tuned on this system's own data.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from infinitune.config.resolve import deep_merge

RECIPE_DIR = Path(__file__).resolve().parent.parent / "recipes"


@lru_cache(maxsize=None)
def _load(name: str) -> Dict[str, Any]:
    p = RECIPE_DIR / f"{name}.yaml"
    if not p.is_file():
        raise KeyError(f"unknown recipe {name!r}; available: {', '.join(list_recipes())}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def list_recipes() -> List[str]:
    return sorted(p.stem for p in RECIPE_DIR.glob("*.yaml"))


def describe(name: str) -> Dict[str, Any]:
    r = _load(name)
    return {"name": name, "description": r["description"], "needs": r.get("needs", {})}


def apply_recipe(name: str, *, model: str, dataset: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = {"schema_version": 2, "model": {"name": model}, "dataset": {"name": dataset}}
    merged = deep_merge(base, yaml.safe_load(yaml.safe_dump(_load(name)["config"])))
    return deep_merge(merged, overrides or {})


def default_hparams(*, params: float, n_examples: int, effective_batch: int = 16, objective: str = "sft", quantized: bool = False) -> Dict[str, Any]:
    """Heuristic defaults, each with a stated basis and confidence. ``params`` is the base model's parameter count."""
    out: Dict[str, Any] = {}
    big = params >= 20e9
    out["lora.r"] = {"value": 16, "basis": "16 to 32 is the common default for LoRA on all linear layers (plan reference: LoRA Without Regret)", "confidence": "heuristic"}
    out["lora.alpha"] = {"value": 2 * out["lora.r"]["value"], "basis": "alpha = 2r keeps the adapter scale near 2", "confidence": "heuristic"}
    lr = 5e-5 if objective in ("dpo", "orpo", "kto") else (1e-4 if big else 2e-4)
    if quantized and objective not in ("dpo", "orpo", "kto"):
        lr = 1e-4 if big else 2e-4
    out["training.learning_rate"] = {"value": lr, "basis": "QLoRA used 2e-4 up to 13B and 1e-4 above; preference objectives use a lower rate", "confidence": "heuristic"}
    epochs = 1 if n_examples > 50_000 else (2 if n_examples > 10_000 else (3 if n_examples >= 1_000 else 5))
    if n_examples < 200:
        epochs = min(epochs, 3)                                       # very small data overfits quickly
    steps = max(1, math.ceil(n_examples * epochs / max(1, effective_batch)))
    out["training.max_steps"] = {"value": steps, "basis": f"{epochs} epoch(s) over {n_examples} examples at effective batch {effective_batch}", "confidence": "heuristic"}
    out["training.lr_scheduler.warmup_steps"] = {"value": max(1, round(0.05 * steps)), "basis": "5% of steps", "confidence": "heuristic"}
    notes = []
    if n_examples < 200:
        notes.append("fewer than 200 examples: expect high variance; use k-fold evaluation and watch for overfitting")
    if n_examples >= 1_000 and steps > 3 * n_examples / max(1, effective_batch):
        notes.append("long run: check the loss curve and stop at the plateau instead of using every step")
    out["notes"] = notes
    return out
