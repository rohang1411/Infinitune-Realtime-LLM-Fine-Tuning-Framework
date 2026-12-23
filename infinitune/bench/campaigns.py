"""Named batches of benchmark runs, so one Colab session can do a whole body of work and a disconnect only costs the run in progress.

A campaign is an ordered list of ``Item(preset, seed, overrides)``. Order is priority: the most valuable runs come first, so a session that ends early
still has the important ones. A finished item (same result version) is skipped when the campaign is started again.

Time per item is the MEASURED wall time of the first T4 run (see reports/RESULTS.md) plus about 30% for the few-shot baseline's longer prompts; it is
an estimate for planning only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

DEFAULT_PRESETS = ("imdb-distilgpt2", "e2e-gpt2-medium", "alpaca-qwen0.5b", "gsm8k-qwen0.5b")        # cheapest first
EST_MIN = {"imdb-distilgpt2": 9, "e2e-gpt2-medium": 10, "alpaca-qwen0.5b": 7, "gsm8k-qwen0.5b": 24,
           "gsm8k-qwen1.5b": 45, "gsm8k-qwen3b-qlora": 55, "gsm8k-qwen7b-qlora": 120}       # the last three are GUESSES: those presets have not been run


@dataclass(frozen=True)
class Item:
    preset: str
    seed: int = 42
    overrides: Dict[str, Any] = field(default_factory=dict)

    @property
    def est_minutes(self) -> int:
        return EST_MIN.get(self.preset, 20)

    def label(self) -> str:
        return self.preset + (f" seed={self.seed}" if self.seed != 42 else "") + ("".join(f" {k}={v}" for k, v in sorted(self.overrides.items())))


def _core() -> List[Item]:
    """Default settings, seed 42, every preset, with the fair few-shot baseline and the corrected scorer (replaces the first T4 run's numbers)."""
    return [Item(p) for p in DEFAULT_PRESETS]


def _seeds() -> List[Item]:
    """Two more training seeds per preset: the spread across seeds is the training variance the single-seed confidence intervals do not include."""
    return [Item(p, s) for s in (43, 44) for p in DEFAULT_PRESETS]


def _ablations() -> List[Item]:
    """One setting at a time on the two cheap presets that have a generation metric (E2E) and a classification metric (IMDb), seed 42."""
    out = [Item("e2e-gpt2-medium", 42, {"lora_r": r}) for r in (4, 64)]
    out += [Item("e2e-gpt2-medium", 42, {"learning_rate": lr}) for lr in (1e-4, 1e-3)]
    out += [Item("e2e-gpt2-medium", 42, {"label_masking": False}), Item("e2e-gpt2-medium", 42, {"max_steps": 300}), Item("e2e-gpt2-medium", 42, {"max_steps": 1200})]
    out += [Item("imdb-distilgpt2", 42, {"lora_r": r}) for r in (4, 64)]
    out += [Item("imdb-distilgpt2", 42, {"learning_rate": lr}) for lr in (1e-4, 1e-3)]
    out += [Item("imdb-distilgpt2", 42, {"max_steps": 300})]
    return out


def _qlora() -> List[Item]:
    """4-bit QLoRA on models too big for fp16 LoRA on a 15 GB T4. Run after core; each needs its own session. UNTESTED on a GPU."""
    return [Item("gsm8k-qwen3b-qlora"), Item("gsm8k-qwen7b-qlora")]


def _scale() -> List[Item]:
    """Test 6 (larger models): Qwen2.5-1.5B with LoRA, then Qwen2.5-3B with 4-bit QLoRA, on GSM8K with the fair 4-shot baseline. Each result records the
    fit checker's predicted peak next to the measured one. Run on an L4 (24 GB) after ``cred-gsm8k`` has checked the GSM8K scorer. UNTESTED on a GPU."""
    return [Item("gsm8k-qwen1.5b"), Item("gsm8k-qwen3b-qlora")]


CAMPAIGNS = {"core": _core, "seeds": _seeds, "ablations": _ablations, "qlora": _qlora, "scale": _scale}


def get_campaign(name: str) -> List[Item]:
    if name not in CAMPAIGNS:
        raise KeyError(f"unknown campaign {name!r}; available: {', '.join(CAMPAIGNS)}")
    return CAMPAIGNS[name]()


def total_minutes(items: List[Item]) -> int:
    return sum(i.est_minutes for i in items)
