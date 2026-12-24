"""Benchmark presets: model + dataset + objective + budget for one task. ``--quick`` shrinks any preset to a few minutes."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Preset:
    id: str
    title: str
    task: str                           # imdb | yelp | gsm8k | e2e | alpaca
    model: str
    objective: str                      # classification | sft
    max_seq_length: int
    max_steps: int
    batch_size: int
    grad_accum: int
    learning_rate: float
    eval_rows: int
    max_new_tokens: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    gradient_checkpointing: bool = False
    train_rows: Optional[int] = None    # default: exactly the rows the steps will consume (no wasted loading/tokenising)
    precision: Optional[str] = None     # None = auto (fp16 on a T4); "nf4" = 4-bit QLoRA (CUDA + bitsandbytes)
    label_masking: bool = True          # loss on the response only (False = loss on the prompt too; an ablation)
    lora_dropout: float = 0.05
    few_shot_k: int = 0                 # examples shown to the UNTUNED base model as a fair baseline (taken from the training rows, never the evaluation rows)
    few_shot_max_chars: int = 600       # long inputs in the examples are cut to this many characters
    num_beams: int = 1                  # 1 = greedy decoding (every older preset); >1 = beam search
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    eval_split: str = "validation"      # e2e: which upstream split is scored; "original:test" = train and test on the original challenge data, for the paper comparison (no new field: it would change every preset's hash)
    unique_mr: bool = False             # e2e: one evaluation row per distinct meaning representation, carrying ALL its references (the way the task is scored officially)
    lora_targets: Optional[tuple] = None  # None = the executor's default (all linear layers); a tuple names the modules to adapt
    est_minutes_t4: str = "not measured"
    notes: str = ""

    @property
    def rows_needed(self) -> int:
        return self.train_rows or self.max_steps * self.batch_size * self.grad_accum


PRESETS: Dict[str, Preset] = {p.id: p for p in [
    Preset("imdb-distilgpt2", "IMDb sentiment, DistilGPT-2 + LoRA", "imdb", "distilgpt2", "classification", 512, 1000, 8, 2, 3e-4, 1000, 6,
           few_shot_k=4, few_shot_max_chars=300, est_minutes_t4="MEASURED 6.7 min on a T4 (first run, before the few-shot baseline was added)", notes="Binary label generated as a word; metrics: accuracy, macro-F1, MCC with Wilson CI; base vs tuned on the same 1,000 test reviews."),
    Preset("yelp-distilgpt2", "Yelp polarity sentiment, DistilGPT-2 + LoRA", "yelp", "distilgpt2", "classification", 512, 1000, 8, 2, 3e-4, 1000, 6,
           few_shot_k=4, few_shot_max_chars=300, est_minutes_t4="NOT MEASURED (same shape as the IMDb preset)", notes="Second binary-sentiment dataset, used for the gate operating curve (credibility test 4); not part of the benchmark campaigns."),
    Preset("gsm8k-qwen0.5b", "GSM8K math word problems, Qwen2.5-0.5B + LoRA", "gsm8k", "Qwen/Qwen2.5-0.5B", "sft", 512, 400, 4, 4, 2e-4, 300, 256,
           few_shot_k=4, est_minutes_t4="MEASURED 18.6 min on a T4 (first run, before the few-shot baseline was added)", notes="Exact numeric answer after the reasoning; 300 test problems, greedy decoding."),
    Preset("gsm8k-qwen1.5b", "GSM8K math word problems, Qwen2.5-1.5B + LoRA", "gsm8k", "Qwen/Qwen2.5-1.5B", "sft", 512, 300, 2, 8, 2e-4, 300, 256,
           gradient_checkpointing=True, few_shot_k=4, est_minutes_t4="ESTIMATE 60-100 (not measured); may not fit a free session with the 0.5B run",
           notes="Same protocol as the 0.5B preset with a larger model; gradient checkpointing keeps it inside 15 GB."),
    Preset("e2e-gpt2-medium", "E2E NLG restaurant descriptions, GPT-2 medium + LoRA", "e2e", "gpt2-medium", "sft", 160, 600, 16, 1, 3e-4, 400, 80,
           few_shot_k=3, est_minutes_t4="MEASURED 7.8 min on a T4 (first run, before the few-shot baseline was added)", notes="Meaning representation to text; single-reference BLEU/ROUGE-L/chrF plus a simple slot-value check on 400 validation inputs."),
    Preset("e2e-lora-paper", "E2E NLG, GPT-2 medium + LoRA, the LoRA paper's recipe (reproduction attempt)", "e2e", "gpt2-medium", "sft", 160, 13144, 16, 1, 2e-4, 0, 80,
           lora_r=4, lora_alpha=32, lora_dropout=0.1, lora_targets=("c_attn",), num_beams=10, length_penalty=0.8, no_repeat_ngram_size=4, eval_split="original:test", unique_mr=True,
           est_minutes_t4="about 60 min on an L4 (measured on the cleaned corpus, which has more test inputs); longer on a T4",
           notes="Original E2E challenge data, not the cleaned GEM copy. 5 epochs over all 42,061 training pairs (13,144 steps of 16), r=4, alpha 32, lr 2e-4, beam search 10, length penalty 0.8, no-repeat-ngram 4, scored on the 630 test inputs "
                 "with all their references. Differences from the paper (batch 16 not 8, fused c_attn instead of Wq and Wv, no label smoothing or weight decay, 2% of the training pairs "
                 "held out as a dev set, sacreBLEU instead of the official toolkit) are listed in the report."),
    Preset("gsm8k-qwen3b-qlora", "GSM8K math word problems, Qwen2.5-3B + QLoRA (4-bit)", "gsm8k", "Qwen/Qwen2.5-3B", "sft", 512, 200, 2, 8, 2e-4, 200, 256,
           precision="nf4", gradient_checkpointing=True, few_shot_k=4, est_minutes_t4="NOT MEASURED (planning guess 40-70 min)",
           notes="4-bit NormalFloat base weights with fp16 LoRA adapters (QLoRA). The point is the memory and speed at a model size that does not fit in fp16 LoRA on a T4, "
                 "not an accuracy gain over few-shot prompting."),
    Preset("gsm8k-qwen7b-qlora", "GSM8K math word problems, Qwen2.5-7B + QLoRA (4-bit)", "gsm8k", "Qwen/Qwen2.5-7B", "sft", 512, 150, 1, 16, 2e-4, 150, 256,
           precision="nf4", gradient_checkpointing=True, few_shot_k=4, est_minutes_t4="NOT MEASURED (planning guess 90-150 min; may not fit a free session)",
           notes="A 7B model fine-tuned on a free 15 GB T4 through 4-bit weights. 150 test problems to keep generation affordable (wider confidence interval)."),
    Preset("alpaca-qwen0.5b", "Alpaca instruction following, Qwen2.5-0.5B + LoRA", "alpaca", "Qwen/Qwen2.5-0.5B", "sft", 512, 300, 4, 4, 2e-4, 300, 0,
           est_minutes_t4="MEASURED 6.0 min on a T4 (first run)", notes="Held-out loss / perplexity on 300 unseen examples, base vs tuned (no generation scoring)."),
]}


def get_preset(pid: str) -> Preset:
    if pid not in PRESETS:
        raise KeyError(f"unknown preset {pid!r}; available: {', '.join(PRESETS)}")
    return PRESETS[pid]


def quick_variant(p: Preset) -> Preset:
    """A few minutes on a laptop CPU or a free GPU: same code path, far fewer steps and rows. Numbers are a smoke check, not a result."""
    steps = min(p.max_steps, 30)
    return replace(p, id=p.id + ":quick", title=p.title + " (quick)", max_steps=steps, batch_size=min(p.batch_size, 4), grad_accum=1, eval_rows=min(p.eval_rows or 40, 40),
                   num_beams=min(p.num_beams, 2),
                   max_new_tokens=min(p.max_new_tokens, 96 if p.task == "gsm8k" else p.max_new_tokens), train_rows=None, few_shot_k=min(p.few_shot_k, 2), est_minutes_t4="1-3 (quick)")


def build_config(p: Preset, *, device: Optional[str] = None, precision: Optional[str] = None, save_every: Optional[int] = None, seed: Optional[int] = None) -> Dict[str, Any]:
    """The raw config the executor runs. fp16 on CUDA unless told otherwise: a free T4 has no bf16."""
    prec = precision or p.precision or "auto"
    raw: Dict[str, Any] = {
        "model": {"name": p.model, "precision": prec, "max_seq_length": p.max_seq_length, **({"device": device} if device else {})},
        "dataset": {"name": "inline"},
        "preprocessing": {"prompt_template": "{{ input }}", "response_template": " {{ target }}"},
        "lora": {"r": p.lora_r, "alpha": p.lora_alpha, "dropout": p.lora_dropout, **({"target_modules": list(p.lora_targets)} if p.lora_targets else {})},
        "objective": {"type": p.objective, "label_masking": p.label_masking},
        "training": {"batch_size": p.batch_size, "gradient_accumulation_steps": p.grad_accum, "learning_rate": p.learning_rate, "max_steps": p.max_steps,
                     "logging_steps": max(1, p.max_steps // 40), "gradient_checkpointing": p.gradient_checkpointing,
                     "lr_scheduler": {"warmup_steps": max(1, p.max_steps // 20)},
                     "save_checkpoints": {"save_every_steps": save_every or min(1000, max(25, p.max_steps // 6)), "save_final": True}},
        "evaluation": {"eval_interval": max(50, p.max_steps // 4)},
        "splits": {"dev_frac": 0.02, "test_frac": 0.0, "min_eval": 8, "max_eval": 500, **({"seed": seed} if seed is not None else {})},
        "fit": {"mode": "advise"},
    }
    if p.objective == "classification":
        raw["preprocessing"] = {"prompt_template": "Review: {{ input }}\nSentiment:", "response_template": " {{ target }}"}
    return raw


# What an ablation may change (anything else is a typo and is refused). Values are parsed to the field's type.
OVERRIDABLE = {"lora_r": int, "lora_alpha": int, "lora_dropout": float, "learning_rate": float, "max_steps": int, "batch_size": int, "grad_accum": int,
               "max_seq_length": int, "label_masking": lambda v: str(v).lower() in ("1", "true", "yes", "on"), "few_shot_k": int, "gradient_checkpointing":
               lambda v: str(v).lower() in ("1", "true", "yes", "on")}


def apply_overrides(p: Preset, overrides: Optional[Dict[str, Any]]) -> Preset:
    """A copy of the preset with the named fields changed. Unknown names raise, so a misspelt ablation cannot silently run the default."""
    if not overrides:
        return p
    bad = [k for k in overrides if k not in OVERRIDABLE]
    if bad:
        raise KeyError(f"cannot override {bad}; allowed: {', '.join(sorted(OVERRIDABLE))}")
    vals = {k: OVERRIDABLE[k](v) for k, v in overrides.items()}
    if "lora_r" in vals and "lora_alpha" not in vals:
        vals["lora_alpha"] = 2 * vals["lora_r"]                      # keep the usual alpha = 2r, so a rank ablation changes the rank and not the scale
    return replace(p, **vals)


def parse_overrides(pairs: Optional[List[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"--set expects name=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out
