"""Hermetic tiny models for tests, CI and the offline quickstart smoke test.

Nothing here touches the network. The tokenizer is a real byte-level BPE trained on a
small corpus, so tokenization, chat templates and masking behave like the real thing;
the model is a randomly initialised GPT-2 with a couple of small layers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

DEFAULT_CORPUS = [
    "Review: this movie was great and I loved it. Sentiment: positive",
    "Review: terrible plot and bad acting. Sentiment: negative",
    "The quick brown fox jumps over the lazy dog.",
    "user: hello assistant: hi there how can I help",
    "Question: what is two plus two? Answer: four",
    "positive negative neutral other yes no",
] * 4

SIMPLE_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}[SYS] {{ m['content'] }}\n"
    "{% elif m['role'] == 'user' %}[USER] {{ m['content'] }}\n"
    "{% elif m['role'] == 'assistant' %}[ASSISTANT] {{ m['content'] }}<|endoftext|>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}[ASSISTANT] {% endif %}"
)

NO_SYSTEM_CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "{% if m['role'] == 'system' %}{{ raise_exception('System role not supported') }}"
    "{% elif m['role'] == 'user' %}[USER] {{ m['content'] }}\n"
    "{% elif m['role'] == 'assistant' %}[ASSISTANT] {{ m['content'] }}<|endoftext|>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}[ASSISTANT] {% endif %}"
)


def build_tiny_tokenizer(corpus: Optional[Iterable[str]] = None, vocab_size: int = 400,
                         chat_template: Optional[str] = None):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(list(corpus or DEFAULT_CORPUS), trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, eos_token="<|endoftext|>", bos_token="<|endoftext|>",
        unk_token=None, pad_token=None)
    if chat_template:
        fast.chat_template = chat_template
    return fast


def build_tiny_lm(vocab_size: int, n_layer: int = 1, n_head: int = 2, n_embd: int = 32,
                  n_positions: int = 256, seed: int = 0):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=vocab_size, n_layer=n_layer, n_head=n_head, n_embd=n_embd,
                     n_positions=n_positions, n_ctx=n_positions, bos_token_id=0, eos_token_id=0)
    return GPT2LMHeadModel(cfg)


def save_tiny_model(directory, corpus: Optional[Iterable[str]] = None, chat_template: Optional[str] = None,
                    seed: int = 0, **model_kwargs) -> Path:
    """Write a loadable tiny model + tokenizer folder (``AutoModel...from_pretrained(dir)`` works)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    tok = build_tiny_tokenizer(corpus, chat_template=chat_template)
    model = build_tiny_lm(len(tok), seed=seed, **model_kwargs)
    model.save_pretrained(d, safe_serialization=True)
    tok.save_pretrained(d)
    return d


def imdb_like_rows(n: int = 24, seed: int = 0) -> List[dict]:
    """Small deterministic labelled rows for pipeline tests (not an evaluation set)."""
    import random
    rng = random.Random(seed)
    pos = ["great", "loved", "wonderful", "brilliant", "enjoyable"]
    neg = ["terrible", "boring", "awful", "dull", "bad"]
    rows = []
    for i in range(n):
        label = i % 2
        words = rng.choices(pos if label else neg, k=rng.randint(3, 8))
        rows.append({"id": i, "text": "this movie was " + " ".join(words), "label": label})
    rng.shuffle(rows)
    return rows


def tiny_peft_loader(seed_offset: int = 0, **lm_kwargs):
    """``model_loader(seed)`` returning (peft-wrapped tiny LM, tokenizer, "cpu"); same seed = same init."""
    from peft import LoraConfig, get_peft_model
    tok = build_tiny_tokenizer()
    tok.pad_token = tok.eos_token

    def loader(seed: int = 0):
        base = build_tiny_lm(len(tok), seed=seed + seed_offset, **lm_kwargs)
        model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias="none",
                                                target_modules=["c_attn", "c_proj"], task_type="CAUSAL_LM"))
        return model, tok, "cpu"

    return loader
