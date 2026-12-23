"""Batched greedy generation for decoder-only models (left padding, length-sorted batches, OOM back-off)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, List, Optional, Sequence


def generate_texts(net, tok, prompts: Sequence[str], *, max_prompt_tokens: int, max_new_tokens: int, batch_size: int = 16, device: str = "cpu",
                   progress=None, num_beams: int = 1, length_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
                   cache_path: Any = None, cache_key: str = "") -> List[str]:
    """Greedy continuation of each prompt (beam search when ``num_beams`` > 1). A prompt longer than ``max_prompt_tokens`` loses its HEAD (the task cue at the end survives).
    Outputs are returned in the input order; generation stops at EOS or after ``max_new_tokens``.

    ``cache_path``: a JSON-lines file every finished batch is appended to, so a killed run continues at the batch it was in. Batches are cut from the same sorted
    order, so a continued run forms the same batches as an uninterrupted one. ``cache_key`` must name the model and its weights: together with the prompts and the
    settings it decides whether a cached row may be used."""
    import torch
    from infinitune.train.runtime import is_oom
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id
    enc = [tok.encode(p, add_special_tokens=True)[-max_prompt_tokens:] for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out: List[str] = [""] * len(enc)
    was_training = net.training
    net.eval()
    bs, i = max(1, batch_size), 0
    key: Optional[str] = None
    if cache_path is not None:
        from infinitune.fsio import append_jsonl, load_jsonl
        key = hashlib.sha256(json.dumps([cache_key, enc, max_new_tokens, batch_size, num_beams, length_penalty, no_repeat_ngram_size]).encode()).hexdigest()[:24]
        for r in load_jsonl(cache_path):                             # one line per finished batch, in the order they were made
            if r.get("k") == key and r["idx"] == order[i:i + len(r["idx"])]:
                for j, o in zip(r["idx"], r["o"]):
                    out[j] = o
                i += len(r["idx"])
                bs = r["bs"]                                         # a batch size already reduced after running out of memory stays reduced
        if i:
            print(f"[generate] {i} of {len(order)} outputs read back from {cache_path}", flush=True)
    while i < len(order):
        idx = order[i:i + bs]
        width = max(len(enc[j]) for j in idx)
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, j in enumerate(idx):
            ids[r, width - len(enc[j]):] = torch.tensor(enc[j])
            mask[r, width - len(enc[j]):] = 1
        try:
            with torch.no_grad():
                extra = {"num_beams": num_beams, "length_penalty": length_penalty, "early_stopping": True} if num_beams > 1 else {}
                if no_repeat_ngram_size:
                    extra["no_repeat_ngram_size"] = no_repeat_ngram_size
                gen = net.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=max_new_tokens, do_sample=False,
                                   pad_token_id=pad, eos_token_id=tok.eos_token_id, **extra)
        except BaseException as exc:                                # noqa: BLE001 - shrink the batch once per OOM, else surface the error
            if is_oom(exc) and bs > 1:
                bs = max(1, bs // 2)
                if device == "cuda":
                    torch.cuda.empty_cache()
                continue
            raise
        texts = tok.batch_decode(gen[:, width:], skip_special_tokens=True)
        for r, j in enumerate(idx):
            out[j] = texts[r].strip()
        if key is not None:
            append_jsonl(cache_path, {"k": key, "bs": bs, "idx": list(idx), "o": [out[j] for j in idx]})
        i += len(idx)
        if progress:
            progress(min(i, len(order)), len(order))
    if was_training:
        net.train()
    return out
