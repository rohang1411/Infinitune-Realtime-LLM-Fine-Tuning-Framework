"""Run by test_resume_equivalence.py in its own process, so it can be killed at any moment: tiny versions of a benchmark run (train, generate, score) and of a gate study."""
import dataclasses
import random
import sys
import time
from pathlib import Path

import torch

from infinitune.testing import build_tiny_lm, build_tiny_tokenizer, save_tiny_model

torch.set_num_threads(1)


def slow(cls, name, seconds):
    """Make a step long enough to be killed in the middle of the run."""
    old = getattr(cls, name)

    def wrapped(self, *a, **k):
        time.sleep(seconds)
        return old(self, *a, **k)
    setattr(cls, name, wrapped)


def bench(root: Path) -> None:
    from infinitune.bench import PRESETS, runner, tasks as T
    corpus = [f"Meaning representation: name[Cotto{i}], food[Italian]\nDescription: Cotto{i} serves Italian food near the river." for i in range(40)]
    tok = build_tiny_tokenizer(corpus)
    tok.pad_token = tok.eos_token
    torch.manual_seed(0)
    net = build_tiny_lm(len(tok), n_positions=256)

    def loader(p, n_train, n_eval, seed):
        rows = [{"meaning_representation": f"name[Cotto{m}], food[Italian]", "target": f"Cotto{m} serves Italian food #{j}.", "references": [f"Cotto{m} serves Italian food #{k}." for k in range(3)]}
                for m in range(24) for j in range(3)]
        train = [{"prompt": f"Meaning representation: {r['meaning_representation']}\nDescription:", "completion": " " + r["target"]} for r in rows * 3]
        return train, T.e2e_unique_mr_rows(rows, n_eval, seed)
    PRESETS["e2e-lora-paper"] = dataclasses.replace(PRESETS["e2e-lora-paper"], model="tiny", num_beams=1, max_steps=90, eval_rows=24, max_new_tokens=16)
    slow(torch.optim.AdamW, "step", 0.03)
    slow(type(tok), "batch_decode", 0.25)
    res = runner.run_preset("e2e-lora-paper", root=root, device="cpu", precision="fp32", loaders={"e2e": loader}, model_override=net, tokenizer_override=tok, gen_batch=2)
    print("RESULT", res["status"], res.get("reason"), flush=True)


def yelp(p, n_train, n_eval, seed):
    rng = random.Random(seed)
    pos, neg = ["great", "superb", "wonderful", "brilliant"], ["awful", "dreadful", "boring", "terrible"]

    def row(i):
        lab = rng.choice(["positive", "negative"])
        return {"input": f"This was a {rng.choice(pos if lab == 'positive' else neg)} place number {i}", "label": lab}
    return [row(i) for i in range(n_train)], [row(10_000 + i) for i in range(n_eval)]


def gate(root: Path) -> None:
    from transformers import AutoTokenizer
    from infinitune.bench import gate_cycles as G, presets as PR
    corpus = ["Review: this place was great. Sentiment: positive", "Review: awful and boring. Sentiment: negative",
              "positive negative great superb wonderful brilliant awful dreadful boring terrible This was a place number 0123456789"] * 6
    d = root / "tiny"
    if not (d / "config.json").is_file():
        torch.manual_seed(0)
        save_tiny_model(d, corpus=corpus, n_layer=2, n_embd=32, n_positions=128)
    PR.PRESETS["yelp-distilgpt2"] = dataclasses.replace(PR.PRESETS["yelp-distilgpt2"], model=str(d), max_seq_length=48, learning_rate=2e-2)
    slow(torch.optim.AdamW, "step", 0.005)
    levels = (G.Level("clean", "clean"), G.Level("flip25", "flip", 0.25), G.Level("flip50", "flip", 0.5))
    res = G.run_gate_cycles(root, device="cpu", precision="fp32", reps=1, levels=levels, steps=60, n_eval=60, loaders={"yelp": yelp}, tokenizer=AutoTokenizer.from_pretrained(str(d)),
                            preset_id="yelp-distilgpt2", max_pool_rows=2000, name="curve_test")
    print("RESULT", res["status"], res.get("reason"), flush=True)


if __name__ == "__main__":
    {"bench": bench, "gate": gate}[sys.argv[1]](Path(sys.argv[2]))
