#!/usr/bin/env python
"""Phase 3 smoke: the whole gated live loop through a REAL Kafka broker, on a tiny hermetic model and a small synthetic stream that drifts.

No network, no Hugging Face, no GPU needed. It starts a single-node KRaft broker (Kafka 3.9.0, downloaded once and SHA-512 verified), then runs the real
``producer.py``, ``trainer.py`` (promotion gate inside) and ``inference.py`` as separate processes, with a client asking for answers throughout, and checks
what the client saw against what the gate approved. The same seed is also run in-process first, so the two runs can be compared decision by decision.

    python scripts/gate_stream_kafka_smoke.py --workdir /tmp/gate_smoke

Exit code: 0 all checks passed; 3 the pre-declared probe stopped the run (the synthetic drift was too weak); 4 the live run failed; 5 a check failed.
What this proves is the plumbing and the gate's behaviour on a toy task. It says NOTHING about HuffPost or Qwen accuracy.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infinitune.streaming import experiment as E          # noqa: E402
from infinitune.streaming import kafka_live as KL         # noqa: E402

CATS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliet", "Kilo"]
FILL = [f"w{i}" for i in range(40)]


def kw(cat_index: int, k: int) -> str:
    """One indicator word per category (``k`` is accepted so the headlines can repeat it)."""
    return ("zuba", "roka", "tava", "mipa", "deka", "luxa", "nofa", "pyga", "quaa", "seva", "woba")[cat_index]


def make_raw(path: Path, n: int = 14000, seed: int = 3) -> Path:
    """Headlines carry keywords of their category; from 2015 two categories swap their keywords (the drift the gate has to cope with)."""
    rng = random.Random(seed)
    swap = {2: 7, 7: 2}
    rows = []
    years = [2012, 2013, 2014, 2015, 2016, 2017, 2018]
    for i in range(n):
        y = rng.choice(years)
        c = rng.randrange(11)
        shown = swap.get(c, c) if y >= 2015 else c
        words = [kw(shown, 0), kw(shown, rng.randrange(2))] + [rng.choice(FILL) for _ in range(4)]
        rng.shuffle(words)
        rows.append({"headline": " ".join(words) + f" n{i}", "category": CATS[c], "date": (date(y, 1, 1) + timedelta(days=rng.randrange(365))).isoformat(),
                     "short_description": "x", "link": "u", "authors": ""})
    for ci, c in enumerate(CATS):                # every category in every year, so the category rule picks all 11
        for y in years:
            shown = swap.get(ci, ci) if y >= 2015 else ci
            rows.append({"headline": f"anchor line {c} {y} {kw(shown, 0)}", "category": c, "date": f"{y}-06-15"})
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def make_model(path: Path, seed: int = 0) -> Path:
    """A tiny GPT-2 that has been pre-trained (full fine-tuning, a few seconds) on the keyword -> category mapping as it was before the drift,
    the way a real base model already knows something about the task. LoRA then has to adapt to the drift."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infinitune.testing import save_tiny_model
    rng = random.Random(seed)
    words = FILL + [kw(c, k) for c in range(11) for k in range(2)] + CATS + ["Headline", "Category", "anchor", "line", "n"]
    lines = []
    for _ in range(3000):
        c = rng.randrange(11)
        toks = [kw(c, 0), kw(c, rng.randrange(2))] + [rng.choice(FILL) for _ in range(4)]
        rng.shuffle(toks)
        lines.append("Headline: " + " ".join(toks) + f" n{rng.randrange(100)}\nCategory: {CATS[c]}")
    save_tiny_model(path, corpus=lines + ["Headline: " + " ".join(words) + "\nCategory: " + CATS[0]], n_layer=2, n_embd=32, n_positions=128)
    tok = AutoTokenizer.from_pretrained(path)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for step in range(1500):
        batch = [lines[(step * 16 + j) % len(lines)] for j in range(16)]
        enc = tok([b + tok.eos_token for b in batch], return_tensors="pt", padding=True, truncation=True, max_length=64)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for j, b in enumerate(batch):                      # loss on the answer (category + end of text) only, like the real task
            labels[j, :len(tok(b.split("Category:")[0] + "Category:")["input_ids"])] = -100
        loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
    model.save_pretrained(path, safe_serialization=True)
    return path


def settings(model: Path, device: str = "cpu") -> E.Settings:
    return E.Settings(model=str(model), precision="fp32", max_seq_length=96, batch_size=4, accum=4, lr=5e-3, warmup_steps=3, lora_r=16, lora_alpha=32, lora_dropout=0.05,
                      target_modules=["c_attn", "c_proj", "c_fc"], gradient_checkpointing=False, every_k_steps=20, seeds=(7,), n_fresh=40, n_fresh_max=60, n_anchor=40, draws=300,
                      gate_batch_size=16, probe_max_rows=2000, probe_eval_rows=120, device=device, min_anchor_rows=1, min_fresh_rows=1, max_staleness_steps=10_000)


def main_clean(a, work: Path, raw: Path, s: E.Settings) -> int:
    """The clean design on the toy world. The 'first experiment' pre-registration it inherits from is a TOY stand-in built from the same toy data (as in the unit tests): the real one
    is checked against the real HuffPost files. Toy numbers are not findings; what this checks is the plumbing, the schedule arms and the propagation analysis."""
    import dataclasses
    from infinitune.streaming import analysis as A
    s.design, s.seeds = "clean", (51,)
    E.stage_prepare(work, raw, s)
    E._mark(work, "prepare")
    prep = json.loads((work / "data" / "prep_manifest.json").read_text())
    v1_dir = work / "toy_v1"
    (v1_dir / "data").mkdir(parents=True, exist_ok=True)
    (v1_dir / "data" / "prep_manifest.json").write_text(json.dumps(prep))
    skip = ("design", "inherit_prereg", "wide_anchor_margin", "lagged_width_days")
    A.freeze_prereg(v1_dir / "prereg.json", {"experiment": "toy-v1", "margins": {"A_no_gate": None, "B_anchor_only": {"m_a": 0.03}, "C_two_set": {"m_f": 0.03, "m_a": 0.03, "status": "toy"},
                                                                                  "D_fresh_only": {"m_f": 0.03}}, "R": 2, "seeds": [42, 43, 44], "alpha": s.alpha, "draws": s.draws, "n_fresh": s.n_fresh,
                                             "settings": {**{k: v for k, v in dataclasses.asdict(s).items() if k not in skip}, "seeds": [42, 43, 44]}, "injection_check": {}, "calibration_caveat": "toy"})
    s.inherit_prereg = str(v1_dir / "prereg.json")
    rc = E.stage_all(work, raw, s)
    if rc != 0:
        print(f"[smoke] the in-process clean run stopped (exit {rc})")
        return rc
    ls = KL.LiveSettings(kafka_port=a.kafka_port, server_port=a.server_port, client_interval_s=a.client_interval, startup_timeout_s=300.0, settle_timeout_s=120.0, publisher="A_no_gate")
    try:
        meta = E.stage_kafka(work, s, 51, ls)
    except KL.LiveError as exc:
        print(f"[smoke] LIVE RUN FAILED: {exc}")
        return 4
    prop = json.loads((work / "kafka" / "seed_51" / "propagation" / "propagation_result.json").read_text())
    print(json.dumps({"verification_passed": meta["verification_passed"], "promotions": prop["n_promotions"], "propagation_rules": {k: v["ok"] for k, v in prop["rules"].items()},
                      "end_to_end_p95_s": prop["end_to_end_s"]["p95"], "report": str(work / "kafka" / "seed_51" / "LIVE_REPORT.md")}))
    return 0 if meta["verification_passed"] else 5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--kafka-port", type=int, default=19092, help="broker port (an existing broker there is reused; default avoids 9092)")
    ap.add_argument("--server-port", type=int, default=18000)
    ap.add_argument("--client-interval", type=float, default=0.5)
    ap.add_argument("--design", choices=["v1", "clean"], default="v1", help="clean: the clean-stream test (no injected damage; frozen / yearly / continual / gated arms) and a live run with the continual arm publishing, "
                                                                        "followed by the propagation analysis (credibility test 5)")
    ap.add_argument("--exploratory", action="store_true", help="add the two exploratory shadow arms to the live run (as GATE_STREAM_EXPLORATORY_ARMS does in the notebook)")
    a = ap.parse_args()
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    raw = work / "raw.json"
    if not raw.is_file():
        make_raw(raw)
    model = work / "model"
    if not (model / "config.json").is_file():
        make_model(model)
    s = settings(model)
    s.exploratory_arms = a.exploratory
    if a.design == "clean":
        return main_clean(a, work, raw, s)
    rc = E.stage_all(work, raw, s)        # prepare, probe, calibrate, freeze, in-process main for seed 7, analyze
    if rc != 0:
        print(f"[smoke] the probe stopped the run (exit {rc}); see {work / 'STOPPED_AFTER_PROBE.txt'}")
        return rc
    ls = KL.LiveSettings(kafka_port=a.kafka_port, server_port=a.server_port, client_interval_s=a.client_interval, startup_timeout_s=300.0, settle_timeout_s=120.0)
    try:
        meta = E.stage_kafka(work, s, 7, ls)
    except KL.LiveError as exc:
        print(f"[smoke] LIVE RUN FAILED: {exc}")
        return 4
    print(json.dumps({"verification_passed": meta["verification_passed"], "report": str(work / "kafka" / "seed_7" / "LIVE_REPORT.md")}))
    return 0 if meta["verification_passed"] else 5


if __name__ == "__main__":
    raise SystemExit(main())
