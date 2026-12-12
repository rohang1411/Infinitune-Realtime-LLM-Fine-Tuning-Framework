"""Shared helpers: run the REAL trainer.train_model on a tiny hermetic model, fed from a stream file, with a recording producer."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import torch

from infinitune.streaming import pools as P
from infinitune.streaming.replay import ReplayConsumer
from infinitune.testing import save_tiny_model

LABELS = ["Sports", "Business", "Tech", "Voices"]
KEY = {"Sports": ["game", "team", "coach"], "Business": ["market", "trade", "stock"], "Tech": ["rocket", "robot", "chip"], "Voices": ["pride", "story", "voice"]}
FILL = "the a of in on today new big small old city river".split()
CORPUS = ["Headline: " + w + " " + " ".join(FILL) + "\nCategory: " + lab for lab, ws in KEY.items() for w in ws] * 8 + LABELS * 12


def make_rows(n: int, start: str, span_days: int, seed: int, prefix: int = 0, label_fn=None) -> List[Dict[str, Any]]:
    from datetime import date, timedelta
    rng = random.Random(seed)
    d0 = date.fromisoformat(start)
    out = []
    for i in range(n):
        label = rng.choice(LABELS)
        text = f"{rng.choice(KEY[label])} {rng.choice(FILL)} {rng.choice(FILL)} item{prefix + i}"
        if label_fn is not None:
            label = label_fn(i, label)
        out.append(P.make_record(text, label, (d0 + timedelta(days=int(i * span_days / max(n, 1)))).isoformat()))
    return out


class RecordingKafkaProducer:
    """Stands in for KafkaProducer: keeps every (topic, key, value) so tests can replay frames through the real assembler."""

    def __init__(self, *a, **k) -> None:
        self.sent: List[Dict[str, Any]] = []

    def send(self, topic=None, value=None, key=None, partition=None, headers=None):
        self.sent.append({"topic": topic, "key": key, "value": value})

    def flush(self, *a, **k):
        return None

    def close(self, *a, **k):
        return None


class ReplayForKafka(ReplayConsumer):
    """ReplayConsumer with Kafka's habit that the group-join ``poll(timeout_ms=0)`` returns nothing."""

    def poll(self, timeout_ms: int = 0, max_records=None):
        if max_records is None:
            return {}
        return super().poll(timeout_ms=timeout_ms, max_records=max_records)


def base_config(tmp: Path, model_dir: Path, *, stream: Path | None = None, steps: int = 1000, extra_training: Dict[str, Any] | None = None, gate: Dict[str, Any] | None = None):
    training = {"batch_size": 4, "gradient_accumulation_steps": 2, "learning_rate": 5e-3, "max_steps": steps, "logging_steps": 1000, "test_mode": True,
                "weight_push_interval": 10 ** 9, "eof_empty_polls": 1, "save_checkpoints": {"enabled": False},
                "lr_scheduler": {"type": "constant_with_warmup", "warmup_steps": 3}, "gradient_checkpointing": False}
    training.update(extra_training or {})
    cfg = {"project": {"name": "t", "output_dir": str(tmp / "out")},
           "model": {"name": str(model_dir), "precision": "fp32", "max_seq_length": 48, "device": "cpu"},
           "lora": {"r": 16, "alpha": 32, "target_modules": ["c_attn", "c_proj", "c_fc"], "dropout": 0.05},
           "training": training,
           "kafka": {"bootstrap_servers": "unused:9092", "training_topic": "tr", "lora_updates_topic": "lo", "enable_lora_streaming": True, "integrity": "sha256"},
           "preprocessing": {"prompt_template": "Headline: {{ input }}\nCategory:", "response_template": " {{ target }}"},
           "dataset": {}, "evaluation": {}}
    if gate is not None:
        cfg["gate"] = gate
    return cfg


def tiny_model_dir(tmp: Path) -> Path:
    return save_tiny_model(tmp / "model", corpus=CORPUS, n_layer=2, n_embd=32, n_positions=128)


def write_stream(path: Path, rows: List[Dict[str, Any]]) -> Path:
    P.write_jsonl(path, rows)
    return path


def run_train(tmp: Path, model_dir: Path, stream_rows: List[Dict[str, Any]], *, gate: Dict[str, Any] | None = None, seed: int = 1, steps: int = 10 ** 6,
              test_mode: bool = True, resume_stream: Path | None = None, **training):
    """Run the real ``trainer.train_model`` over ``stream_rows`` from a replay file; return (recording producer, gate out dir)."""
    import trainer
    tmp.mkdir(parents=True, exist_ok=True)
    stream = resume_stream or write_stream(tmp / "stream.jsonl", stream_rows)
    cfg = base_config(tmp, model_dir, steps=steps, gate=gate,
                      extra_training={"stream_source": "replay", "replay_path": str(stream), "seed": seed, "test_mode": test_mode, **training})
    prod = RecordingKafkaProducer()
    real = trainer.KafkaProducer
    trainer.KafkaProducer = lambda *a, **k: prod
    try:
        trainer.train_model(cfg, config_path="test", cli_device="cpu")
    finally:
        trainer.KafkaProducer = real
    return prod, cfg


def manifests(prod: RecordingKafkaProducer) -> List[Dict[str, Any]]:
    out = []
    for m in prod.sent:
        k = m["key"].decode() if isinstance(m["key"], bytes) else m["key"]
        if k.startswith("__manifest__:"):
            out.append(json.loads(m["value"]))
    return out


def published_digest(prod: RecordingKafkaProducer, which: int = -1) -> Dict[str, str]:
    return {n: t["sha256"] for n, t in manifests(prod)[which]["tensors"].items()}


def gate_dir(cfg) -> Path:
    return Path(cfg["gate"]["out_dir"])


def read_decisions(cfg) -> List[Dict[str, Any]]:
    p = gate_dir(cfg) / "gate_decisions.jsonl"
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def gate_cfg(tmp: Path, fresh, anchor, monitor, policies, **kw) -> Dict[str, Any]:
    P.write_eval_sets(tmp / "sets", fresh=fresh, anchor=anchor, monitor=monitor, labels=LABELS)
    base = {"enabled": True, "every_k_steps": 15, "eval_sets_dir": str(tmp / "sets"), "out_dir": str(tmp / "gate"), "n_fresh": 40, "n_fresh_max": 60,
            "n_anchor": 40, "draws": 500, "batch_size": 16, "policies": policies}
    base.update(kw)
    return base
