"""The local model arms: the replay sampling never looks ahead, the yearly schedule matches the recorded arm, the memory guard waits, and on a tiny model the small training
loop produces the same adapter as the real trainer, resumes to the same result and scores the held arms."""
import dataclasses
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("kafka")

from infinitune.credibility import local_arms as L
from infinitune.streaming import experiment as E
from infinitune.streaming import probe as PR
from stream_harness import save_tiny_model


def test_replay_draws_only_from_earlier_records_and_is_repeatable():
    stream = [{"i": i} for i in range(160)]
    for step in (1, 2, 5, 10):
        batches = L.step_rows(stream, step, seed=51, replay=True)
        rows = [r["i"] for b in batches for r in b]
        start = (step - 1) * 16
        assert rows[:16] == list(range(start, start + 16))
        assert len(rows) == (16 if step == 1 else 32) and all(i < start for i in rows[16:]) and len(set(rows[16:])) == len(rows[16:])
        assert batches == L.step_rows(stream, step, seed=51, replay=True)
    assert [len(b) for b in L.step_rows(stream, 3, 51, False)] == [8, 8]


def test_yearly_schedule():
    assert [L.yearly_step(s) for s in (800, 900, 1200, 1300, 1700, 2800)] == [800, 800, 800, 1300, 1300, 2800]


def test_memory_guard_waits_then_gives_up():
    seen = iter([0.5, 0.5, 3.0])
    assert L.wait_for_memory(2.0, poll_s=1, available=lambda: next(seen), sleep=lambda _: None) == 2
    with pytest.raises(MemoryError):
        L.wait_for_memory(2.0, poll_s=1, give_up_s=3, available=lambda: 0.1, sleep=lambda _: None)


LABELS = ["CAT00", "CAT01", "CAT02"]


def _rows(n, tag="w"):
    rng = np.random.default_rng(len(tag) + n)
    return [{"id": f"{tag}{i}", "input": " ".join(f"w{int(x)}" for x in rng.integers(0, 50, 5)), "target": LABELS[i % 3], "date": "2014-01-01"} for i in range(n)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("local")
    words = [f"w{i}" for i in range(50)] + LABELS + ["Headline", "Category"]
    model = save_tiny_model(d / "model", corpus=["Headline: " + " ".join(words[i:i + 9]) + "\nCategory: " + LABELS[i % 3] for i in range(50)], n_layer=2, n_embd=32, n_positions=128)
    cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))           # no dropout anywhere, so two training loops can be compared weight by weight
    cfg.update({"resid_pdrop": 0.0, "embd_pdrop": 0.0, "attn_pdrop": 0.0})
    (model / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return E.Settings(design="clean", model=str(model), precision="fp32", device="cpu", max_seq_length=48, lora_dropout=0.0, warmup_steps=3, lr=5e-3, gradient_checkpointing=False,
                      target_modules=["c_attn", "c_proj", "c_fc"])


class _Seed:
    def __init__(self, stream, steps):
        self.seed, self.stream, self.labels, self.anchor = 7, stream, LABELS, _rows(6, "anchor")
        self.points = [{"step": s, "rows": _rows(9, f"m{s}"), "n_records": s * 16} for s in steps]


def test_the_small_loop_trains_the_same_adapter_as_the_real_trainer(tiny, tmp_path, monkeypatch):
    stream = _rows(5 * 16, "train")
    path = tmp_path / "stream.jsonl"
    E.P.write_jsonl(path, stream)
    cap = PR.CaptureProducer()
    E._train(E.trainer_config(tiny, tmp_path, path, run_dir=tmp_path / "run", seed=7), cap)
    monkeypatch.setattr(L, "FREEZE_STEP", 10 ** 6)
    model = L.Model(tiny, "cpu", "fp32", LABELS, 7, False)
    L.train(model, _Seed(stream, []), tmp_path / "out", "continual", last_step=5, min_free_gb=0)
    ours = model.adapter()
    assert set(ours) == set(cap.last)
    for key, value in ours.items():
        assert torch.allclose(value, cap.last[key].to(value.dtype), atol=1e-5), key


def test_a_stopped_run_resumes_to_the_same_scores_and_held_arms_are_scored(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(L, "FREEZE_STEP", 2)
    monkeypatch.setattr(L, "YEARLY_EVERY", 2)
    monkeypatch.setattr(L, "CHECKPOINT_EVERY", 2)
    seed = _Seed(_rows(6 * 16, "train"), [2, 3, 4, 5, 6])
    whole = L.train(L.Model(tiny, "cpu", "fp32", LABELS, 7, False), seed, tmp_path / "whole", "continual", last_step=6, min_free_gb=0)
    first = L.train(L.Model(tiny, "cpu", "fp32", LABELS, 7, False), seed, tmp_path / "parts", "continual", last_step=6, min_free_gb=0, stop_at=1.0)
    assert whole["status"] == "done" and first == {"status": "partial", "step": 2, "train_s": first["train_s"]}
    L.train(L.Model(tiny, "cpu", "fp32", LABELS, 7, False), seed, tmp_path / "parts", "continual", last_step=6, min_free_gb=0)
    for step in (2, 6):
        a, b = (np.load(tmp_path / d / "seed_7" / "continual" / f"scores_{step:05d}.npz")["monitor"] for d in ("whole", "parts"))
        assert np.allclose(a, b, atol=1e-5)
    L.held(L.Model(tiny, "cpu", "fp32", LABELS, 7, False), seed, tmp_path / "whole", min_free_gb=0)
    base = tmp_path / "whole" / "seed_7"
    get = lambda arm, s: np.load(base / arm / f"scores_{s:05d}.npz")["monitor"]                                     # noqa: E731
    assert np.array_equal(get("frozen", 2), get("continual", 2)) and np.array_equal(get("yearly", 4), get("continual", 4))
    assert not np.allclose(get("frozen", 6), get("continual", 6))
    assert np.allclose(get("yearly", 5), get("yearly", 5)) and not np.allclose(get("yearly", 5), get("continual", 5))
