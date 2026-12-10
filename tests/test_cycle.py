"""The live train -> score -> gate -> promote loop, including the gate-safety scenario the plan calls for:
a candidate trained on label-FLIPPED feedback must be refused, and the promoted pointer must not move."""

import json
import random

import pytest

from infinitune.config import resolve
from infinitune.eval.gate import GateConfig, ModelRegistry
from infinitune.store import RunStore
from infinitune.train.cycle import run_cycle, score_model, _eval_rows
from infinitune.train.executor import RunFailed

POS = ["great", "love", "wonderful", "superb", "brilliant", "delightful", "fantastic", "charming", "terrific", "lovely", "stellar", "joyful"]
NEG = ["awful", "hate", "terrible", "poor", "dreadful", "boring", "horrible", "annoying", "dismal", "tedious", "lousy", "bleak"]
FILL = ["film", "movie", "show", "story", "play", "novel"]


def rows(n, seed, flip=False, exclude=()):
    rng = random.Random(seed)
    out, seen = [], set(exclude)
    while len(out) < n:
        lab = rng.choice(["positive", "negative"])
        w = rng.sample(POS if lab == "positive" else NEG, 2) + [rng.choice(FILL)]
        text = "This was a " + " ".join(w)
        if text in seen:
            continue
        seen.add(text)
        shown = ("negative" if lab == "positive" else "positive") if flip else lab
        out.append({"input": text, "label": shown, "label_raw": shown})
    return out


def cfg(max_steps=60):
    raw = {"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 64}, "dataset": {"name": "inline"},
           "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
           "lora": {"r": 8, "alpha": 16}, "objective": {"type": "classification"},
           "training": {"batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 3e-3, "max_steps": max_steps, "logging_steps": 10,
                        "lr_scheduler": {"warmup_steps": 3}, "save_checkpoints": {"save_every_steps": 1000}},
           "evaluation": {"eval_interval": 1000}, "splits": {"dev_frac": 0.1, "test_frac": 0.05, "min_eval": 20}}
    return resolve(raw=raw).data


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("distilgpt2")
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")


@pytest.fixture
def store(tmp_path):
    s = RunStore(tmp_path)
    yield s
    s.close()


GATE = GateConfig(primary="auto", min_n=40, alpha=0.05, draws=500)


def test_eval_rows_drop_anything_that_also_trained_and_refuse_a_fully_leaked_set():
    train = rows(60, 1)
    trusted = rows(30, 2, exclude=[r["input"] for r in train])
    leaked = [dict(train[0], label="positive" if train[0]["label"] == "negative" else "negative")] + trusted        # same input, other label
    _, got, dropped = _eval_rows(cfg(), train, leaked, None)
    assert dropped == 1 and len(got) == 30
    with pytest.raises(RunFailed, match="also appears in the training data"):
        _eval_rows(cfg(), train, train[:5], None)


def test_first_candidate_must_beat_the_base_model_then_a_poisoned_one_is_refused(store, tok, tmp_path):
    reg_path = tmp_path / "registry.json"
    registry = ModelRegistry()
    clean = rows(320, 10)
    trusted = rows(100, 99, exclude=[r["input"] for r in clean])

    # cycle 1: no incumbent, so the incumbent is the base model
    r1 = run_cycle(store, registry, cfg(), records=clean, gate=GATE, eval_records=trusted, tokenizer=tok, registry_path=reg_path)
    assert r1.ok and r1.incumbent == "base", r1.reason
    assert r1.candidate_score > 0.85 and r1.candidate_score > r1.incumbent_score + 0.2
    assert r1.promoted and registry.promoted == r1.version == "v1"
    assert r1.decision.checks[0]["check"] == "same_eval_set" and r1.decision.n == 100
    assert (store.path(r1.run_id) / "gate_decision.json").is_file()
    assert json.loads(reg_path.read_text())["promoted"] == "v1"

    # cycle 2: the same recipe trained on label-flipped "feedback". The trusted rows still carry the right labels.
    poisoned = rows(320, 11, flip=True, exclude=[r["input"] for r in trusted])
    r2 = run_cycle(store, registry, cfg(), records=poisoned, gate=GATE, eval_records=trusted, tokenizer=tok, registry_path=reg_path)
    assert r2.ok and r2.incumbent == "v1"
    assert r2.candidate_score < 0.3 < r2.incumbent_score                    # the candidate really learned the flipped task
    assert not r2.promoted and registry.promoted == "v1", "the gate must keep the good model in place"
    assert "primary metric" in r2.reason and r2.decision.promote is False
    assert "v2" in registry.versions and registry.versions["v2"]["metrics"]["gate_promote"] is False        # refusal is on the record
    assert ModelRegistry.load(reg_path).promoted == "v1" and "v2" in ModelRegistry.load(reg_path).versions

    # cycle 3: a clean candidate with the same recipe is not significantly better than the incumbent, so a superiority gate refuses it
    more_clean = rows(320, 12, exclude=[r["input"] for r in trusted])
    sup = GateConfig(primary="auto", min_n=40, require_improvement=True, draws=500)
    r3 = run_cycle(store, registry, cfg(), records=more_clean, gate=sup, eval_records=trusted, tokenizer=tok, registry_path=reg_path)
    assert r3.ok and not r3.promoted and registry.promoted == "v1"

    # the exported bundle of the promoted version scores the same when loaded again (round trip through disk)
    again = score_model(cfg(), clean, adapter_dir=registry.versions["v1"]["adapter_path"], eval_records=trusted, tokenizer=tok)
    assert sum(again.scores) / again.n == pytest.approx(r1.candidate_score)


def test_manual_promote_overrides_the_gate_and_is_marked_manual(store, tok):
    registry = ModelRegistry()
    clean = rows(160, 5)
    trusted = rows(60, 6, exclude=[r["input"] for r in clean])
    strict = GateConfig(primary="auto", min_n=10_000)                         # impossible to pass: not enough rows
    r = run_cycle(store, registry, cfg(max_steps=10), records=clean, gate=strict, eval_records=trusted, tokenizer=tok)
    assert r.ok and not r.promoted and "not enough evidence" in r.reason
    r2 = run_cycle(store, registry, cfg(max_steps=10), records=clean, gate=strict, eval_records=trusted, tokenizer=tok, manual_promote=True)
    assert r2.promoted and registry.history[-1]["manual"] is True and registry.history[-1]["actor"] == "manual"


def test_a_failed_training_run_never_reaches_the_gate(store, tok):
    registry = ModelRegistry()
    bad = cfg()
    bad["training"]["learning_rate"] = 1e9                                    # diverges: the executor must fail the run, not hand NaNs to the gate
    r = run_cycle(store, registry, bad, records=rows(80, 3), gate=GATE, eval_records=rows(40, 4), tokenizer=tok)
    curve = [(m.get("step"), m.get("loss"), m.get("dev_loss")) for m in store.read_metrics(r.run_id)] if r.ok and r.run_id else None
    assert not r.ok and not r.promoted and registry.promoted is None and not registry.versions, f"run not failed: {r.reason}; logged (step, loss, dev_loss): {curve}"


def test_registry_roundtrip_and_a_damaged_file_is_refused(tmp_path):
    reg = ModelRegistry()
    reg.register("v1", adapter_sha="a", template_hash="t", base_model="m", adapter_path="p")
    reg.promote("v1", None, manual=True)
    path = tmp_path / "r.json"
    reg.save(path)
    assert ModelRegistry.load(path).promoted == "v1" and ModelRegistry.load(tmp_path / "missing.json").promoted is None
    d = json.loads(path.read_text())
    d["promoted"] = "v9"
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="not a registered version"):
        ModelRegistry.load(path)
    d["promoted"], d["format"] = "v1", 7
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="unsupported registry format"):
        ModelRegistry.load(path)
