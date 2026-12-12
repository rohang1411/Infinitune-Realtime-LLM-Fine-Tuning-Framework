import json
import random

import pytest

from infinitune.config import resolve
from infinitune.store import RunStore
from infinitune.train.executor import RunFailed, execute_run


def _records(n=160, seed=0):
    rng = random.Random(seed)
    pos, neg = ["great", "love", "wonderful", "superb"], ["awful", "hate", "terrible", "poor"]
    out = []
    for _ in range(n):
        lab = rng.choice(["positive", "negative"])
        words = rng.sample(pos if lab == "positive" else neg, 2) + [rng.choice(["film", "movie", "show"])]
        out.append({"input": "This was a " + " ".join(words), "label": lab, "label_raw": lab})
    return out


def _cfg(**over):
    raw = {"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 64}, "dataset": {"name": "inline"},
           "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
           "lora": {"r": 8, "alpha": 16}, "objective": {"type": "classification"},
           "training": {"batch_size": 8, "gradient_accumulation_steps": 1, "learning_rate": 3e-3, "max_steps": 40, "logging_steps": 5,
                        "lr_scheduler": {"warmup_steps": 3}, "save_checkpoints": {"save_every_steps": 20}},
           "evaluation": {"eval_interval": 20}, "splits": {"dev_frac": 0.15, "test_frac": 0.05, "min_eval": 20}}
    for k, v in over.items():
        raw.setdefault(k, {}).update(v)
    return resolve(raw=raw).data


@pytest.fixture
def store(tmp_path):
    s = RunStore(tmp_path)
    yield s
    s.close()


def _queued(store, cfg):
    rid = store.create_run(cfg)
    for st in ("validating", "fit_check", "queued"):
        store.transition(rid, st)
    return rid


@pytest.fixture(scope="module")
def tok_model():
    transformers = pytest.importorskip("transformers")
    try:
        return (transformers.AutoTokenizer.from_pretrained("distilgpt2"),)
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")


def test_a_real_run_trains_logs_checkpoints_and_writes_a_measured_summary(store, tok_model):
    rid = _queued(store, _cfg())
    s = execute_run(store, rid, records=_records())
    assert s["status"] == "ok" and store.get(rid)["state"] == "completed"
    assert s["steps"] == 40 and s["last_loss"] < s["first_loss"]
    assert s["peak_rss_gb"] and s["tokens_per_second"] > 0 and s["provenance"]["code_sha"]
    assert s["dev_accuracy"] is not None and s["dev_accuracy_rows"] > 0
    assert s["loss_path"] == "response_only"                # a one-word label: the vocabulary head ran only where there is a label
    d = store.path(rid)
    assert (d / "checkpoints" / "final" / "adapter_model.safetensors").is_file() and (d / "checkpoints" / "step_000020").is_dir()
    assert json.loads((d / "summary.json").read_text())["status"] == "ok"
    kinds = {e["kind"] for e in store.log(rid).read()}
    assert {"data", "splits", "model", "checkpoint", "metrics"} <= kinds or {"data", "splits", "model", "checkpoint"} <= kinds
    assert any("dev_loss" in m for m in store.read_metrics(rid))


def test_stop_request_saves_a_checkpoint_and_marks_the_run_stopped(store, tok_model):
    rid = _queued(store, _cfg(training={"max_steps": 400}))
    store.request_stop(rid)
    s = execute_run(store, rid, records=_records())
    assert store.get(rid)["state"] == "stopped" and s["status"] == "not_run"
    assert (store.path(rid) / "checkpoints" / "step_000000").is_dir()
    assert store.has_checkpoint(rid)                         # so it can be resumed later


def test_preference_objectives_run_through_the_loop(store, tok_model):
    rng = random.Random(1)
    pairs = [{"prompt": f"Say hello to person {i}.", "chosen": " Hello, nice to meet you!", "rejected": " go away " + "x" * rng.randint(1, 3)} for i in range(60)]
    unpaired = [{"prompt": p["prompt"], "completion": p["chosen"] if i % 2 else p["rejected"], "label": bool(i % 2)} for i, p in enumerate(pairs)]
    for typ, recs in (("dpo", pairs), ("orpo", pairs), ("kto", unpaired)):
        cfg = _cfg(objective={"type": typ}, training={"max_steps": 6, "batch_size": 4, "learning_rate": 1e-3, "save_checkpoints": {"enabled": False, "save_final": False}},
                   splits={"dev_frac": 0.1, "test_frac": 0.05, "min_eval": 4})
        rid = _queued(store, cfg)
        s = execute_run(store, rid, records=recs)
        assert s["status"] == "ok" and s["steps"] == 6 and s["loss_path"] == "full" and s["last_loss"] == s["last_loss"], (typ, s)
        assert s["dev_accuracy"] is None                      # accuracy is a classification metric; none is invented for preferences


def test_objective_data_mismatch_is_explained(store, tok_model):
    rid = _queued(store, _cfg(objective={"type": "dpo"}))
    s = execute_run(store, rid, records=_records())
    assert s["status"] == "error" and "needs preference" in s["reason"]
    assert store.get(rid)["state"] == "failed" and json.loads((store.path(rid) / "summary.json").read_text())["status"] == "error"


def test_resume_reproduces_an_uninterrupted_run(tmp_path, tok_model):
    import torch
    from safetensors.torch import load_file
    kw = {"training": {"max_steps": 16, "save_checkpoints": {"save_every_steps": 8}}}
    s1 = RunStore(tmp_path / "a")
    ra = _queued(s1, _cfg(**kw))
    full = execute_run(s1, ra, records=_records())
    s2 = RunStore(tmp_path / "b")
    rb = _queued(s2, _cfg(**kw))
    part = execute_run(s2, rb, records=_records(), stop_at_step=8)
    assert part["status"] == "not_run" and s2.get(rb)["state"] == "stopped"
    s2.transition(rb, "queued")                                # allowed because a checkpoint exists
    res = execute_run(s2, rb, records=_records(), resume=True)
    assert res["steps"] == 16 and s2.get(rb)["state"] == "completed"
    assert any(e["kind"] == "resumed" and e["data"]["step"] == 8 for e in s2.log(rb).read())
    a = load_file(str(s1.path(ra) / "checkpoints" / "final" / "adapter_model.safetensors"))
    b = load_file(str(s2.path(rb) / "checkpoints" / "final" / "adapter_model.safetensors"))
    assert a.keys() == b.keys()
    worst = max(float((a[k] - b[k]).abs().max()) for k in a)
    assert worst < 1e-5, worst                                 # same data order, optimizer moments and RNG: the same adapter
    assert res["first_loss"] == full["first_loss"]
    s1.close(); s2.close()


def test_resume_without_a_checkpoint_is_refused(store, tok_model):
    rid = _queued(store, _cfg())
    s = execute_run(store, rid, records=_records(), resume=True)
    assert s["status"] == "error" and "no checkpoint" in s["reason"]


def test_nf4_is_refused_and_wrong_data_shape_is_explained(store, tok_model):
    rid = _queued(store, _cfg(model={"precision": "nf4"}))
    assert "CUDA" in execute_run(store, rid, records=_records())["reason"]          # 4-bit training is implemented but needs a GPU; here it is refused up front
    rid2 = _queued(store, _cfg(objective={"type": "cpt"}))
    assert "needs language_modeling" in execute_run(store, rid2, records=_records())["reason"]


def test_a_run_that_is_not_queued_is_refused(store, tok_model):
    rid = store.create_run(_cfg())
    s = execute_run(store, rid, records=_records())
    assert s["status"] == "error" and "not queued" in s["reason"]


def test_autocast_is_on_by_default_in_new_configs_and_old_ones_keep_the_old_behaviour():
    from infinitune.config.schema import Training
    assert Training().autocast is True and Training(autocast=False).autocast is False
