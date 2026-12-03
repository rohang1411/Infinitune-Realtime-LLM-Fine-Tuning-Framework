"""CLI verbs that drive the lifecycle: train, reproduce, export, cycle, registry, doctor --fix."""

import json
import random

import pytest
import yaml
from typer.testing import CliRunner

from infinitune.cli import app
from infinitune.eval.gate import ModelRegistry
from infinitune.fit.doctor import Device, Machine, fix_suggestions

runner = CliRunner()
POS = ["great", "love", "wonderful", "superb", "brilliant", "delightful", "fantastic", "charming"]
NEG = ["awful", "hate", "terrible", "poor", "dreadful", "boring", "horrible", "annoying"]


def _data(path, n, seed, avoid=()):
    rng = random.Random(seed)
    seen, rows = set(avoid), []
    while len(rows) < n:
        lab = rng.choice(["positive", "negative"])
        text = "This was a " + " ".join(rng.sample(POS if lab == "positive" else NEG, 2)) + " " + rng.choice(["film", "movie", "show"]) + " " + str(rng.randint(0, 4))
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text, "label": lab})
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return {r["text"] for r in rows}


def _config(path, data, steps=10):
    cfg = {"schema_version": 2, "model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 64}, "dataset": {"name": str(data)},
           "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
           "lora": {"r": 8, "alpha": 16}, "objective": {"type": "classification"},
           "training": {"batch_size": 8, "learning_rate": 3e-3, "max_steps": steps, "logging_steps": 5, "lr_scheduler": {"warmup_steps": 2}},
           "evaluation": {"eval_interval": 1000}, "splits": {"dev_frac": 0.1, "test_frac": 0.05, "min_eval": 10}}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


def test_doctor_fix_only_prints_commands_and_is_driven_by_the_machine():
    m = Machine(device=Device(kind="cuda", name="g", bf16=False), disk_free_bytes=3e9, on_battery=True, hf_token_present=False)
    got = {f["issue"].split(":")[0] for f in fix_suggestions(m, installed=lambda n: False)}
    assert any("psutil" in g for g in got) and any("bitsandbytes" in g for g in got) and any("bf16" in g for g in got)
    assert any("disk" in g for g in got) and any("battery" in g for g in got) and any("token" in g for g in got)
    full = fix_suggestions(Machine(device=Device(kind="cuda", bf16=True), disk_free_bytes=500e9, on_battery=False, hf_token_present=True), installed=lambda n: True)
    assert full == []
    r = runner.invoke(app, ["doctor", "--no-probe", "--fix"])
    assert r.exit_code == 0 and "nothing was installed" in r.output.lower() or "Nothing to fix" in r.output


def test_registry_commands_roundtrip(tmp_path):
    reg = ModelRegistry()
    for v in ("v1", "v2"):
        reg.register(v, adapter_sha=v, template_hash="t", base_model="m")
    reg.promote("v1", None, manual=True)
    reg.save(tmp_path / "registry.json")
    root = ["--root", str(tmp_path)]
    assert "promoted: v1" in runner.invoke(app, ["registry", "show", *root]).output
    assert runner.invoke(app, ["registry", "promote", "v2", *root]).exit_code != 0                       # --reason is required
    assert runner.invoke(app, ["registry", "promote", "v9", "--reason", "x", *root]).exit_code == 2
    assert runner.invoke(app, ["registry", "promote", "v2", "--reason", "hotfix", *root]).exit_code == 0
    assert runner.invoke(app, ["registry", "rollback", *root]).exit_code == 0
    assert ModelRegistry.load(tmp_path / "registry.json").promoted == "v1"


def test_train_then_reproduce_then_export_merged(tmp_path):
    pytest.importorskip("transformers")
    data = tmp_path / "d.jsonl"
    _data(data, 200, 1)
    cfg = _config(tmp_path / "c.yaml", data)
    root = ["--root", str(tmp_path / "home")]
    r = runner.invoke(app, ["train", str(cfg), "--offline", "--json", *root])
    assert r.exit_code == 0, r.output
    first = json.loads(r.output[r.output.index("{"):])
    assert first["state"] == "completed" and first["summary"]["status"] == "ok"
    rid = first["run_id"]

    rep = runner.invoke(app, ["reproduce", rid, "--json", *root])
    assert rep.exit_code == 0, rep.output                                                                 # CPU, same seed: identical numbers
    assert json.loads(rep.output[rep.output.index("{"):])["identical"] is True

    out = tmp_path / "exported"
    ex = runner.invoke(app, ["export", rid, "--out", str(out), "--merged", *root])
    assert ex.exit_code == 0, ex.output
    assert (out / "adapter" / "manifest.json").is_file() and (out / "merged" / "model.safetensors").is_file()
    assert runner.invoke(app, ["export", "nosuchrun", "--out", str(tmp_path / "x"), *root]).exit_code == 1
    assert runner.invoke(app, ["reproduce", "nosuchrun", *root]).exit_code == 1


def test_cycle_command_registers_and_reports(tmp_path):
    pytest.importorskip("transformers")
    train, ev = tmp_path / "t.jsonl", tmp_path / "e.jsonl"
    seen = _data(train, 240, 4)
    _data(ev, 40, 5, avoid=seen)
    cfg = _config(tmp_path / "c.yaml", train, steps=40)
    r = runner.invoke(app, ["cycle", str(cfg), "--eval", str(ev), "--min-n", "20", "--json", "--root", str(tmp_path / "home")])
    assert r.exit_code == 0, r.output
    res = json.loads(r.output[r.output.index("{"):])
    assert res["ok"] and res["version"] == "v1" and res["incumbent"] == "base"
    assert ModelRegistry.load(tmp_path / "home" / "registry.json").versions["v1"]["metrics"]["n_eval"] == 40
