import json

import pytest

from infinitune.export import (check_adapter_compat, export_adapter, ollama_modelfile, push_to_hub, render_model_card, screen_licenses, verify_adapter)


@pytest.fixture
def adapter(tmp_path):
    d = tmp_path / "ad"
    d.mkdir()
    (d / "adapter_model.safetensors").write_bytes(b"\x00weights" * 100)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "v_proj"]}), encoding="utf-8")
    return d


def test_export_writes_manifest_with_digests_and_verify_detects_tampering(adapter, tmp_path):
    b = export_adapter(adapter, tmp_path / "out", base_model="Qwen/Qwen2.5-0.5B-Instruct", base_revision="abc123", template_hash="th1",
                       config={"hf_token": "hf_secret", "lora": {"r": 16}}, provenance={"run_id": "r1"}, licenses={"base_model": "apache-2.0"})
    m = b.manifest
    assert m["rank"] == 16 and m["target_modules"] == ["q_proj", "v_proj"] and m["weights_format"] == "safetensors" and len(m["files"]["adapter_model.safetensors"]["sha256"]) == 64
    assert "hf_secret" not in json.dumps(m)
    assert verify_adapter(b.path) == []
    (b.path / "adapter_model.safetensors").write_bytes(b"tampered")
    assert any("SHA-256" in p for p in verify_adapter(b.path))
    (b.path / "adapter_model.safetensors").unlink()
    assert any("missing" in p for p in verify_adapter(b.path))
    assert verify_adapter(tmp_path) == ["manifest.json is missing"]


def test_export_refuses_non_adapters_and_flags_pickle_weights(tmp_path):
    empty = tmp_path / "e"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="not a PEFT adapter"):
        export_adapter(empty, tmp_path / "o", base_model="x")
    (empty / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no adapter weights"):
        export_adapter(empty, tmp_path / "o", base_model="x")
    (empty / "adapter_model.bin").write_bytes(b"pickle")
    b = export_adapter(empty, tmp_path / "o2", base_model="x")
    assert b.manifest["weights_format"] == "pickle" and "pickle" in b.manifest["warnings"][0]


def test_compat_checks_name_the_fix(adapter, tmp_path):
    m = export_adapter(adapter, tmp_path / "o", base_model="A", base_revision="r1", template_hash="t1").manifest
    ok = check_adapter_compat(m, {"base_model": "A", "base_revision": "r1", "max_lora_rank": 64, "supported_targets": ["q_proj", "v_proj", "k_proj"], "template_hash": "t1"})
    assert ok == []
    bad = {i.code: i for i in check_adapter_compat(m, {"base_model": "B", "base_revision": "r2", "max_lora_rank": 8, "supported_targets": ["q_proj"], "template_hash": "t2", "adapter_format": "safetensors"})}
    assert {"base_mismatch", "revision_mismatch", "rank_too_high", "unsupported_targets", "template_mismatch"} <= set(bad)
    assert bad["base_mismatch"].fatal and not bad["revision_mismatch"].fatal and "retrain with rank <= 8" in bad["rank_too_high"].message
    unk = check_adapter_compat({**m, "base_revision": None}, {"base_model": "A"})
    assert [i.code for i in unk] == ["revision_unknown"] and not unk[0].fatal


def test_license_screening_blocks_noncommercial_and_warns_on_unknown():
    f = screen_licenses({"base_model": "apache-2.0", "datasets": {"a": "cc-by-nc-4.0", "b": None, "c": "llama3.1"}})
    sev = {x["what"]: x["severity"] for x in f}
    assert sev == {"dataset a": "block", "dataset b": "warn", "dataset c": "warn"}
    assert screen_licenses({"base_model": "mit", "datasets": {}}) == []


def test_model_card_never_presents_unprovenanced_numbers_as_fact(adapter, tmp_path):
    m = export_adapter(adapter, tmp_path / "o", base_model="Qwen/Qwen2.5-0.5B-Instruct", provenance={"run_id": "r7", "seed": 42}, licenses={"base_model": "apache-2.0", "datasets": {"imdb": "other"}}).manifest
    card = render_model_card(name="sentiment-v1", base_model="Qwen/Qwen2.5-0.5B-Instruct", manifest=m,
                             metrics={"accuracy": {"value": 0.9345, "n": 4000, "ci": [0.927, 0.941], "provenance": "run r7 evals/step_000600.json"}, "mcc": {"value": 0.87}},
                             baselines={"accuracy": 0.5})
    assert "run r7 evals/step_000600.json" in card and "UNVERIFIED (no provenance)" in card and "0.927 to 0.941" in card
    assert "TODO (owner)" in card and "base revision not recorded" in card and "imdb uses other" in card
    assert "_No evaluation results" in render_model_card(name="x", base_model="y", manifest=m)


def test_push_is_a_dry_run_unless_explicitly_confirmed_and_refuses_bad_or_blocked_bundles(adapter, tmp_path):
    b = export_adapter(adapter, tmp_path / "o", base_model="A", licenses={"base_model": "apache-2.0", "datasets": {"d": "cc-by-nc-4.0"}})
    r = push_to_hub(b.path, "me/repo")
    assert r["uploaded"] is False and r["private"] is True and r["license_findings"][0]["severity"] == "block" and "manifest.json" in r["files"]
    assert push_to_hub(b.path, "me/repo", confirm=True)["uploaded"] is False          # still a dry run
    with pytest.raises(ValueError, match="license findings"):
        push_to_hub(b.path, "me/repo", private=False, confirm=True, dry_run=False)
    (b.path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="fails verification"):
        push_to_hub(b.path, "me/repo", confirm=True, dry_run=False)


def test_ollama_modelfile_text():
    t = ollama_modelfile(base="./base.gguf", adapter="./lora.gguf", system="Be brief.", parameters={"temperature": 0})
    assert t.splitlines()[:3] == ["FROM ./base.gguf", "ADAPTER ./lora.gguf", "PARAMETER temperature 0"] and 'SYSTEM """Be brief."""' in t
