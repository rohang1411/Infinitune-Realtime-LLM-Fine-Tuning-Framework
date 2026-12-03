import json

import pytest

from infinitune.export.adapter import export_adapter
from infinitune.export.merged import export_merged, find_llama_cpp, gguf_plan, run_gguf


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    try:
        base = transformers.AutoModelForCausalLM.from_pretrained("distilgpt2")
    except Exception as exc:                                    # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")
    cfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], fan_in_fan_out=True, task_type="CAUSAL_LM")
    net = peft.get_peft_model(base, cfg)
    with torch.no_grad():                                       # a fresh LoRA has B = 0 (a no-op); make it do something so the merge is a real test
        for n, p in net.named_parameters():
            if "lora_B" in n:
                p.add_(torch.randn_like(p) * 0.05)
    d = tmp_path_factory.mktemp("adapter")
    net.save_pretrained(str(d))
    out = tmp_path_factory.mktemp("bundle")
    export_adapter(d, out, base_model="distilgpt2", template_hash="t")
    return out


def test_merged_export_matches_the_adapter_model_and_records_digests(bundle, tmp_path):
    info = export_merged(bundle, tmp_path / "m")
    assert info["max_logit_diff_vs_adapter"] < 1e-3
    assert (tmp_path / "m" / "model.safetensors").is_file() and (tmp_path / "m" / "merge_manifest.json").is_file()
    assert "model.safetensors" in info["files"] and info["template_hash"] == "t"
    # the merged checkpoint loads as a plain model with no peft involved
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(str(tmp_path / "m"))
    assert not any("lora" in n for n, _ in m.named_parameters())


def test_merge_refuses_a_corrupt_bundle_a_wrong_base_and_an_occupied_target(bundle, tmp_path):
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(bundle, bad)
    (bad / "adapter_config.json").write_text((bad / "adapter_config.json").read_text() + " ")
    with pytest.raises(ValueError, match="failed verification"):
        export_merged(bad, tmp_path / "o1")
    with pytest.raises(ValueError, match="never validated"):
        export_merged(bundle, tmp_path / "o2", base_model="gpt2")
    occupied = tmp_path / "o3"
    occupied.mkdir()
    (occupied / "x").write_text("keep me")
    with pytest.raises(FileExistsError):
        export_merged(bundle, occupied)
    assert (occupied / "x").read_text() == "keep me"


def test_gguf_is_planned_only_when_llama_cpp_exists_and_never_faked(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    r = gguf_plan(tmp_path, tmp_path / "o.gguf")
    assert r.status == "not_run" and "LLAMA_CPP_DIR" in r.reason and not (tmp_path / "o.gguf").exists()
    lc = tmp_path / "llama"
    lc.mkdir()
    (lc / "convert_hf_to_gguf.py").write_text("print('stub converter')")
    assert find_llama_cpp(lc) == lc
    assert gguf_plan(tmp_path, tmp_path / "o.gguf", llama_cpp=lc).status == "not_run"                    # not a merged checkpoint yet
    (tmp_path / "config.json").write_text("{}")
    plan = gguf_plan(tmp_path, tmp_path / "o.gguf", llama_cpp=lc, outtype="f16")
    assert plan.status == "ok" and plan.value["command"][-2:] == ["--outtype", "f16"]
    ran = run_gguf(plan)                                                                                   # the stub exits 0 but writes nothing: that is an error, not success
    assert ran["status"] == "error" and "wrote no file" in ran["reason"]
    (lc / "convert_hf_to_gguf.py").write_text("import sys; open(sys.argv[sys.argv.index('--outfile') + 1], 'wb').write(b'GGUF-stub')")
    ok = run_gguf(gguf_plan(tmp_path, tmp_path / "o.gguf", llama_cpp=lc))
    assert ok["status"] == "ok" and ok["bytes"] == 9 and len(ok["sha256"]) == 64
    assert run_gguf(r)["status"] == "not_run"
