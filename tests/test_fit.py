import copy
import time

import pytest

from infinitune.catalog import load_catalog
from infinitune.fit import (Calibration, Settings, UnsupportedModel, advise, arch_from_catalog, arch_from_hf_config, cpu_machine, doctor,
                            machine_from_catalog, render_text, train_memory, verdict)
from infinitune.fit.advisor import _merge, settings_from_config
from infinitune.fit.doctor import GB, Device, Machine, _matmul_tflops
from infinitune.fit.estimator import disk_estimate, eta_seconds, flops_per_token, lora_params

Q05, Q7 = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"


def gb(x):
    return x / GB


# ------------------------------------------------------------------ estimator

def test_catalog_param_counts_agree_with_shapes():
    """The catalog's published parameter count and the count derived from layer shapes must agree (a typo in either shows here)."""
    for name in load_catalog("model_catalog")["models"]:
        a = arch_from_catalog(name)
        assert abs(a.derived_params() - a.params) / a.params < 0.02, (name, a.params, a.derived_params())


def test_lora_param_count_matches_hand_formula():
    a = arch_from_catalog(Q05)
    n, mods = lora_params(a, 16)
    h, kv, i = 896, 128, 4864
    per_layer = 16 * ((h + h) + (h + kv) + (h + kv) + (h + h) + (h + i) + (h + i) + (i + h))
    assert n == 24 * per_layer and set(mods) == {"q", "k", "v", "o", "gate", "up", "down"}
    n_qv, mods_qv = lora_params(a, 16, ["q_proj", "v_proj"])
    assert set(mods_qv) == {"q", "v"} and n_qv < n


def test_logits_term_scales_with_positions_and_response_only_removes_it():
    a = arch_from_catalog(Q05)
    full = train_memory(a, base="fp32", seq=512, mb=4, grad_ckpt=True, device="cpu")
    ro = train_memory(a, base="fp32", seq=512, mb=4, grad_ckpt=True, logit_tokens=2, device="cpu")
    assert ro["logits"] == pytest.approx(full["logits"] * 2 / 512)
    assert ro["total"] < full["total"] and ro["weights"] == full["weights"]


def test_gradient_checkpointing_and_dropout_reduce_activations():
    a = arch_from_catalog(Q05)
    base = train_memory(a, base="bf16", seq=512, mb=2, grad_ckpt=False)["activations"]
    assert train_memory(a, base="bf16", seq=512, mb=2, grad_ckpt=True)["activations"] < base / 3
    assert train_memory(a, base="bf16", seq=512, mb=2, grad_ckpt=False, lora_dropout=0)["activations"] < base


def test_quantized_weights_are_smaller_and_keep_embeddings_16bit():
    a = arch_from_catalog(Q7)
    bf16 = train_memory(a, base="bf16")["weights"]
    nf4 = train_memory(a, base="nf4")["weights"]
    assert nf4 < bf16 / 2 and nf4 > (a.params - a.emb_params) * 0.5
    with pytest.raises(ValueError):
        train_memory(a, base="fp8")


def test_verdict_thresholds():
    assert verdict(7.5, 10)[0] == "RUNS" and verdict(7.6, 10)[0] == "TIGHT" and verdict(9.5, 10)[0] == "TIGHT"
    assert verdict(9.6, 10)[0] == "WONT_RUN" and verdict(1, 0)[0] == "WONT_RUN"


def test_calibration_fit_and_apply():
    c = Calibration.fit([(10.0, 12.0), (5.0, 6.1), (2.0, 2.3)])
    assert 1.15 < c.scale < 1.25 and c.n == 3 and c.median_abs_error < 0.05
    est = train_memory(arch_from_catalog(Q05), base="fp32", device="cpu", calibration=c)
    assert est["total_calibrated"] == pytest.approx(est["total"] * c.scale)
    assert Calibration.fit([]).n == 0 and Calibration.fit([(0, 1)]).n == 0


def test_flops_and_eta_are_sane():
    a = arch_from_catalog(Q05)
    assert flops_per_token(a, 512, True) > flops_per_token(a, 512, False) > 0
    assert flops_per_token(a, 512, True, response_only_fraction=0.01) < flops_per_token(a, 512, True)
    e = eta_seconds(a, steps=100, tokens_per_step=2048, seq=512, grad_ckpt=True, matmul_tflops=0.2, mfu=0.4)
    assert e["low"] < e["mid"] < e["high"] and e["tokens_per_s"] > 0


def test_disk_estimate():
    d = disk_estimate(arch_from_catalog(Q7), base="nf4", r=16, targets="all-linear")
    assert d["download_bytes"] == pytest.approx(7.62e9 * 2) and d["adapter_bytes"] > 1e7 and d["checkpoints_total"] == d["checkpoint_bytes"] * 3


def test_arch_from_hf_config_llama_and_gpt2_styles_and_refusals():
    llama = {"model_type": "llama", "hidden_size": 2048, "num_hidden_layers": 16, "num_attention_heads": 32, "num_key_value_heads": 8,
             "intermediate_size": 8192, "vocab_size": 128256, "tie_word_embeddings": True}
    a = arch_from_hf_config(llama, "m")
    assert a.kv_heads == 8 and a.gated_mlp and a.tied and 1.1e9 < a.params < 1.4e9
    gpt2 = {"model_type": "gpt2", "n_embd": 768, "n_layer": 12, "n_head": 12, "vocab_size": 50257}
    g = arch_from_hf_config(gpt2)
    assert not g.gated_mlp and g.tied and g.inter == 3072 and 110e6 < g.params < 140e6
    with pytest.raises(UnsupportedModel, match="mixture-of-experts"):
        arch_from_hf_config({**llama, "num_local_experts": 8})
    with pytest.raises(UnsupportedModel, match="encoder-decoder"):
        arch_from_hf_config({**llama, "is_encoder_decoder": True})
    with pytest.raises(UnsupportedModel):
        arch_from_hf_config({"model_type": "weird"})
    explicit = arch_from_hf_config(llama, "m", params=1.236e9)
    assert explicit.params == 1.236e9 and "size" in explicit.source


# ------------------------------------------------------------------ the three worked examples (plan 5.1 / memory_model.md section 7)

def test_example1_laptop_qwen05_wont_fit_then_tight_then_runs():
    a = arch_from_catalog(Q05)
    adv = advise(a, Settings(model=Q05, base="fp32", seq=512, mb=4, response_tokens=2), cpu_machine(16))
    assert adv.verdict == "WONT_RUN" and adv.label == "WON'T FIT AS CONFIGURED"
    assert gb(adv.peak_bytes) == pytest.approx(14.2, abs=0.4) and gb(adv.usable_bytes) == pytest.approx(13.0)
    assert [f.id for f in adv.fixes] == ["response_only", "grad_ckpt"]
    assert (adv.fixes[0].verdict, gb(adv.fixes[0].peak_bytes)) == ("TIGHT", pytest.approx(10.1, abs=0.4))
    assert (adv.fixes[1].verdict, gb(adv.fixes[1].peak_bytes)) == ("RUNS", pytest.approx(3.1, abs=0.4))
    assert adv.verdict_after_free_fixes == "WONT_RUN" or adv.verdict_after_all_fixes == "RUNS"
    assert [k for k, _ in adv.biggest][:2] == ["activations", "logits"]
    assert adv.source == "static_estimate" and adv.eta is None and any("ETA" in n for n in adv.notes)


def test_example2_m4_7b_needs_4bit():
    a = arch_from_catalog(Q7)
    adv = advise(a, Settings(model=Q7, base="bf16", seq=512, mb=4, grad_ckpt=True, response_tokens=2, response_only=True), machine_from_catalog("m4", ram_gb=24))
    assert adv.verdict == "WONT_RUN" and "quality trade-off" in adv.label
    assert gb(adv.peak_bytes) == pytest.approx(18.8, abs=0.4)
    assert adv.fixes[0].id == "quantize_4bit" and adv.fixes[0].verdict == "RUNS"
    assert gb(adv.fixes[0].peak_bytes) == pytest.approx(8.2, abs=0.5)          # MLX 4-bit carries group scales, so a bit above the NF4 figure
    assert adv.fixes[0].quality.startswith("small") and adv.fixes[0].config_diff["backend"] == "mlx"


def test_example3_t4_7b_nf4_tight_then_runs_with_response_only():
    a = arch_from_catalog(Q7)
    m = machine_from_catalog("t4")
    m.device.usable_bytes = 15 * GB
    adv = advise(a, Settings(model=Q7, base="nf4", seq=512, mb=4, grad_ckpt=True, response_tokens=2), m)
    assert adv.verdict == "TIGHT" and gb(adv.peak_bytes) == pytest.approx(11.9, abs=0.3)
    assert adv.fixes[0].id == "response_only" and adv.fixes[0].verdict == "RUNS" and gb(adv.fixes[0].peak_bytes) == pytest.approx(8.5, abs=0.3)
    assert adv.eta and "catalog" in adv.eta["throughput_source"] and adv.eta["low"] < adv.eta["high"]


# ------------------------------------------------------------------ advisor behaviour

def test_runs_has_no_fixes():
    a = arch_from_catalog("distilgpt2")
    adv = advise(a, Settings(model="distilgpt2", base="fp32", seq=128, mb=2, grad_ckpt=True), cpu_machine(16))
    assert adv.verdict == "RUNS" and adv.fixes == [] and adv.label == "RUNS"


def test_fixes_are_cumulative_and_monotonic_and_apply_to_a_real_config():
    a = arch_from_catalog(Q05)
    cfg = {"model": {"name": Q05, "precision": "fp32", "max_seq_length": 512}, "lora": {"r": 16, "dropout": 0.05},
           "training": {"batch_size": 4, "gradient_accumulation_steps": 1, "gradient_checkpointing": False}, "objective": {"response_only_logits": "off"}}
    data = {"response_tokens_max": 2}
    adv = advise(a, settings_from_config(cfg, data), cpu_machine(16), data=data)
    peaks = [adv.peak_bytes] + [f.peak_bytes for f in adv.fixes if f.id != "smaller_model"]
    assert peaks == sorted(peaks, reverse=True)
    for f in adv.fixes:
        if f.id == "smaller_model":
            continue
        cfg2 = _merge(cfg, f.cumulative_diff)
        again = advise(a, settings_from_config(cfg2, data), cpu_machine(16), data=data)
        assert again.peak_bytes == pytest.approx(f.peak_bytes), f.id           # "apply" gives exactly the promised number


def test_settings_from_config_response_only_follows_the_trainers_auto_rule():
    cfg = {"model": {"name": "x", "max_seq_length": 512}, "objective": {"response_only_logits": "auto"}}
    assert settings_from_config(cfg, {"response_tokens_max": 20}).response_only is True
    assert settings_from_config(cfg, {"response_tokens_max": 400}).response_only is False
    assert settings_from_config(cfg, {}).response_only is False
    off = {"model": {"name": "x", "max_seq_length": 512}, "objective": {"response_only_logits": "off"}}
    assert settings_from_config(off, {"response_tokens_max": 2}).response_only is False


def test_nf4_on_cpu_is_a_blocker_with_no_fake_fix():
    a = arch_from_catalog(Q05)
    adv = advise(a, Settings(model=Q05, base="nf4", seq=128, mb=1, grad_ckpt=True), cpu_machine(16))
    assert "not available on CPU" in adv.headline and adv.label == "WON'T RUN"
    assert any(x["id"] == "backend_unsupported" for x in adv.system_bottlenecks)
    assert not any(f.id == "quantize_4bit" for f in adv.fixes)


def test_bf16_on_t4_falls_back_to_fp16_and_says_so():
    a = arch_from_catalog(Q05)
    m = machine_from_catalog("t4")
    adv = advise(a, Settings(model=Q05, base="bf16", seq=256, mb=1, grad_ckpt=True), m)
    assert adv.effective["base"] == "fp16" and any(x["id"] == "dtype_unsupported" for x in adv.system_bottlenecks)


def test_slow_bf16_on_cpu_is_replaced_by_fp32():
    a = arch_from_catalog(Q05)
    m = cpu_machine(32)
    m.device.bf16, m.device.tflops_fp32, m.device.tflops_bf16 = True, 0.2, 0.0004
    adv = advise(a, Settings(model=Q05, base="bf16", seq=128, mb=1, grad_ckpt=True), m)
    assert adv.effective["base"] == "fp32" and any(x["id"] == "bf16_slow" for x in adv.system_bottlenecks)


def test_data_driven_config_bottlenecks_fire_from_the_catalog_rules():
    a = arch_from_catalog(Q05)
    data = {"p99_tokens": 90, "share_truncated": 0.12, "multi_token_labels": True, "n_classes": 80, "output_kind": "closed_label"}
    m = cpu_machine(64)
    m.disk_free_bytes = 2 * GB
    adv = advise(a, Settings(model=Q05, base="fp32", seq=512, mb=1, grad_ckpt=True), m, data=data, model_meta={"license_gate": True}, hf_token_valid=False)
    ids = {x["id"] for x in adv.config_bottlenecks} | {x["id"] for x in adv.system_bottlenecks}
    assert {"seq_waste", "truncation_loss", "multi_token_labels", "many_labels", "disk_low", "gated_model"} <= ids
    msg = {x["id"]: x["message"] for x in adv.config_bottlenecks}
    assert "12.0%" in msg["truncation_loss"] and "90" in msg["seq_waste"]


def test_rules_whose_inputs_are_missing_are_skipped_not_guessed():
    a = arch_from_catalog("distilgpt2")
    adv = advise(a, Settings(model="distilgpt2", base="fp32", seq=128, mb=1, grad_ckpt=True), cpu_machine(16))
    assert adv.config_bottlenecks == [] and not any(x["id"] in ("disk_low", "gated_model") for x in adv.system_bottlenecks)


def test_eta_over_budget_downgrades_runs_to_tight():
    a = arch_from_catalog("Qwen/Qwen2.5-1.5B-Instruct")
    m = cpu_machine(64)
    m.device.tflops_fp32 = 0.2
    adv = advise(a, Settings(model=a.name, base="fp32", seq=512, mb=4, grad_accum=4, grad_ckpt=True, steps=1563), m, budget_hours=8)
    assert adv.eta and adv.eta["hours_mid"] > 8 and adv.verdict == "TIGHT" and any(x["id"] == "eta_over_budget" for x in adv.system_bottlenecks)


def test_bigger_machine_suggestion_and_smaller_model_when_nothing_else_fits():
    a = arch_from_catalog("meta-llama/Llama-3.1-8B-Instruct")
    adv = advise(a, Settings(model=a.name, base="bf16", seq=2048, mb=1, grad_ckpt=True), cpu_machine(16))
    assert adv.verdict == "WONT_RUN" and any(x["id"] == "bigger_machine" for x in adv.system_bottlenecks)
    assert any(f.id == "smaller_model" for f in adv.fixes)


def test_calibrated_source_and_calibration_changes_the_peak():
    a = arch_from_catalog(Q05)
    s = Settings(model=Q05, base="fp32", seq=512, mb=4, grad_ckpt=True, response_tokens=2, response_only=True)
    base = advise(a, s, cpu_machine(16))
    cal = advise(a, s, cpu_machine(16), calibration=Calibration(scale=1.5, n=4))
    assert cal.source == "calibrated" and cal.peak_bytes == pytest.approx(base.peak_bytes * 1.5)


def test_render_text_has_the_contract_lines_and_is_json_serialisable():
    import json
    a = arch_from_catalog(Q05)
    adv = advise(a, Settings(model=Q05, base="fp32", seq=512, mb=4, response_tokens=2), cpu_machine(16))
    out = render_text(adv, "25,000 rows")
    for key in ("Machine", "Model", "Data", "Verdict", "Biggest", "Fixes", "System", "Config", "Source"):
        assert any(line.startswith(key) for line in out.splitlines()), key
    json.dumps(adv.to_dict(), default=str)


# ------------------------------------------------------------------ doctor

def test_doctor_without_probes_is_fast_and_reports_not_run():
    t0 = time.time()
    m = doctor(probe=False)
    assert time.time() - t0 < 5 and m.probes["speed"]["status"] == "not_run"
    assert m.ram_total > 0 and m.device.kind in ("cpu", "cuda", "mps", "xpu") and m.device.tflops_fp32 is None


def test_doctor_probes_are_time_bounded_and_isolated():
    t0 = time.time()
    m = doctor(probe=True)
    assert time.time() - t0 < 20
    assert all(p["status"] in ("ok", "error", "not_run") for p in m.probes.values())
    if m.probes.get("matmul_fp32", {}).get("status") == "ok":
        assert m.device.tflops_fp32 and m.device.tflops_fp32 > 0


def test_matmul_probe_returns_after_one_slow_multiply():
    import torch

    class Slow:
        pass
    t0 = time.time()
    r = _matmul_tflops(torch, "cpu", torch.float32, seconds=0.2, n=256)
    assert r and time.time() - t0 < 2


def test_machine_from_catalog_labels_itself_as_a_plan_not_a_measurement():
    m = machine_from_catalog("l4")
    assert m.device.source == "catalog" and m.device.bf16 and "what-if" in m.notes[0]
    apple = machine_from_catalog("m4", ram_gb=24)
    assert apple.device.kind == "mps" and apple.device.usable_bytes == pytest.approx(24 * GB * 0.67)
    with pytest.raises(ValueError):
        machine_from_catalog("m4")
    with pytest.raises(KeyError):
        machine_from_catalog("nope")


def test_doctor_missing_cache_dir_still_reports_disk():
    m = doctor(cache_dir="C:/definitely/not/here/xyz", probe=False)
    assert m.disk_free_bytes is not None and m.disk_free_bytes > 0


def test_condition_arithmetic_is_safe():
    from infinitune.eval.planner import eval_condition
    assert eval_condition("a > 2 * b + 1", {"a": 10, "b": 3}) is True
    with pytest.raises(ValueError):
        eval_condition("a > b ** 2", {"a": 1, "b": 2})
    with pytest.raises(ValueError):
        eval_condition("__import__('os')", {})


# ------------------------------------------------------------------ recommend for me

def test_recommend_only_offers_models_that_fit_and_explains_the_rest():
    from infinitune.fit.recommend import recommend
    r = recommend(cpu_machine(16), profile={"response_tokens_max": 2, "p99_tokens": 300}, hf_token_valid=False)
    names = [x["model"] for x in r["recommended"]]
    assert names and all(x["verdict"] in ("RUNS", "TIGHT") for x in r["recommended"])
    assert "meta-llama/Llama-3.1-8B-Instruct" not in names
    assert any("gated" in e["why"] for e in r["excluded"]) and "proxy" in r["ranking"]
    params = [x["params"] for x in r["recommended"] if x["verdict"] == "RUNS"]
    assert params == sorted(params, reverse=True)
    assert all(x["settings"]["max_seq_length"] <= 512 for x in r["recommended"])


def test_recommend_on_a_bigger_machine_includes_bigger_models_and_nothing_fits_message():
    from infinitune.fit.recommend import recommend
    small = {x["model"] for x in recommend(cpu_machine(16), hf_token_valid=True)["recommended"]}
    big = {x["model"] for x in recommend(machine_from_catalog("a100_40"), hf_token_valid=True)["recommended"]}
    assert "Qwen/Qwen2.5-7B-Instruct" in big and "Qwen/Qwen2.5-7B-Instruct" not in small
    none = recommend(cpu_machine(3.5), hf_token_valid=True)
    assert none["recommended"] == [] and any("Nothing in the catalog fits" in s for s in none["suggestions"])
    many = recommend(cpu_machine(64), profile={"n_classes": 500}, hf_token_valid=True)
    assert any("classification-head" in s for s in many["suggestions"])


def test_peak_memory_follows_the_padded_batch_length_not_max_seq_length():
    from infinitune.fit.advisor import settings_from_config
    cfg = {"model": {"name": "x", "max_seq_length": 512, "precision": "fp32"}, "training": {"batch_size": 8}, "lora": {}, "objective": {}}
    short = {"p99_tokens": 51, "tokens_source": "measured", "share_truncated": 0.0}
    s = settings_from_config(cfg, short)
    assert s.padded_seq == 64 and s.mem_seq == 64 and s.seq == 512                    # ceil(51 * 1.15 / 8) * 8
    assert settings_from_config(cfg, {**short, "tokens_source": "estimated"}).mem_seq == 512          # an estimated length is not trusted
    assert settings_from_config(cfg, {**short, "share_truncated": 0.2}).mem_seq == 512                # rows are cut at max_seq_length, so batches reach it
    assert settings_from_config(cfg, {"p99_tokens": 900, "tokens_source": "measured", "share_truncated": 0.0}).mem_seq == 512
    assert settings_from_config(cfg, None).mem_seq == 512
