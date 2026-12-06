"""4-bit (nf4) loading: what can be checked without a GPU. The quantised load itself has not been run on a GPU yet."""
import pytest
import torch

from infinitune.train import executor as X
from infinitune.train import loading as L


def test_the_quantisation_recipe_is_the_qlora_one():
    q = L.quantization_kwargs(torch.float16)["quantization_config"]
    assert q.load_in_4bit is True and q.bnb_4bit_quant_type == "nf4" and q.bnb_4bit_use_double_quant is True and q.bnb_4bit_compute_dtype == torch.float16


def test_nf4_is_refused_before_any_download_without_a_gpu(monkeypatch):
    with pytest.raises(X.RunFailed, match="CUDA"):
        L.load_base("definitely/not-downloaded", None, torch.float16, "nf4", "cpu")
    monkeypatch.setattr(L.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(X.RunFailed, match="bitsandbytes"):
        L.require_nf4("cuda")


def test_nf4_compute_dtype_is_fp16_below_ampere_and_int8_is_still_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (7, 5))
    assert X._dtype("nf4", "cuda") == (torch.float16, "nf4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (8, 0))
    assert X._dtype("nf4", "cuda") == (torch.bfloat16, "nf4")
    with pytest.raises(X.RunFailed):
        X._dtype("int8", "cuda")


def test_the_qlora_presets_are_valid_and_marked_as_unmeasured():
    from infinitune.bench.presets import build_config, get_preset
    for pid in ("gsm8k-qwen3b-qlora", "gsm8k-qwen7b-qlora"):
        p = get_preset(pid)
        raw = build_config(p)
        assert raw["model"]["precision"] == "nf4" and raw["training"]["gradient_checkpointing"] is True and "NOT MEASURED" in p.est_minutes_t4
