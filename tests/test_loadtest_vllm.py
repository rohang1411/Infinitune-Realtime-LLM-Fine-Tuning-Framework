"""The whole vLLM half of the load test, with real processes: a stand-in ``vllm`` package whose server answers as vLLM 0.35 does (health with an empty body, adapter loads with a plain
sentence, 400 for a name that is already loaded), the real ``infinitune serve --backend vllm`` in front of it, the load generator, and the adapter swaps. No model and no GPU: the numbers
describe the stand-in. On the first Colab run this path died at the first adapter load, because every fake server in the tests had answered with JSON."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from infinitune.bench import load_study as LS
from infinitune.export.adapter import export_adapter

SERVER = """
import argparse, sys
sys.path.insert(0, {tests!r})
import uvicorn
from test_swap_load import fake_vllm
a = argparse.ArgumentParser(); a.add_argument("--port", type=int); a.add_argument("--model")
args, _ = a.parse_known_args()
uvicorn.run(fake_vllm(), host="127.0.0.1", port=args.port, log_level="warning")
"""


def test_the_vllm_part_runs_from_the_adapter_load_to_the_swaps(tmp_path, monkeypatch):
    d = tmp_path / "site" / "vllm" / "entrypoints" / "openai"
    d.mkdir(parents=True)
    for p in (d, d.parent, d.parent.parent):
        (p / "__init__.py").write_text("__version__ = '0.35.0'\n")
    (d / "api_server.py").write_text(SERVER.format(tests=str(Path(__file__).parent)))
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path / 'site'}{';' if sys.platform == 'win32' else ':'}{repo}")
    src = tmp_path / "src"
    src.mkdir()
    (src / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}))
    (src / "adapter_model.safetensors").write_bytes(b"weights")
    v1 = export_adapter(src, tmp_path / "v1", base_model="base", template_hash="t").path
    ctx = {"base_model": "base", "bundles": {"v1": str(v1)}, "out_dir": str(tmp_path / "out"), "device": "cuda", "vllm_python": sys.executable, "vllm_gpu_util": 0.5, "max_seq_length": 128,
           "max_tokens": 4, "max_inflight": 64, "startup_timeout": 120.0, "prompts": ["hello there"], "duration_s": 2.0, "warmup_s": 0.3, "seed": 1, "timeout_s": 30.0, "slo_p95_ms": 5000.0,
           "max_error_rate": 0.01, "levels": [4], "refine_steps": 0, "gpus": 1, "cooldown_s": 0.0, "swap_every_s": 0.8, "swap_duration_s": 5.0, "prompt_tokens": 3, "prime_requests": 2}
    out = LS._run_vllm(ctx)
    assert out["version"] == "0.35.0" and set(out["paths"]) == {"via_infinitune", "direct"}
    for path, sw in out["paths"].items():
        lv = sw["levels"][0]
        assert len(sw["warm_up_request_s"]) == 2 and lv["error_rate"] == 0 and lv["mean_completion_tokens"] == 4, path
    assert "already been loaded" in out["direct_adapter_note"]           # infinitune serve loaded v1 first; the second load is refused, and harmless
    a = out["swap"]["analysis"]
    assert out["swap"]["status"] == "ok" and a["failed_requests"] == 0 and a["rules"]["S3"]["met"] and a["rules"]["S4"]["met"]
