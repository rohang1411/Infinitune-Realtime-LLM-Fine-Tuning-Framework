"""TensorRT-LLM backends (trtllm-serve and Triton) against FAKE servers that implement the documented request shapes. NOT a test against a real
TensorRT-LLM or Triton server (none has been run; see infinitune/serve/trt_backends.py)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from infinitune.export.adapter import export_adapter
from infinitune.serve import AdapterRouter, GenRequest, create_serving_app
from infinitune.serve.backend import AdapterRejected
from infinitune.serve.trt_backends import TritonTrtllmBackend, TrtllmServeBackend, stable_lora_id


class FakeTrt(BaseHTTPRequestHandler):
    state = {}

    def log_message(self, *a):
        pass

    def _send(self, code, obj=None, raw=None, ctype="application/json"):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/v1/models", "/v2/health/ready"):
            return self._send(200, {"ok": True})
        self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"null")
        self.state.setdefault("log", []).append((self.path, body))
        if self.path == "/v1/completions":                                   # trtllm-serve (OpenAI-compatible)
            lr = body.get("lora_request") or {}
            return self._send(200, {"choices": [{"index": 0, "text": f"[{body['model']}|{lr.get('lora_name', '-')}] {body['prompt']}", "finish_reason": "length"}],
                                    "usage": {"prompt_tokens": 2, "completion_tokens": body["max_tokens"]}})
        if self.path.endswith("/generate"):                                  # Triton generate extension
            if self.state.get("drop_output"):
                return self._send(200, {"model_name": "ensemble"})
            return self._send(200, {"model_name": "ensemble", "text_output": f"<{body.get('lora_task_id', '-')}> {body['text_input']}"})
        if self.path.endswith("/generate_stream"):
            chunks = "".join(f"data: {json.dumps({'text_output': p})}\n\n" for p in ("Hel", "lo"))
            return self._send(200, raw=chunks.encode(), ctype="text/event-stream")
        self._send(404, {})


@pytest.fixture
def server():
    FakeTrt.state = {}
    s = ThreadingHTTPServer(("127.0.0.1", 0), FakeTrt)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}", FakeTrt.state
    s.shutdown()


@pytest.fixture
def bundle(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}))
    (src / "adapter_model.safetensors").write_bytes(b"weights")
    return export_adapter(src, tmp_path / "bundle", base_model="base-x", template_hash="t").path


def test_stable_lora_ids_are_positive_and_repeatable():
    assert stable_lora_id("v1") == stable_lora_id("v1") != stable_lora_id("v2")
    assert all(0 < stable_lora_id(f"v{i}") < 2 ** 31 for i in range(50))


def test_trtllm_serve_sends_the_adapter_in_lora_request_and_keeps_the_base_model_name(server, bundle):
    url, state = server
    be = TrtllmServeBackend(url, base_model="base-x", base_model_alias="base")
    be.apply_adapter("v1", str(bundle))
    out = be.generate_batch([GenRequest(prompt="hi", adapter="v1", max_new_tokens=5, ignore_eos=True), GenRequest(prompt="yo", max_new_tokens=3)])
    assert out[0].text == "[base|v1] hi" and out[0].completion_tokens == 5 and out[1].text == "[base|-] yo"
    # requests in one batch run concurrently, so find each by its prompt, not by arrival order
    by_prompt = {body["prompt"]: body for _, body in state["log"]}
    sent = by_prompt["hi"]
    assert sent["lora_request"] == {"lora_name": "v1", "lora_int_id": stable_lora_id("v1"), "lora_path": str(bundle.resolve())} and sent["ignore_eos"] is True
    assert "lora_request" not in by_prompt["yo"]
    with pytest.raises(KeyError):
        be.generate_batch([GenRequest(prompt="x", adapter="missing")])
    assert be.continuous_batching is True
    be.close()


def test_trtllm_serve_refuses_a_bundle_without_a_peft_config(server, tmp_path, bundle):
    url, _ = server
    (bundle / "adapter_config.json").unlink()
    with pytest.raises(AdapterRejected):
        TrtllmServeBackend(url, base_model="base-x").apply_adapter("v1", str(bundle))


def test_triton_ensemble_needs_converted_weights_then_sends_the_task_id(server, bundle, tmp_path):
    url, state = server
    prefetch = tmp_path / "prefetch"
    be = TritonTrtllmBackend(url, base_model="base-x", triton_model="ensemble", lora_prefetch_dir=str(prefetch))
    with pytest.raises(AdapterRejected, match="hf_lora_convert.py"):
        be.apply_adapter("v1", str(bundle))
    tid = stable_lora_id("v1")
    (prefetch / str(tid)).mkdir(parents=True)
    np.save(prefetch / str(tid) / "model.lora_weights.npy", np.zeros(2))
    np.save(prefetch / str(tid) / "model.lora_config.npy", np.zeros(2))
    be.apply_adapter("v1", str(bundle))
    out = be.generate_batch([GenRequest(prompt="hello", adapter="v1", max_new_tokens=7, stop=["\n"], ignore_eos=True), GenRequest(prompt="base", max_new_tokens=2)])
    assert out[0].text == f"<{tid}> hello" and out[1].text == "<-> base"
    path, sent = next((path, body) for path, body in state["log"] if body["text_input"] == "hello")
    assert path == "/v2/models/ensemble/generate" and sent["max_tokens"] == 7 and sent["stop_words"] == ["\n"] and sent["lora_task_id"] == tid and sent["min_length"] == 7
    assert list(be.stream(GenRequest(prompt="s"))) == ["Hel", "lo"]
    assert be.health()["ok"] is True and be.health()["dialect"] == "ensemble"
    state["drop_output"] = True
    assert "no text_output" in be.generate_batch([GenRequest(prompt="z")])[0].error
    be.close()


def test_triton_llmapi_dialect_uses_sampling_param_fields_and_refuses_per_request_lora(server, bundle):
    url, state = server
    be = TritonTrtllmBackend(url, base_model="base-x", triton_model="tensorrt_llm", dialect="llmapi")
    with pytest.raises(AdapterRejected, match="llmapi"):
        be.apply_adapter("v1", str(bundle))
    be.generate_batch([GenRequest(messages=[{"role": "user", "content": "hi"}], max_new_tokens=9)])
    path, sent = state["log"][0]
    assert path == "/v2/models/tensorrt_llm/generate" and sent["sampling_param_max_tokens"] == 9 and sent["sampling_param_exclude_input_from_output"] is True
    assert sent["text_input"].startswith("user: hi")
    with pytest.raises(ValueError):
        TritonTrtllmBackend(url, base_model="b", dialect="grpc")


def test_the_serving_api_dispatches_to_trt_backends_directly(server, bundle):
    from fastapi.testclient import TestClient
    url, _ = server
    be = TrtllmServeBackend(url, base_model="base-x", base_model_alias="base")
    be.apply_adapter("v1", str(bundle))
    with TestClient(create_serving_app(be, AdapterRouter("v1"))) as c:
        r = c.post("/v1/completions", json={"model": "v1", "prompt": "q", "max_tokens": 4})
        assert r.status_code == 200 and r.json()["choices"][0]["text"] == "[base|v1] q"
        assert c.get("/healthz").json()["batcher"]["mode"] == "direct"
