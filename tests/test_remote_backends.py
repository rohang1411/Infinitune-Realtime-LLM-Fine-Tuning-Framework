"""Remote backends against a fake OpenAI-compatible server that implements the documented endpoints. NOT a test against real vLLM/llama.cpp."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from infinitune.export.adapter import export_adapter
from infinitune.serve import GenRequest
from infinitune.serve.remote_backends import AdapterRejected, LlamaCppBackend, OpenAICompatBackend, VllmBackend


class Fake(BaseHTTPRequestHandler):
    state = {}

    def log_message(self, *a):
        pass

    def _send(self, code, obj, raw=None, ctype="application/json"):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"null")

    def do_GET(self):
        S = self.state
        S.setdefault("log", []).append(("GET", self.path))
        if S.get("auth") and self.headers.get("Authorization") != f"Bearer {S['auth']}":
            return self._send(401, {"error": "no"})
        if self.path == "/v1/models":
            return self._send(200, {"data": [{"id": "base"}]})
        if self.path == "/lora-adapters":
            return self._send(200, S.get("lora", []))
        self._send(404, {})

    def do_POST(self):
        S = self.state
        body = self._body()
        S.setdefault("log", []).append(("POST", self.path, body))
        if S.get("auth") and self.headers.get("Authorization") != f"Bearer {S['auth']}":
            return self._send(401, {"error": "no"})
        if S.get("fail_next"):
            S["fail_next"] -= 1
            return self._send(503, {"error": "busy"})
        if self.path == "/v1/load_lora_adapter":
            if S.get("refuse_lora"):
                return self._send(400, {"error": "runtime lora updating disabled"})
            return self._send(200, None, raw=f"Success: LoRA adapter '{body['lora_name']}' added successfully.".encode(), ctype="text/plain")          # what vLLM 0.35 answers
        if self.path == "/v1/unload_lora_adapter":
            return self._send(200, None, raw=f"Success: LoRA adapter '{body['lora_name']}' removed successfully.".encode(), ctype="text/plain")
        if self.path == "/lora-adapters":
            return self._send(200, {"success": True})
        if self.path in ("/v1/chat/completions", "/v1/completions"):
            chat = self.path.endswith("chat/completions")
            if body.get("stream"):
                chunks = [f'data: {json.dumps({"choices": [{"delta": {"content": p}} if chat else {"text": p}]})}\n\n' for p in ("he", "llo")] + ["data: [DONE]\n\n"]
                return self._send(200, None, raw="".join(chunks).encode(), ctype="text/event-stream")
            text = f"[{body['model']}] " + (body["messages"][-1]["content"] if chat else body["prompt"])
            choice = {"index": 0, "finish_reason": "stop", **({"message": {"role": "assistant", "content": text}} if chat else {"text": text})}
            return self._send(200, {"choices": [choice], "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
        self._send(404, {})


@pytest.fixture
def server():
    Fake.state = {}
    s = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{s.server_address[1]}", Fake.state
    s.shutdown()


@pytest.fixture
def bundle(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}))
    (src / "adapter_model.safetensors").write_bytes(b"weights")
    return export_adapter(src, tmp_path / "bundle", base_model="base-x", template_hash="t").path


def test_generation_fans_out_maps_adapters_to_models_and_survives_one_bad_request(server, bundle):
    url, state = server
    be = OpenAICompatBackend(url, base_model="base-x", base_model_alias="base", retries=1)
    be.apply_adapter("v1", str(bundle))
    out = be.generate_batch([GenRequest(prompt="a"), GenRequest(messages=[{"role": "user", "content": "b"}], adapter="v1")])
    assert [o.text for o in out] == ["[base] a", "[v1] b"] and out[0].completion_tokens == 2
    with pytest.raises(KeyError):
        be.generate_batch([GenRequest(prompt="a", adapter="nope")])
    state["fail_next"] = 5                                   # more failures than retries: the request errors, the batch does not
    bad = be.generate_batch([GenRequest(prompt="x")])
    assert bad[0].error and "503" in bad[0].error
    state["fail_next"] = 1                                   # one transient failure is retried transparently
    assert be.generate_batch([GenRequest(prompt="y")])[0].text == "[base] y"
    assert list(be.stream(GenRequest(prompt="s"))) == ["he", "llo"]
    assert list(be.stream(GenRequest(messages=[{"role": "user", "content": "s"}]))) == ["he", "llo"]
    assert be.health()["ok"] is True and be.versions() == ["v1"]
    be.close()


def test_api_key_is_sent_and_a_client_error_is_not_retried(server):
    url, state = server
    state["auth"] = "k"
    ok = OpenAICompatBackend(url, base_model="b", api_key="k", base_model_alias="base")
    assert ok.generate_batch([GenRequest(prompt="a")])[0].text == "[base] a"
    wrong = OpenAICompatBackend(url, base_model="b", api_key="bad", base_model_alias="base", retries=3)
    state["log"] = []
    r = wrong.generate_batch([GenRequest(prompt="a")])[0]
    assert r.error and "401" in r.error and len(state["log"]) == 1            # 4xx is final: exactly one attempt
    assert wrong.health()["ok"] is False


def test_the_bundle_is_checked_before_anything_reaches_the_server(server, bundle, tmp_path):
    url, state = server
    be = VllmBackend(url, base_model="other-base")
    with pytest.raises(AdapterRejected, match="base_mismatch"):
        be.apply_adapter("v1", str(bundle))
    good = VllmBackend(url, base_model="base-x")
    with pytest.raises(AdapterRejected, match="digest"):
        good.apply_adapter("v1", str(bundle), digest="0" * 64)
    (bundle / "adapter_model.safetensors").write_bytes(b"tampered")
    with pytest.raises(AdapterRejected, match="verification"):
        good.apply_adapter("v1", str(bundle))
    assert not [e for e in state.get("log", []) if e[0] == "POST"]


def test_vllm_loads_through_the_runtime_endpoint_and_explains_a_refusal(server, bundle):
    url, state = server
    be = VllmBackend(url, base_model="base-x")
    be.apply_adapter("v1", str(bundle))
    assert ("POST", "/v1/load_lora_adapter", {"lora_name": "v1", "lora_path": str(bundle)}) in state["log"]
    be.apply_adapter("gone", str(bundle))
    be.unload("gone")
    assert be.versions() == ["v1"]
    state["refuse_lora"] = True
    with pytest.raises(AdapterRejected, match="VLLM_ALLOW_RUNTIME_LORA_UPDATING"):
        be.apply_adapter("v2", str(bundle))
    assert be.versions() == ["v1"]


def test_llama_cpp_only_activates_adapters_the_server_already_loaded(server, bundle, tmp_path):
    url, state = server
    be = LlamaCppBackend(url, base_model="base-x")
    with pytest.raises(AdapterRejected, match="GGUF"):
        be.apply_adapter("v1", str(bundle))                                            # no .gguf in the bundle
    gg = bundle / "lora-v1.gguf"
    gg.write_bytes(b"GGUF")
    from infinitune.export.adapter import export_adapter as ex
    src = tmp_path / "s2"
    src.mkdir()
    (src / "adapter_config.json").write_text(json.dumps({"r": 8}))
    (src / "adapter_model.safetensors").write_bytes(b"w")
    b2 = ex(src, tmp_path / "b2", base_model="base-x", template_hash="t").path
    (b2 / "lora-v1.gguf").write_bytes(b"GGUF")
    state["lora"] = []
    with pytest.raises(AdapterRejected, match=r"--lora .*lora-v1\.gguf"):
        be.apply_adapter("v1", str(b2))
    state["lora"] = [{"id": 0, "path": str(b2 / "lora-v1.gguf"), "scale": 0.0}, {"id": 1, "path": "other.gguf", "scale": 1.0}]
    be.apply_adapter("v1", str(b2))
    assert ("POST", "/lora-adapters", [{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.0}]) in state["log"]
    assert be.versions() == ["v1"]
