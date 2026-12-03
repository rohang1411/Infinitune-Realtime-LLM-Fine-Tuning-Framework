import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from infinitune.serve import AdapterRouter, GenRequest, GenResult, MicroBatcher, ServingBackend, create_serving_app
from infinitune.serve.batcher import QueueFull


class FakeBackend(ServingBackend):
    name = "fake"

    def __init__(self, delay=0.0, fail_on=None):
        self.calls, self.delay, self.fail_on, self._v = [], delay, fail_on, ["v1", "v2"]

    def apply_adapter(self, version, uri, digest=None):
        self._v.append(version)

    def versions(self):
        return list(self._v)

    def generate_batch(self, reqs):
        self.calls.append(len(reqs))
        time.sleep(self.delay)
        if self.fail_on and any(r.prompt == self.fail_on or (r.messages and r.messages[-1]["content"] == self.fail_on) for r in reqs):
            raise RuntimeError("boom")
        return [GenResult(text=f"[{r.adapter}] " + (r.prompt or r.messages[-1]["content"]), prompt_tokens=3, completion_tokens=2, adapter=r.adapter, ttft_seconds=0.001) for r in reqs]

    def stream(self, req):
        yield from ("he", "llo")


def test_batcher_groups_concurrent_requests_and_returns_each_its_own_result():
    be = FakeBackend(delay=0.02)
    b = MicroBatcher(be, max_batch=8, batch_window_ms=50)
    futs = [b.submit(GenRequest(prompt=f"p{i}", adapter="v1")) for i in range(6)]
    outs = [f.result(timeout=5).text for f in futs]
    assert outs == [f"[v1] p{i}" for i in range(6)]
    assert max(be.calls) > 1 and sum(be.calls) == 6
    assert all(f.result().queue_seconds >= 0 for f in futs)
    b.close()


def test_batch_never_exceeds_max_batch():
    be = FakeBackend()
    b = MicroBatcher(be, max_batch=3, batch_window_ms=100)
    futs = [b.submit(GenRequest(prompt=str(i))) for i in range(7)]
    [f.result(timeout=5) for f in futs]
    assert max(be.calls) <= 3
    b.close()


def test_a_failing_batch_fails_only_its_requests_and_the_worker_survives():
    be = FakeBackend(fail_on="bad")
    b = MicroBatcher(be, max_batch=1, batch_window_ms=1)
    bad = b.submit(GenRequest(prompt="bad"))
    with pytest.raises(RuntimeError):
        bad.result(timeout=5)
    assert b.submit(GenRequest(prompt="ok")).result(timeout=5).text.endswith("ok")
    b.close()


def test_full_queue_is_rejected_not_blocked():
    be = FakeBackend(delay=0.3)
    b = MicroBatcher(be, max_batch=1, batch_window_ms=1, max_queue=2)
    b.submit(GenRequest(prompt="a"))
    time.sleep(0.05)                                      # worker now busy with "a"
    b.submit(GenRequest(prompt="b")); b.submit(GenRequest(prompt="c"))
    with pytest.raises(QueueFull):
        b.submit(GenRequest(prompt="d"))
    b.close()


def test_router_is_deterministic_and_the_canary_share_is_roughly_right():
    r = AdapterRouter("v1", candidate="v2", canary_pct=20)
    keys = [f"user{i}" for i in range(4000)]
    first = [r.choose(k) for k in keys]
    assert first == [r.choose(k) for k in keys]
    share = first.count("v2") / len(keys)
    assert 0.17 < share < 0.23
    assert r.choose("x", explicit="v1") == "v1"
    with pytest.raises(KeyError):
        r.choose("x", explicit="nope", known={"v1"})
    with pytest.raises(ValueError):
        AdapterRouter("v1", canary_pct=10)
    with pytest.raises(ValueError):
        AdapterRouter("v1", candidate="v2", canary_pct=150)


def test_shadow_mirrors_and_swallows_candidate_failures():
    r = AdapterRouter("v1", candidate="v2", shadow=True)
    assert r.choose("any") == "v1"                        # shadow never changes who answers
    r.mirror(lambda: 1)
    r.mirror(lambda: (_ for _ in ()).throw(RuntimeError("candidate down")))
    assert (r.shadow_calls, r.shadow_errors) == (2, 1)


@pytest.fixture
def client():
    app = create_serving_app(FakeBackend(), AdapterRouter("v1"), batch_window_ms=2, max_tokens_cap=16)
    with TestClient(app) as c:
        yield c


def test_chat_completion_shape_and_usage(client):
    r = client.post("/v1/chat/completions", json={"model": "v2", "messages": [{"role": "user", "content": "hi"}]}).json()
    assert r["object"] == "chat.completion" and r["model"] == "v2"
    assert r["choices"][0]["message"] == {"role": "assistant", "content": "[v2] hi"}
    assert r["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    c = client.post("/v1/completions", json={"prompt": "abc"}).json()
    assert c["choices"][0]["text"] == "[v1] abc"          # "promoted"/missing model -> the promoted version


def test_validation_errors_are_openai_shaped_and_specific(client):
    cases = [({"messages": []}, "messages"), ({"messages": [{"role": "robot", "content": "x"}]}, "messages"),
             ({"messages": [{"role": "user", "content": "x"}], "max_tokens": 0}, "max_tokens"), ({"messages": [{"role": "user", "content": "x"}], "temperature": 9}, "temperature"),
             ({"messages": [{"role": "user", "content": "x"}], "n": 2}, "n=1"), ({"messages": [{"role": "user", "content": "x"}], "stop": list("abcde")}, "stop")]
    for body, word in cases:
        r = client.post("/v1/chat/completions", json=body)
        assert r.status_code == 400 and word in r.json()["error"]["message"], body
    assert client.post("/v1/chat/completions", json={"model": "ghost", "messages": [{"role": "user", "content": "x"}]}).status_code == 404
    assert client.post("/v1/completions", json={"prompt": 5}).status_code == 400


def test_models_list_health_and_metrics(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids[0] == "promoted" and "v1" in ids and "v2" in ids
    client.post("/v1/completions", json={"prompt": "abc"})
    text = client.get("/metrics").text
    assert 'infinitune_requests_total{adapter="v1"} 1' in text and 'kind="ttft"' in text
    h = client.get("/healthz").json()
    assert h["ok"] and h["promoted"] == "v1" and "batcher" in h


def test_streaming_emits_sse_chunks_then_done(client):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [l[6:] for l in r.text.splitlines() if l.startswith("data: ")]
    assert events[-1] == "[DONE]"
    pieces = [json.loads(e)["choices"][0]["delta"].get("content") for e in events[:-1]]
    assert [p for p in pieces if p] == ["he", "llo"]


def test_api_key_protects_v1_but_not_health():
    app = create_serving_app(FakeBackend(), AdapterRouter("v1"), api_key="sekret", batch_window_ms=1)
    with TestClient(app) as c:
        body = {"prompt": "x"}
        assert c.post("/v1/completions", json=body).status_code == 401
        assert c.post("/v1/completions", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/v1/completions", json=body, headers={"Authorization": "Bearer sekret"}).status_code == 200
        assert c.get("/healthz").status_code == 200


def test_backend_failure_is_a_500_without_a_traceback_and_is_counted():
    app = create_serving_app(FakeBackend(fail_on="bad"), AdapterRouter("v1"), batch_window_ms=1)
    with TestClient(app) as c:
        r = c.post("/v1/completions", json={"prompt": "bad"})
        assert r.status_code == 500 and "Traceback" not in r.text
        assert 'infinitune_errors_total{adapter="v1"} 1' in c.get("/metrics").text
        assert c.post("/v1/completions", json={"prompt": "fine"}).status_code == 200


def test_max_tokens_is_capped(client):
    seen = {}
    be = client.app.state.batcher.backend
    orig = be.generate_batch
    be.generate_batch = lambda reqs: (seen.update(n=reqs[0].max_new_tokens), orig(reqs))[1]
    client.post("/v1/completions", json={"prompt": "x", "max_tokens": 100000})
    assert seen["n"] == 16


def test_canary_routes_a_fixed_share_through_the_api():
    app = create_serving_app(FakeBackend(), AdapterRouter("v1", candidate="v2", canary_pct=50), batch_window_ms=1)
    with TestClient(app) as c:
        models = {c.post("/v1/completions", json={"prompt": "x", "user": f"u{i}"}).json()["model"] for i in range(40)}
        assert models == {"v1", "v2"}
        same = {c.post("/v1/completions", json={"prompt": "x", "user": "stable"}).json()["model"] for _ in range(5)}
        assert len(same) == 1


# ---- real model smoke test (distilgpt2, CPU); skipped when the Hub is unreachable --------------------------------------------------

@pytest.fixture(scope="module")
def peft_bundle(tmp_path_factory):
    pytest.importorskip("peft")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    try:
        base = AutoModelForCausalLM.from_pretrained("distilgpt2", torch_dtype=torch.float32)
    except Exception as exc:                              # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")
    from infinitune.export import export_adapter
    root = tmp_path_factory.mktemp("peft")
    torch.manual_seed(0)
    m = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], fan_in_fan_out=True, init_lora_weights=False))
    m.save_pretrained(root / "raw")
    return root, export_adapter, m


def test_peft_backend_serves_adapters_checks_compat_and_isolates_versions(peft_bundle):
    from infinitune.serve.peft_backend import AdapterRejected, PeftBackend
    root, export_adapter, _ = peft_bundle
    be = PeftBackend("distilgpt2", max_adapters=2)
    th = be.engine.template_hash
    export_adapter(root / "raw", root / "good", base_model="distilgpt2", template_hash=th)
    export_adapter(root / "raw", root / "wrongbase", base_model="gpt2", template_hash=th)
    export_adapter(root / "raw", root / "wrongtpl", base_model="distilgpt2", template_hash="deadbeef")
    with pytest.raises(AdapterRejected, match="base_mismatch"):
        be.apply_adapter("x", str(root / "wrongbase"))
    with pytest.raises(AdapterRejected, match="template_mismatch"):
        be.apply_adapter("x", str(root / "wrongtpl"))
    # tampering is caught by the digest check
    (root / "tampered").mkdir()
    export_adapter(root / "raw", root / "tampered", base_model="distilgpt2", template_hash=th)
    w = root / "tampered" / "adapter_model.safetensors"
    w.write_bytes(w.read_bytes() + b"\0")
    with pytest.raises(AdapterRejected, match="SHA-256"):
        be.apply_adapter("t", str(root / "tampered"))
    assert be.versions() == []
    be.apply_adapter("v1", str(root / "good"))
    assert be.versions() == ["v1"]
    a = be.generate_batch([GenRequest(prompt="The movie was", max_new_tokens=8, adapter="v1"), GenRequest(prompt="Hello there", max_new_tokens=8, adapter="v1")])
    base = be.generate_batch([GenRequest(prompt="The movie was", max_new_tokens=8, adapter="base")])[0]
    assert all(r.error is None and r.completion_tokens > 0 for r in a) and base.error is None
    assert a[0].text != base.text                         # the random-init LoRA really changes the output; "base" really bypasses it
    solo = be.generate_batch([GenRequest(prompt="Hello there", max_new_tokens=8, adapter="v1")])[0]
    assert solo.text == a[1].text                         # left-padded batching does not change a greedy answer
    bad = be.generate_batch([GenRequest(prompt="x", max_new_tokens=2, adapter="unloaded")])[0]
    assert bad.error and "KeyError" in bad.error
    pieces = list(be.stream(GenRequest(prompt="The movie was", max_new_tokens=6, adapter="v1")))
    assert "".join(pieces).strip()
    # LRU: a third adapter evicts the oldest unpinned one
    be.apply_adapter("v2", str(root / "good")); be.apply_adapter("v3", str(root / "good"))
    assert "v1" not in be.versions() and set(be.versions()) == {"v2", "v3"}
