"""HTTP feedback ingest (serving API and UI service) and the loopback-only playground proxy."""

import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

from infinitune.feedback.store import FeedbackStore
from infinitune.fit.doctor import cpu_machine
from infinitune.serve import AdapterRouter, create_serving_app
from infinitune.service import create_app
from test_serving import FakeBackend

EV = {"event_id": "e1", "tenant": "acme", "prompt": "hi", "response": "hello", "signal": {"type": "rating", "value": 1}, "adapter_version": "v1"}
TOKEN = "tok"
H = {"X-Infinitune-Token": TOKEN}


def test_serving_feedback_endpoint_validates_dedupes_redacts_and_follows_the_api_key(tmp_path):
    fb = FeedbackStore(tmp_path, redact=True)
    app = create_serving_app(FakeBackend(), AdapterRouter("v1"), api_key="k", feedback=fb)
    with TestClient(app) as c:
        auth = {"Authorization": "Bearer k"}
        assert c.post("/v1/feedback", json=EV).status_code == 401
        assert c.post("/v1/feedback", json=EV, headers=auth).json()["status"] == "stored"
        assert c.post("/v1/feedback", json=EV, headers=auth).json()["status"] == "duplicate"           # a retry is safe
        pii = {**EV, "event_id": "e2", "prompt": "mail me at jane.doe@example.com"}
        r = c.post("/v1/feedback", json=pii, headers=auth).json()
        assert r["status"] == "stored" and r["redacted"]
        bad = c.post("/v1/feedback", json={**EV, "event_id": "e3", "signal": {"type": "rating", "value": 7}}, headers=auth)
        assert bad.status_code == 400 and "0 to 1" in bad.json()["error"]["message"]
    stored = [e["prompt"] for e in fb.events("acme")]
    assert len(stored) == 2 and not any("jane.doe@example.com" in p for p in stored)


def test_serving_without_a_feedback_store_says_so():
    with TestClient(create_serving_app(FakeBackend(), AdapterRouter("v1"))) as c:
        r = c.post("/v1/feedback", json=EV)
        assert r.status_code == 404 and "--feedback-dir" in r.json()["error"]["message"]


def test_ui_service_collects_and_summarises_feedback(tmp_path):
    app = create_app(tmp_path, token=TOKEN, local_machine=cpu_machine(16), allow_network=False)
    with TestClient(app, base_url="http://localhost") as c:
        assert c.post("/api/feedback", json=EV, headers=H).json()["status"] == "stored"
        c.post("/api/feedback", json={**EV, "event_id": "e2", "signal": {"type": "correction", "value": "better"}}, headers=H)
        assert c.get("/api/feedback/acme", headers=H).json() == {"tenant": "acme", "events": 2, "by_signal": {"rating": 1, "correction": 1}}
        assert c.get("/api/feedback/..%2Fetc", headers=H).status_code in (400, 404)
        assert c.post("/api/feedback", json={"nope": 1}, headers=H).status_code == 400


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_playground_proxies_to_a_loopback_server_and_refuses_anything_else(tmp_path):
    with pytest.raises(ValueError, match="loopback"):
        create_app(tmp_path / "a", token=TOKEN, serving_url="http://example.com:8000")
    with pytest.raises(ValueError, match="loopback"):
        create_app(tmp_path / "b", token=TOKEN, serving_url="https://127.0.0.1:8000")
    off = create_app(tmp_path / "c", token=TOKEN, local_machine=cpu_machine(16))
    with TestClient(off, base_url="http://localhost") as c:
        assert c.get("/api/playground/config", headers=H).json()["enabled"] is False
        assert c.post("/api/playground", json={"messages": [{"role": "user", "content": "x"}]}, headers=H).status_code == 404

    port = _free_port()
    serving = create_serving_app(FakeBackend(), AdapterRouter("v1"), api_key="sk")
    server = uvicorn.Server(uvicorn.Config(serving, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        app = create_app(tmp_path / "d", token=TOKEN, local_machine=cpu_machine(16), serving_url=f"http://127.0.0.1:{port}", serving_key="sk")
        with TestClient(app, base_url="http://localhost") as c:
            assert c.get("/api/playground/config", headers=H).json()["enabled"] is True
            r = c.post("/api/playground", json={"messages": [{"role": "user", "content": "ping"}], "model": "v1", "max_tokens": 4}, headers=H)
            assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "[v1] ping"
            assert c.post("/api/playground", json={"messages": []}, headers=H).status_code == 400
        wrong = create_app(tmp_path / "e", token=TOKEN, local_machine=cpu_machine(16), serving_url=f"http://127.0.0.1:{port}", serving_key="bad")
        with TestClient(wrong, base_url="http://localhost") as c:
            r = c.post("/api/playground", json={"messages": [{"role": "user", "content": "ping"}]}, headers=H)
            assert r.status_code == 502 and r.json()["error"]["code"] == "serving_error"
        dead = create_app(tmp_path / "f", token=TOKEN, local_machine=cpu_machine(16), serving_url=f"http://127.0.0.1:{_free_port()}")
        with TestClient(dead, base_url="http://localhost") as c:
            assert c.post("/api/playground", json={"messages": [{"role": "user", "content": "x"}]}, headers=H).json()["error"]["code"] == "serving_unreachable"
    finally:
        server.should_exit = True
        t.join(timeout=5)
