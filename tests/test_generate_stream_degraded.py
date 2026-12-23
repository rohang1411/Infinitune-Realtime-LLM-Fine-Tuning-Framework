"""/generate must not answer as if the adapter stream were healthy once its consumer or applier thread has died.

Before this fix only /health reported the failure; /generate kept answering from the last applied version with nothing in the
answer to say it might be stale (found in the Story 5.8 review: "/generate ignores applier_error").
"""
from __future__ import annotations

import pytest

import inference


class _FakeRouter:
    active_version = "step_000040"

    def generate(self, prompt, cfg):
        return {"response": "ok", "version": self.active_version, "latency_ms": 1.0}


@pytest.fixture
def server(monkeypatch):
    old = dict(inference.stream_state_global)
    monkeypatch.setattr(inference, "router_global", _FakeRouter())
    monkeypatch.setattr(inference, "serving_mode_global", "router")
    monkeypatch.setattr(inference, "model_global", object())
    monkeypatch.setattr(inference, "tokenizer_global", object())
    monkeypatch.setattr(inference, "model_lock_global", object())
    monkeypatch.setattr(inference, "config_global", {"inference": {}})
    yield inference.app.test_client()
    inference.stream_state_global.clear()
    inference.stream_state_global.update(old)


def test_healthy_stream_answers_without_flag(server):
    inference.stream_state_global.update(enabled=True, consumer_error=None, applier_error=None)
    r = server.post("/generate", json={"prompt": "hi"})
    assert r.status_code == 200
    assert r.get_json()["stream_degraded"] is False
    assert r.get_json()["stream_error"] is None
    assert "X-Stream-Degraded" not in r.headers


def test_dead_applier_is_reported_on_every_answer(server):
    inference.stream_state_global.update(enabled=True, consumer_error=None, applier_error="RuntimeError: size mismatch")
    r = server.post("/generate", json={"prompt": "hi"})
    assert r.status_code == 200                      # default: keep serving the last applied version, but say so
    body = r.get_json()
    assert body["stream_degraded"] is True
    assert "applier_error: RuntimeError: size mismatch" in body["stream_error"]
    assert body["adapter_version"] == "step_000040"
    assert r.headers["X-Stream-Degraded"] == "1"


def test_refuse_when_configured(server, monkeypatch):
    monkeypatch.setattr(inference, "config_global", {"inference": {"refuse_when_stream_degraded": True}})
    inference.stream_state_global.update(enabled=True, consumer_error="NoBrokersAvailable", applier_error=None)
    r = server.post("/generate", json={"prompt": "hi"})
    assert r.status_code == 503
    assert "consumer_error: NoBrokersAvailable" in r.get_json()["stream_error"]
    assert r.get_json()["adapter_version"] == "step_000040"


def test_stream_disabled_never_flags(server):
    inference.stream_state_global.update(enabled=False, consumer_error="stale value from an earlier run", applier_error=None)
    r = server.post("/generate", json={"prompt": "hi"})
    assert r.status_code == 200 and r.get_json()["stream_degraded"] is False
