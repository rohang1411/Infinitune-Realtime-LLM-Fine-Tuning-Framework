"""Service endpoints for background jobs (probe, cycle) and the model registry."""

import json
import random
import time

import pytest
from fastapi.testclient import TestClient

from infinitune.eval.gate import ModelRegistry
from infinitune.fit.doctor import cpu_machine
from infinitune.service import create_app

TOKEN = "test-token-123"
H = {"X-Infinitune-Token": TOKEN}
POS = ["great", "love", "wonderful", "superb", "brilliant", "delightful", "fantastic", "charming"]
NEG = ["awful", "hate", "terrible", "poor", "dreadful", "boring", "horrible", "annoying"]


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path, token=TOKEN, local_machine=cpu_machine(16), allow_network=False)
    with TestClient(app, base_url="http://localhost") as c:
        c.root = tmp_path
        yield c


def _write(path, n, seed, avoid=()):
    rng = random.Random(seed)
    seen, rows = set(avoid), []
    while len(rows) < n:
        lab = rng.choice(["positive", "negative"])
        text = "This was a " + " ".join(rng.sample(POS if lab == "positive" else NEG, 2)) + " " + rng.choice(["film", "movie", "show"]) + " " + str(rng.randint(0, 3))
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text, "label": lab})
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return {r["text"] for r in rows}


def _cfg(data):
    return {"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 64}, "dataset": {"name": str(data)},
            "preprocessing": {"prompt_template": "{{ input }}\nSentiment:", "response_template": " {{ target }}"},
            "lora": {"r": 8, "alpha": 16}, "objective": {"type": "classification"},
            "training": {"batch_size": 8, "learning_rate": 3e-3, "max_steps": 12, "logging_steps": 4, "lr_scheduler": {"warmup_steps": 2},
                         "save_checkpoints": {"save_every_steps": 1000}},
            "evaluation": {"eval_interval": 1000}, "splits": {"dev_frac": 0.1, "test_frac": 0.05, "min_eval": 10}}


def _wait(client, jid, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}", headers=H).json()
        if j["state"] != "running":
            return j
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_registry_endpoints_require_a_reason_and_report_missing_things(client):
    reg = ModelRegistry()
    for v in ("v1", "v2"):
        reg.register(v, adapter_sha=v, template_hash="t", base_model="m")
    reg.promote("v1", None, manual=True)
    reg.save(client.root / "registry.json")
    assert client.get("/api/registry", headers=H).json()["promoted"] == "v1"
    assert client.post("/api/registry/promote", json={"version": "v2"}, headers=H).status_code == 400            # no reason
    assert client.post("/api/registry/promote", json={"version": "v9", "reason": "x"}, headers=H).status_code == 404
    assert client.post("/api/registry/rollback", json={}, headers=H).status_code == 409                         # only one version ever promoted
    assert client.post("/api/registry/promote", json={"version": "v2", "reason": "hotfix"}, headers=H).json() == {"promoted": "v2"}
    assert client.post("/api/registry/rollback", json={"reason": "bad"}, headers=H).json() == {"promoted": "v1"}
    hist = client.get("/api/registry", headers=H).json()["history"]
    assert [h["action"] for h in hist] == ["promote", "promote", "rollback"] and hist[1]["actor"].startswith("ui:hotfix")


def test_job_endpoints_validate_before_starting_anything(client):
    assert client.post("/api/probe", json={"config": {"model": {"name": "distilgpt2", "bogus": 1}}}, headers=H).status_code == 422
    assert client.post("/api/cycles", json={"config": _cfg("x.jsonl"), "gate": {"nonsense": 1}}, headers=H).status_code == 400
    assert client.get("/api/jobs/doesnotexist", headers=H).status_code == 404


def test_a_cycle_runs_as_a_job_registers_a_version_and_a_second_start_is_refused_while_busy(client):
    train, ev = client.root / "train.jsonl", client.root / "eval.jsonl"
    seen = _write(train, 200, 1)
    _write(ev, 50, 2, avoid=seen)
    body = {"config": _cfg(train), "eval_path": str(ev), "gate": {"min_n": 20, "draws": 200}, "max_eval_rows": 50}
    r = client.post("/api/cycles", json=body, headers=H)
    assert r.status_code == 200 and r.json()["state"] == "running", r.text
    second = client.post("/api/cycles", json=body, headers=H)
    assert second.status_code == 409 and second.json()["error"]["code"] == "busy"
    j = _wait(client, r.json()["job_id"])
    assert j["state"] == "done", j
    res = j["result"]
    assert res["ok"] is True and res["version"] == "v1" and res["incumbent"] == "base" and res["decision"] is not None
    assert client.get("/api/registry", headers=H).json()["versions"]["v1"]["metrics"]["n_eval"] == 50


def test_a_failing_cycle_job_reports_the_reason_and_frees_the_slot(client):
    cfg = _cfg(client.root / "missing.jsonl")
    r = client.post("/api/cycles", json={"config": cfg}, headers=H)
    j = _wait(client, r.json()["job_id"], timeout=60)
    assert j["state"] == "failed" and j["result"]["status"] == "error"
    again = client.post("/api/cycles", json={"config": cfg}, headers=H)               # the slot is free again
    assert again.status_code == 200
    _wait(client, again.json()["job_id"], timeout=60)


def test_probe_runs_as_a_job_and_logs_a_calibration_record(client, monkeypatch):
    log = client.root / "cal.jsonl"
    monkeypatch.setattr("infinitune.fit.probe.default_log", lambda: log)
    train = client.root / "p.jsonl"
    _write(train, 120, 3)
    r = client.post("/api/probe", json={"config": _cfg(train), "steps": 2, "max_rows": 100}, headers=H)
    assert r.status_code == 200, r.text
    j = _wait(client, r.json()["job_id"], timeout=400)
    assert j["state"] == "done" and j["result"]["status"] == "ok", j
    assert j["result"]["measured_gb"] > 0 and j["result"]["predicted_gb"] > 0
    assert len(log.read_text().strip().splitlines()) == 1


def test_ui_ships_every_page_and_no_inline_script(client):
    html = client.get("/", headers=H).text
    for ident in ("config-card", "registry-card", "playground-card", "feedback-card", "notify-card", "data-sample", "cfg-cycle", "cfg-probe", "reg-promote"):
        assert f'id="{ident}"' in html, ident
    assert "<script>" not in html and 'src="/static/pages.js"' in html                     # the CSP forbids inline scripts
    js = client.get("/static/pages.js").text
    assert "innerHTML" not in js and "eval(" not in js                                    # values are written with textContent only
    assert "innerHTML" not in client.get("/static/app.js").text


def test_data_profile_can_return_a_sample_showing_how_columns_were_read(client):
    p = client.root / "s.jsonl"
    _write(p, 30, 8)
    r = client.post("/api/data/profile", json={"path": str(p), "sample": 5}, headers=H).json()
    assert r["status"] == "ok" and len(r["sample"]["raw"]) == 5 and len(r["sample"]["normalized"]) == 5
    assert "input" in r["sample"]["normalized"][0] and r["sample"]["mapping"]
    assert "sample" not in client.post("/api/data/profile", json={"path": str(p)}, headers=H).json()
    big = client.root / "b.jsonl"
    big.write_text(json.dumps({"text": "x" * 5000, "label": "a"}) + "\n" + json.dumps({"text": "y", "label": "b"}), encoding="utf-8")
    cut = client.post("/api/data/profile", json={"path": str(big), "sample": 2}, headers=H).json()
    assert all(len(str(v)) < 400 for row in cut["sample"]["raw"] for v in row.values())
