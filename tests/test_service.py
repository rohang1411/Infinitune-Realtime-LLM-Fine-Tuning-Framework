import json
import threading

import pytest
from fastapi.testclient import TestClient

from infinitune.fit.doctor import cpu_machine
from infinitune.service import create_app

TOKEN = "test-token-123"
H = {"X-Infinitune-Token": TOKEN}
CFG = {"model": {"name": "distilgpt2", "precision": "fp32", "max_seq_length": 128}, "dataset": {"name": "imdb"}, "training": {"batch_size": 2}}


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path, token=TOKEN, local_machine=cpu_machine(16), max_upload_mb=0.01, allow_network=False)
    with TestClient(app, base_url="http://localhost") as c:
        yield c


def test_health_is_open_everything_else_needs_the_token(client):
    assert client.get("/api/health").json()["ok"] is True
    for path in ("/api/machine", "/api/runs", "/api/config/schema", "/api/catalog/models"):
        r = client.get(path)
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized", path
    assert client.get("/api/machine", headers={"X-Infinitune-Token": "wrong"}).status_code == 401
    assert client.get("/api/machine", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
    assert client.get("/api/machine", headers=H).status_code == 200


def test_bootstrap_sets_an_httponly_strict_cookie_then_cookie_authenticates(client):
    r = client.get("/?token=" + TOKEN, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/?token=nope", follow_redirects=False).status_code == 401
    client.cookies.set("infinitune_token", TOKEN)
    assert client.get("/api/runs").status_code == 200


def test_host_header_is_checked_against_dns_rebinding(client):
    r = client.get("/api/health", headers={"Host": "evil.example.com"})
    assert r.status_code == 421 and r.json()["error"]["code"] == "bad_host"
    assert client.get("/api/health", headers={"Host": "127.0.0.1:8765"}).status_code == 200
    assert client.get("/api/health", headers={"Host": "[::1]:8765"}).status_code == 200


def test_cross_origin_requests_are_refused_even_with_a_valid_token(client):
    r = client.post("/api/config/resolve", json={"raw": CFG}, headers={**H, "Origin": "https://evil.example.com"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "bad_origin"
    assert client.post("/api/config/resolve", json={"raw": CFG}, headers={**H, "Origin": "null"}).status_code == 403
    assert client.post("/api/config/resolve", json={"raw": CFG}, headers={**H, "Origin": "http://localhost:8765"}).status_code == 200


def test_ui_page_has_a_strict_csp_and_no_inline_script(client):
    r = client.get("/")
    assert r.status_code == 200 and "script-src 'self'" in r.headers["content-security-policy"]
    assert "<script>" not in r.text and "onclick" not in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/..%2f__init__.py").status_code == 404


def test_config_resolve_explains_sources_and_reports_typos_with_suggestions(client):
    r = client.post("/api/config/resolve", json={"raw": CFG}, headers=H).json()
    assert r["config"]["model"]["name"] == "distilgpt2" and r["config_hash"]
    assert any(row["path"] == "model.name" and row["source"] == "file" for row in r["explain"])
    bad = client.post("/api/config/resolve", json={"raw": {**CFG, "trainnig": {"batch_size": 2}}}, headers=H)
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_config"
    assert any(i.get("suggestion") == "training" for i in bad.json()["error"]["issues"])


def test_data_profile_from_rows_and_from_upload_and_failures_are_structured(client):
    rows = [{"text": f"review number {i} " * 8, "label": i % 2} for i in range(40)]
    r = client.post("/api/data/profile", json={"rows": rows}, headers=H).json()
    assert r["status"] == "ok" and r["detection"]["canonical"] == "classification" and r["profile"]["n_classes"] == 2
    csv = "text,label\n" + "\n".join(f'"hello world {i} some more words",{i % 2}' for i in range(30))
    up = client.post("/api/data/upload?filename=../../evil name.csv", content=csv.encode(), headers=H).json()
    assert ".." not in up["path"] and up["bytes"] == len(csv.encode()) and len(up["sha256"]) == 64
    r2 = client.post("/api/data/profile", json={"upload_id": up["upload_id"]}, headers=H).json()
    assert r2["status"] == "ok" and r2["n_rows"] == 30
    missing = client.post("/api/data/profile", json={"path": "C:/no/such/file.csv"}, headers=H).json()
    assert missing["status"] == "error" and "no such file" in missing["error"]
    assert client.post("/api/data/profile", json={}, headers=H).status_code == 400
    assert client.post("/api/data/profile", json={"upload_id": "zzzz"}, headers=H).status_code == 400
    ask = client.post("/api/data/profile", json={"rows": [{"foo": i, "bar": i} for i in range(10)]}, headers=H).json()
    assert ask["status"] == "ask" and ask["detection"]["questions"]


def test_upload_over_the_cap_is_rejected_and_cleaned_up(client, tmp_path):
    big = b"x" * 20_000                                    # cap in this fixture is 0.01 MB = 10,485 bytes
    r = client.post("/api/data/upload?filename=big.bin", content=big, headers=H)
    assert r.status_code == 413
    assert not [p for p in (tmp_path / "uploads").rglob("*") if p.is_file()]


def test_check_endpoint_returns_the_advice_contract_for_what_if_machines(client):
    cfg = {"model": {"name": "Qwen/Qwen2.5-0.5B-Instruct", "precision": "fp32", "max_seq_length": 512}, "dataset": {"name": "imdb"}, "training": {"batch_size": 4}}
    r = client.post("/api/check", json={"config": cfg, "machine": {"cpu_ram_gb": 16}, "profile": {"n_rows": 1000, "response_tokens_max": 2}}, headers=H).json()
    assert r["advice"]["verdict"] in ("RUNS", "TIGHT", "WONT_RUN") and "Verdict" in r["text"] and r["advice"]["source"] == "static_estimate"
    t4 = client.post("/api/check", json={"config": cfg, "machine": "t4"}, headers=H).json()
    assert "Tesla T4" in t4["advice"]["machine"]
    assert client.post("/api/check", json={"config": {**cfg, "model": {"name": "nobody/nothing-here"}}, "machine": "t4"}, headers=H).status_code == 422


def test_eval_plan_endpoint(client):
    cfg = {**CFG, "evaluation": {"strategy": "class_match"}}
    r = client.post("/api/eval/plan", json={"config": cfg, "canonical": "classification"}, headers=H).json()
    assert r["primary"] and r["profile"]["output_kind"] == "closed_label"


def test_run_lifecycle_events_and_honest_executor_status(client):
    r = client.post("/api/runs", json={"config": CFG, "machine": {"cpu_ram_gb": 16}, "name": "demo"}, headers=H).json()
    assert r["executor"] == "not_implemented" and r["state"] == "queued"
    rid = r["run_id"]
    assert client.get(f"/api/runs/{rid}", headers=H).json()["state"] == "queued"
    assert [x["run_id"] for x in client.get("/api/runs", headers=H).json()] == [rid]
    assert client.post(f"/api/runs/{rid}/stop", headers=H).json() == {"requested": True}
    assert client.get("/api/runs/nope", headers=H).status_code == 404
    assert client.get("/api/runs/..%2f..%2fetc/metrics", headers=H).status_code in (404, 400)


def test_sse_replays_the_log_then_follows_live_events(tmp_path):
    """Starlette's TestClient buffers whole responses, so streaming is tested against a real server on a free port."""
    import socket
    import time

    import httpx
    import uvicorn

    app = create_app(tmp_path, token=TOKEN, local_machine=cpu_machine(16), allow_network=False)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        base = f"http://127.0.0.1:{port}"
        rid = httpx.post(f"{base}/api/runs", json={"config": CFG, "machine": {"cpu_ram_gb": 16}}, headers=H, timeout=30).json()["run_id"]
        app.state.store.emit(rid, "tick", {"i": 1})
        seen = []
        with httpx.stream("GET", f"{base}/api/runs/{rid}/events", headers=H, timeout=10) as resp:
            assert resp.headers["content-type"].startswith("text/event-stream")
            threading.Timer(0.3, lambda: app.state.store.emit(rid, "live", {"i": 2})).start()
            for line in resp.iter_lines():
                seen.append(line)
                if line.startswith("event: live"):
                    break
        text = chr(10).join(seen)
        assert "event: state" in text and "event: tick" in text and "event: live" in text and text.index("event: tick") < text.index("event: live")
        with pytest.raises(httpx.ReadTimeout):               # Last-Event-ID past the end: nothing to replay, so the stream just waits
            with httpx.stream("GET", f"{base}/api/runs/{rid}/events", headers={**H, "Last-Event-ID": "1000"}, timeout=2) as resp:
                for _ in resp.iter_lines():
                    pass
    finally:
        server.should_exit = True
        th.join(timeout=10)


def test_block_mode_refuses_a_run_that_cannot_fit(tmp_path):
    app = create_app(tmp_path, token=TOKEN, local_machine=cpu_machine(4), allow_network=False)
    cfg = {"model": {"name": "Qwen/Qwen2.5-7B-Instruct", "precision": "bf16", "max_seq_length": 2048}, "dataset": {"name": "x"}, "fit": {"mode": "block"}}
    with TestClient(app, base_url="http://localhost") as c:
        r = c.post("/api/runs", json={"config": cfg, "machine": {"cpu_ram_gb": 4}}, headers=H)
        assert r.status_code == 409 and r.json()["error"]["code"] == "wont_run"
        assert c.get("/api/runs", headers=H).json() == []


def test_server_refuses_a_non_loopback_bind_without_the_flag(tmp_path):
    from infinitune.service.app import serve
    with pytest.raises(SystemExit, match="loopback"):
        serve(tmp_path, host="0.0.0.0", port=0)


def test_errors_never_include_tracebacks(client):
    r = client.post("/api/check", json={"config": "not a dict"}, headers=H)
    assert r.status_code >= 400 and "Traceback" not in r.text and "File \"" not in r.text
