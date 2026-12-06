"""Serving study: the measurement helpers, the server process manager, and a whole run on CPU with the engines replaced by fakes (no vLLM or llama.cpp here)."""

import random
import sys
import textwrap
import time

import pytest

from infinitune.bench import serving_study as S
from infinitune.serve.backend import GenRequest, GenResult, ServingBackend


class Fake(ServingBackend):
    name = "fake"

    def __init__(self, delay=0.0, fail_adapter=None, suffix=""):
        self.ad, self.delay, self.fail_adapter, self.suffix = {}, delay, fail_adapter, suffix

    def apply_adapter(self, version, uri, digest=None):
        self.ad[version] = uri

    def versions(self):
        return list(self.ad)

    def generate_batch(self, requests):
        time.sleep(self.delay)
        return [GenResult(text=f"{r.adapter}:{(r.prompt or '')[:6]}{self.suffix}", prompt_tokens=3, completion_tokens=5, adapter=r.adapter,
                          error=("boom" if r.adapter == self.fail_adapter else None)) for r in requests]


def test_throughput_counts_tokens_and_failed_requests_separately():
    b = Fake(delay=0.01)
    t = S.measure_throughput(b, ["alpha beta", "gamma"], adapter="v1", concurrency=4, n_requests=10, max_new_tokens=8)
    assert t["requests"] == 10 and t["completion_tokens"] == 50 and t["errors"] == 0 and t["tokens_per_second"] > 0 and t["wave_seconds_median"] >= 0.01
    bad = S.measure_throughput(Fake(fail_adapter="v1"), ["x"], adapter="v1", concurrency=2, n_requests=4, max_new_tokens=8)
    assert bad["errors"] == 4 and bad["completion_tokens"] == 0 and bad["first_error"] == "boom"          # failures are not counted as generated tokens


def test_swap_loads_the_second_adapter_and_runs_a_mixed_batch():
    b = Fake()
    r = S.measure_swap(b, "v2", "/path/v2", "v1", ["hello world"], max_new_tokens=4)
    assert b.ad == {"v2": "/path/v2"} and r["mixed_batch_errors"] == 0 and r["first_request_after_swap_seconds"] >= 0 and r["second_adapter_load_seconds"] >= 0
    again = S.measure_swap(Fake(), "v2", "/x", "v1", ["p"], max_new_tokens=4, load=False)
    assert again["second_adapter_load_seconds"] < 0.01                                                    # nothing loaded: the engine already had it


def test_agreement_reports_exact_matches_and_where_the_texts_part():
    a = S.agreement(["same text", "abcdef", "xyz"], ["same text", "abcxyz", "xyz"])
    assert a["n"] == 3 and abs(a["exact_match"] - 2 / 3) < 1e-3 and a["examples"][0]["common_prefix_chars"] == 3
    assert S.agreement([], [])["exact_match"] is None


def test_server_process_waits_for_health_reports_early_exit_and_stops(tmp_path):
    port = S._free_port()
    script = tmp_path / "srv.py"
    script.write_text(textwrap.dedent(f"""
        import http.server
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
            def log_message(self, *a): pass
        http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
    """), encoding="utf-8")
    with S.ServerProcess([sys.executable, str(script)], tmp_path / "s.log", health_url=f"http://127.0.0.1:{port}/health", startup_timeout=60) as srv:
        assert srv.proc.poll() is None
    assert srv.proc.poll() is not None                                                                    # stopped on exit
    bad = tmp_path / "bad.py"
    bad.write_text("import sys; print('no such model: x'); sys.exit(3)", encoding="utf-8")
    with pytest.raises(RuntimeError, match="(?s)exited with code 3.*no such model"):
        S.ServerProcess([sys.executable, str(bad)], tmp_path / "b.log", health_url=f"http://127.0.0.1:{S._free_port()}/h", startup_timeout=30).start()


def test_commands_and_availability_checks():
    c = S.vllm_command("py", "Qwen/Qwen2.5-0.5B", 8001)
    assert c[:3] == ["py", "-m", "vllm.entrypoints.openai.api_server"] and "--enable-lora" in c and c[c.index("--port") + 1] == "8001"
    l = S.llama_server_command("llama-server", "base.gguf", ["a.gguf", "b.gguf"], 8002)
    assert l.count("--lora") == 2 and l[l.index("-m") + 1] == "base.gguf"
    assert S.python_has(sys.executable, "definitely_not_a_module_xyz") is None and S.python_has(sys.executable, "json")


def _imdb_like(p, n_train, n_eval, seed):
    rng = random.Random(seed)
    pos, neg = ["great", "superb", "wonderful", "brilliant"], ["awful", "dreadful", "boring", "terrible"]

    def row(i):
        lab = rng.choice(["positive", "negative"])
        return {"input": f"This was a {rng.choice(pos if lab == 'positive' else neg)} {rng.choice(['film', 'movie'])} number {i}", "label": lab}
    return [row(i) for i in range(n_train)], [row(10_000 + i) for i in range(n_eval)]


def test_a_whole_study_runs_on_cpu_records_each_engine_honestly_and_files_once(tmp_path):
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("distilgpt2")
        load = lambda: transformers.AutoModelForCausalLM.from_pretrained("distilgpt2")        # noqa: E731
        load()
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")

    def fake_engine(suffix):
        def run(ctx):
            r = S._engine_run(Fake(suffix=suffix), ctx["bundles"], ctx["prompts"], concurrency=ctx["concurrency"], n_requests=ctx["n_requests"], max_new_tokens=ctx["max_new_tokens"], n_agree=ctx["n_agree"])
            r["device"] = "cpu"
            return r
        return run

    def not_installed(ctx):
        raise S._NotRun("vLLM is not importable")
    res = S.run_serving_study(tmp_path, engines=("peft", "vllm", "llamacpp"), steps=8, concurrency=(1, 2), n_requests=4, max_new_tokens=4, n_agree=3, device="cpu", precision="fp32",
                              preset="imdb-distilgpt2", loaders={"imdb": _imdb_like}, tokenizer=tok, model_factory=load,
                              runners={"peft": fake_engine(""), "vllm": not_installed, "llamacpp": fake_engine("!")})
    by = {e["engine"]: e for e in res["engines"]}
    assert res["status"] == "ok" and by["peft"]["status"] == "ok" and by["vllm"]["status"] == "not_run" and "not importable" in by["vllm"]["reason"]
    assert sorted(res["adapters"]["bundles"]) == ["v1", "v2"] and all((__import__("pathlib").Path(b) / "manifest.json").is_file() for b in res["adapters"]["bundles"].values())
    assert [t["concurrency"] for t in by["peft"]["throughput"]] == [1, 2] and by["peft"]["swap"]["mixed_batch_errors"] == 0
    assert by["llamacpp"]["agreement_with_peft"]["exact_match"] == 0.0 and by["llamacpp"]["agreement_with_peft"]["n"] == 3        # the fake adds a suffix, so no text matches
    assert "agreement_with_peft" not in by["peft"] and "agreement_with_peft" not in by["vllm"]
    out = tmp_path / "bench" / "serving"
    assert (out / "serving_result.json").is_file() and "not_run" in (out / "report.md").read_text(encoding="utf-8")
    from infinitune.bench import studies
    first = studies.ingest_studies(out, tmp_path / "studies", "t", [])
    assert len(first["added"]) == 1 and "Serving: PEFT, vLLM, llama.cpp" in studies.render_studies_md(tmp_path / "studies")
