"""Training-speed comparison: the summary maths, and a tiny CPU run of both systems on the same rows."""

import random

import pytest

from infinitune.bench import throughput as H


def test_summary_uses_medians_and_leaves_missing_systems_out():
    rows = [{"system": "infinitune", "tokens_per_second": 120.0, "train_seconds": 10.0, "peak_gpu_gb": 3.0, "first_loss": 2.0, "last_loss": 1.0},
            {"system": "infinitune", "tokens_per_second": 100.0, "train_seconds": 12.0, "peak_gpu_gb": 3.2, "first_loss": 2.0, "last_loss": 1.1},
            {"system": "hf_trainer", "tokens_per_second": 80.0, "train_seconds": 15.0, "peak_gpu_gb": 4.0, "first_loss": 2.0, "last_loss": 1.0}]
    s = H.summarise(rows)
    assert s["systems"]["infinitune"]["tokens_per_second"] == 110.0 and s["systems"]["infinitune"]["tokens_per_second_range"] == [100.0, 120.0]
    assert abs(s["speed_ratio_infinitune_over_hf"] - 1.375) < 1e-9 and abs(s["peak_gpu_ratio_infinitune_over_hf"] - 0.775) < 1e-9
    only = H.summarise(rows[:2])
    assert "speed_ratio_infinitune_over_hf" not in only and "hf_trainer" not in only["systems"]
    cpu = H.summarise([{"system": "infinitune", "tokens_per_second": 5.0, "train_seconds": 1.0, "peak_gpu_gb": None, "first_loss": 1.0, "last_loss": 1.0}])
    assert cpu["systems"]["infinitune"]["peak_gpu_gb"] is None                     # no GPU, no memory figure: it is not invented


def _imdb_like(p, n_train, n_eval, seed):
    rng = random.Random(seed)
    pos, neg = ["great", "superb", "wonderful", "brilliant"], ["awful", "dreadful", "boring", "terrible"]

    def row(i):
        lab = rng.choice(["positive", "negative"])
        return {"input": f"This was a {rng.choice(pos if lab == 'positive' else neg)} {rng.choice(['film', 'movie'])} number {i}", "label": lab}
    return [row(i) for i in range(n_train)], [row(10_000 + i) for i in range(n_eval)]


def test_both_systems_train_the_same_rows_on_cpu_and_the_result_is_written(tmp_path):
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("distilgpt2")
        load = lambda: transformers.AutoModelForCausalLM.from_pretrained("distilgpt2")        # noqa: E731
        load()
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")
    res = H.run_throughput(tmp_path, presets=("imdb-distilgpt2",), steps=5, rounds=1, device="cpu", precision="fp32", loaders={"imdb": _imdb_like}, tokenizer=tok, model_factory=load)
    assert res["status"] == "ok", [c.get("error") for c in res["cases"]]
    case = res["cases"][0]
    by = {r["system"]: r for r in case["rounds"]}
    assert set(by) == {"infinitune", "infinitune_autocast", "hf_trainer"} and by["infinitune"]["steps"] == by["infinitune_autocast"]["steps"] == by["hf_trainer"]["steps"] == 5
    assert by["infinitune"]["autocast"] is None and by["infinitune_autocast"]["autocast"] is None          # autocast is a CUDA setting: on CPU it is recorded as not applied
    assert case["summary"]["speed_ratio_autocast_over_hf"] > 0
    for r in by.values():
        assert r["tokens_per_second"] > 0 and r["train_seconds"] > 0 and r["peak_gpu_gb"] is None and r["first_loss"] is not None
    a, b = by["infinitune"]["tokens"], by["hf_trainer"]["tokens"]
    assert 0.6 < a / b < 1.6                                                       # same row pool, different random order: the token counts are of the same size
    assert case["summary"]["speed_ratio_infinitune_over_hf"] > 0 and len(case["train_rows_sha"]) == 16
    out = tmp_path / "bench" / "throughput"
    assert (out / "throughput_result.json").is_file() and "tokens/s" in (out / "report.md").read_text(encoding="utf-8") and not (out / "scratch").exists()
