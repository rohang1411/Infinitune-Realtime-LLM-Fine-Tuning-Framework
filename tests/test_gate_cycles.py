"""Gate cycles on a (tiny, CPU) fine-tune: the plan is followed, every cycle is recorded with its decision, a restart reads finished cycles back, and the
results are filed in the studies ledger once."""

import random

import pytest

from infinitune.bench import gate_cycles as G


def test_flip_labels_changes_exactly_the_requested_share_and_is_repeatable():
    rows = [{"input": f"r{i}", "label": "positive" if i % 2 else "negative"} for i in range(100)]
    a, b = G.flip_labels(rows, 0.25, 7), G.flip_labels(rows, 0.25, 7)
    assert a == b and sum(x["label"] != y["label"] for x, y in zip(a, rows)) == 25
    assert rows[0]["label"] == "negative"                                         # the input rows are not modified
    assert G.flip_labels(rows, 0.0, 1) == rows and all(x["label"] != y["label"] for x, y in zip(G.flip_labels(rows, 1.0, 1), rows))


def test_summary_counts_come_only_from_recorded_decisions():
    cycles = [{"level": "clean", "status": "ok", "promoted": True, "candidate_score": 0.9, "incumbent_score": 0.88, "delta": 0.02},
              {"level": "clean", "status": "ok", "promoted": False, "candidate_score": 0.85, "incumbent_score": 0.88, "delta": -0.03},
              {"level": "flip50", "status": "error", "promoted": False}]
    s = {x["level"]: x for x in G.summarise(cycles, G.LEVELS)}
    assert (s["clean"]["cycles"], s["clean"]["promoted"], s["clean"]["refused"], s["clean"]["promote_rate"]) == (2, 1, 1, 0.5)
    assert s["clean"]["promote_rate_ci95"][0] < 0.5 < s["clean"]["promote_rate_ci95"][1] and abs(s["clean"]["mean_delta"] + 0.005) < 1e-9
    assert s["flip50"]["cycles"] == 0 and s["flip50"]["failed_cycles"] == 1 and s["flip50"]["promote_rate"] is None       # a failed cycle is not counted as a refusal


def _imdb_like(p, n_train, n_eval, seed):
    rng = random.Random(seed)
    pos, neg = ["great", "superb", "wonderful", "brilliant"], ["awful", "dreadful", "boring", "terrible"]

    def row(i):
        lab = rng.choice(["positive", "negative"])
        return {"input": f"This was a {rng.choice(pos if lab == 'positive' else neg)} {rng.choice(['film', 'movie'])} number {i}", "label": lab}
    return [row(i) for i in range(n_train)], [row(10_000 + i) for i in range(n_eval)]


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("distilgpt2")
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")


def test_a_tiny_gate_run_records_every_cycle_resumes_and_is_filed_once(tmp_path, tok):
    levels = (G.Level("clean", "clean"), G.Level("flip50", "flip", 0.5))
    kw = dict(device="cpu", precision="fp32", reps=1, levels=levels, steps=25, n_eval=40, loaders={"imdb": _imdb_like}, tokenizer=tok)
    res = G.run_gate_cycles(tmp_path, **kw)
    assert res["status"] == "ok", res.get("reason") or [c.get("reason") for c in res["cycles"]]
    assert res["v1"]["promoted"] is True                                          # the first model beats the untuned base (which never answers with a label word)
    ids = [c["cycle"] for c in res["cycles"]]
    assert ids == ["v1", "clean_rep1", "flip50_rep1"]
    for c in res["cycles"][1:]:
        assert c["incumbent"] == "v1" and c["promoted"] == (c["gate_promote"] is True) and c["n"] == 40 and len(c["train_rows_sha"]) == 16
    assert len({c["train_rows_sha"] for c in res["cycles"]}) == 3                  # every cycle trained on its own rows
    cfg = res["config"]
    assert cfg["n_eval"] == 40 and cfg["gate"]["alpha"] == 0.05 and len(cfg["eval_rows_sha"]) == 16 and res["environment"] and res["provenance"]["config_hash"]
    for c in res["cycles"]:
        assert c["scores"] and len(c["scores"]["candidate"]) == len(c["scores"]["incumbent"]) == 40 and c["scores"]["eval_sha"]       # per-example scores are kept
    sw = {r["level"]: r for r in res["margin_sweep"]["levels"]}
    assert set(sw) == {"clean", "flip50"} and all(r["cycles"] == 1 for r in sw.values())
    for r in sw.values():
        k = [r["promoted_by_margin"][str(m)] for m in res["margin_sweep"]["margins"]]
        assert k == sorted(k)                                                                  # a looser margin never promotes fewer
    out = tmp_path / "bench" / res["name"]
    assert (out / "report.md").is_file() and len((out / "cycles.jsonl").read_text(encoding="utf-8").splitlines()) == 3

    again = G.run_gate_cycles(tmp_path, **kw)                                      # nothing is trained again
    assert [c["run_id"] for c in again["cycles"]] == [c["run_id"] for c in res["cycles"]]
    assert len((out / "cycles.jsonl").read_text(encoding="utf-8").splitlines()) == 3

    from infinitune.bench import studies
    sd = tmp_path / "studies"
    first = studies.ingest_studies(out, sd, "tiny test", ["test"])
    assert len(first["added"]) == 1 and studies.ingest_studies(out, sd, "tiny test", ["test"]) == {"added": [], "skipped_duplicates": first["added"]}
    md = studies.render_studies_md(sd)
    assert "50% of labels flipped" in md and first["added"][0] in md and studies.load(sd)[0]["label"] == "tiny test"


def test_the_offline_margin_sweep_admits_a_slightly_worse_candidate_only_under_a_loose_enough_margin():
    rng = random.Random(3)
    inc = [1.0 if rng.random() < 0.88 else 0.0 for _ in range(500)]
    cand = list(inc)
    for i in rng.sample([i for i, v in enumerate(inc) if v == 1.0], 8):                          # the candidate gets 8 of 500 more rows wrong: about -1.6 points
        cand[i] = 0.0
    row = {"cycle": "clean_rep1", "level": "clean", "status": "ok", "scores": {"eval_sha": "x", "candidate": G._bits(cand), "incumbent": G._bits(inc)}}
    gate = {"primary": "accuracy", "higher_is_better": True, "noninferiority_margin": 0.0, "require_improvement": False, "alpha": 0.05, "min_n": 200,
            "guardrail_tolerance": {}, "draws": 1000, "seed": 0}
    sw = G.regate_sweep([row], (G.Level("clean", "clean"),), gate, margins=(0.0, 0.05))
    assert sw["levels"][0]["promoted_by_margin"] == {"0.0": 0, "0.05": 1}
    assert G._unbits(row["scores"], "candidate") == cand
