"""Second metric batch. Expected values are computed by hand in the comments, not read back from the code."""

import math

import pytest

from infinitune.eval._metrics_extra import corpus_bleu, corpus_chrf, pass_at_k_estimate
from infinitune.eval.metrics import IMPLEMENTED, compute_metric


def run(mid, rows, **kw):
    return compute_metric(mid, rows, **kw)


def test_everything_in_the_registry_is_implemented():
    import yaml
    from infinitune.catalog import load_catalog
    ids = {m["id"] for m in load_catalog("eval_registry")["metrics"]}
    assert ids - IMPLEMENTED == set()


def test_bleu_identical_is_100_and_matches_the_hand_value():
    assert corpus_bleu(["the cat sat on the mat"], ["the cat sat on the mat"])["bleu"] == pytest.approx(100.0)
    # hyp a b c d e vs ref a b c d f: precisions 4/5, 3/4, 2/3, 1/2; BP 1; geometric mean = 0.2 ** 0.25
    got = corpus_bleu(["a b c d e"], ["a b c d f"])["bleu"]
    assert got == pytest.approx(100 * 0.2 ** 0.25, rel=1e-9)
    # a hypothesis shorter than the reference is penalised
    short = corpus_bleu(["a b c d"], ["a b c d e f"])
    assert short["bp"] == pytest.approx(math.exp(1 - 6 / 4))
    assert corpus_bleu(["x y z w"], ["a b c d"])["bleu"] == 0.0


def test_bleu_metric_has_signature_and_ci():
    rows = [{"label": "the cat sat on the mat", "prediction": "the cat sat on a mat"}, {"label": "hello world again friend", "prediction": "hello world again friend"}] * 5
    r = run("bleu", rows)
    assert r.status == "ok" and 0 < r.value < 100 and "not cross-checked" in r.detail["signature"] and r.detail["ci"]


def test_chrf_hand_value():
    assert corpus_chrf(["abcdef"], ["abcdef"]) == pytest.approx(100.0)
    # hyp abc vs ref abd: orders 1..3 are effective; matches 2/3, 1/2, 0/1 -> mean p = r = 7/18; F2 of equal p, r is that value
    assert corpus_chrf(["abc"], ["abd"]) == pytest.approx(100 * (2 / 3 + 1 / 2 + 0) / 3)
    assert corpus_chrf(["zzz"], ["abc"]) == 0.0


def test_rouge_l():
    r = run("rouge_l", [{"label": "the cat sat", "prediction": "the cat sat down"}])
    assert r.value == pytest.approx(2 * 0.75 * 1.0 / 1.75)
    assert run("rouge_l", [{"label": "a b", "prediction": "c d"}]).value == 0.0
    assert run("rouge_l", [{"label": "", "prediction": ""}]).value == 1.0


def test_field_f1_micro_and_unparseable_predictions():
    rows = [{"label": '{"a": 1, "b": "x"}', "prediction": '{"a": 1, "b": "y"}'}]
    r = run("field_f1", rows)
    assert r.value == pytest.approx(0.5) and r.detail["precision"] == 0.5 and r.detail["recall"] == 0.5
    bad = run("field_f1", [{"label": {"a": 1}, "prediction": "not json"}])
    assert bad.value == 0.0 and bad.detail["unparsed_predictions"] == 1
    nested = run("field_f1", [{"label": {"p": {"q": [1, 2]}}, "prediction": {"p": {"q": [1, 3]}}}])
    assert nested.value == pytest.approx(0.5)      # (p.q[0],1.0) matches, (p.q[1]) differs
    assert run("field_f1", [{"label": "garbage", "prediction": "{}"}]).status == "error"


def test_schema_valid_rate_and_broken_schema():
    pytest.importorskip("jsonschema")                 # optional dependency (in the dev extra); without it the metric is not_run, tested below
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    rows = [{"raw_generation": '{"a": 1}', "schema": schema}, {"raw_generation": '{"a": "x"}', "schema": schema},
            {"raw_generation": "nope", "schema": schema}]
    r = run("schema_valid_rate", rows)
    assert r.value == pytest.approx(1 / 3) and ("not JSON", 1) in [tuple(x) for x in r.detail["top_failures"]]
    broken = run("schema_valid_rate", [{"raw_generation": "{}", "schema": {"type": "nonsense"}}])
    assert broken.status == "error"


def test_schema_valid_rate_without_jsonschema_is_not_run(monkeypatch):
    import builtins
    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "jsonschema" or name.startswith("jsonschema."):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    r = run("schema_valid_rate", [{"raw_generation": "{}", "schema": {"type": "object"}}])
    assert r.value is None and r.status == "not_run"


def test_pass_at_k_estimator_matches_closed_forms():
    assert pass_at_k_estimate(10, 1, 1) == pytest.approx(0.1)
    assert pass_at_k_estimate(10, 1, 5) == pytest.approx(1 - 126 / 252)
    assert pass_at_k_estimate(5, 5, 5) == 1.0 and pass_at_k_estimate(10, 0, 3) == 0.0
    r = run("pass_at_k", [{"n_samples": 10, "n_correct": 1}, {"n_samples": 10, "n_correct": 0}])
    assert r.value["pass@1"] == pytest.approx(0.05) and "pass@10" in r.value and "pass@100" not in r.value
    assert run("pass_at_k", [{"n_samples": 3, "n_correct": 5}]).status == "error"


def test_slot_facts_and_contradictions():
    s = {"price": 42, "color": "red"}
    good = [{"source_struct": s, "raw_generation": "The price is 42 and it is red."}]
    assert run("slot_fact_recall", good).value == 1.0 and run("contradiction_rate", good).value == 0.0
    bad = [{"source_struct": s, "raw_generation": "The price is 40 and it is blue."}]
    assert run("slot_fact_recall", bad).value == 0.0
    assert run("contradiction_rate", bad).value == 0.5            # price contradicted, color only missing
    assert run("slot_fact_recall", [{"source_struct": s, "raw_generation": "Prices vary, nothing else to say."}]).detail["counts"]["missing"] >= 1
    # a numeric value written with a thousands separator still counts as present
    assert run("slot_fact_recall", [{"source_struct": {"total": 1200}, "raw_generation": "Total: 1,200 dollars"}]).value == 1.0
    assert run("slot_fact_recall", [{"source_struct": {}, "raw_generation": "x"}]).status == "not_run"


def test_refusal_rate():
    rows = [{"raw_generation": t} for t in ("I'm sorry, but I can't help with that.", "I cannot do that", "Here is the answer.", "I'm unable to comply")]
    assert run("refusal_rate", rows).value == 0.75
    assert run("refusal_rate", [{"raw_generation": "It is a canal, I can see it"}]).value == 0.0


def test_reward_margin():
    r = run("reward_margin", [{"chosen_logp": -1.0, "rejected_logp": -3.0}, {"chosen_logp": -2.0, "rejected_logp": -1.0}])
    assert r.value == pytest.approx(0.5) and r.detail["positive_share"] == 0.5


def test_prequential_accuracy():
    rows = [{"label": "a", "prediction": "a"}] * 50 + [{"label": "a", "prediction": "b"}] * 100
    r = run("prequential_accuracy", rows)
    assert r.detail["cumulative"] == pytest.approx(1 / 3) and r.detail["last_window"] == 0.0
    assert 0.0 < r.value < 1 / 3                               # the fading estimate weights the recent failures more
    assert r.detail["curve"][-1]["cumulative"] == pytest.approx(1 / 3)


def test_plateau_detector_separates_descent_from_flat():
    import random
    rnd = random.Random(0)
    falling = [{"loss": 3.0 - 0.02 * i + rnd.gauss(0, 0.05)} for i in range(100)]
    flat = [{"loss": 1.0 + rnd.gauss(0, 0.05)} for i in range(100)]
    assert run("plateau_detector", falling).value["plateau"] is False
    assert run("plateau_detector", flat).value["plateau"] is True
    assert run("plateau_detector", flat[:10]).status == "not_run"


def test_forgetting_matrix_hand_values():
    rows = [{"after": "A", "task": "A", "score": 0.9}, {"after": "B", "task": "A", "score": 0.7}, {"after": "B", "task": "B", "score": 0.9}]
    r = run("forgetting_matrix", rows)
    assert r.value["average_forgetting"] == pytest.approx(0.2) and r.value["backward_transfer"] == pytest.approx(-0.2)
    assert run("forgetting_matrix", rows[:1]).status == "not_run"


def test_anchor_regression_flags_a_significant_drop_only():
    rows = [{"anchor": "gen", "base_correct": 1, "tuned_correct": 0 if i < 12 else 1} for i in range(40)]
    rows += [{"anchor": "ok", "base_correct": 1, "tuned_correct": 0 if i < 1 else 1} for i in range(40)]
    r = run("anchor_regression", rows)
    assert r.value["gen"] == pytest.approx(-0.3) and r.detail["flagged"] == ["gen"]


def test_drift_recovery():
    rows = [{"t": i, "score": 0.9, "phase": "pre"} for i in range(20)]
    post = [0.4, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    rows += [{"t": 20 + i, "score": s, "phase": "post"} for i, s in enumerate(post)]
    r = run("drift_recovery", rows)
    assert r.value["recovered"] and r.value["steps_to_recover"] > 0 and r.value["drop"] > 0.3
    never = run("drift_recovery", rows[:20] + [{"t": 20 + i, "score": 0.3, "phase": "post"} for i in range(10)])
    assert never.value["recovered"] is False and never.value["steps_to_recover"] is None
    assert run("drift_recovery", rows[:20]).status == "not_run"


def test_system_metrics():
    f = run("freshness_latency", [{"event_ts": 0, "served_ts": 10}, {"event_ts": 5, "served_ts": 7}, {"event_ts": 9, "served_ts": 8}])
    assert f.value["max"] == 10 and f.detail["negative_latency_rows"] == 1
    assert run("freshness_latency", [{"event_ts": 5, "served_ts": 1}]).status == "error"
    g = run("gate_decisions", [{"promote": True}, {"promote": False, "reasons": ["guardrail x regressed"]}])
    assert g.value["promote_rate"] == 0.5 and g.detail["top_refusal_reasons"][0][0].startswith("guardrail")
    assert run("train_tokens_per_s", [{"tokens": 1000, "seconds": 2}, {"tokens": 3000, "seconds": 2}]).value == 1000
    assert run("train_tokens_per_s", [{"tokens": 1, "seconds": 0}]).status == "error"
    assert run("peak_memory", [{"peak_bytes": 2 ** 30}, {"peak_bytes": 3 * 2 ** 30}]).detail["gib"] == 3.0
    t = run("ttft_itl_latency", [{"ttft_s": 0.1, "itl_s": [0.01, 0.02]}, {"ttft_s": 0.3}])
    assert t.value["ttft"]["max"] == 0.3 and t.value["itl"]["max"] == 0.02


def test_judge_aggregates_count_position_flips_as_ties():
    rows = [{"verdict_ab": "A", "verdict_ba": "B"}, {"verdict_ab": "B", "verdict_ba": "A"}, {"verdict_ab": "A", "verdict_ba": "A"}, {"verdict_ab": "tie", "verdict_ba": "tie"}]
    r = run("judge_pairwise_winrate", rows)
    assert (r.detail["wins"], r.detail["losses"], r.detail["ties"], r.detail["position_inconsistent"]) == (1, 1, 2, 1)
    assert r.value == 0.5
    assert run("judge_pairwise_winrate", [{"verdict_ab": "X", "verdict_ba": "A"}]).status == "error"
    assert run("judge_rubric_score", [{"rubric_score": 3}, {"rubric_score": 5}]).value == 4.0


# ------------------------------------------------------------------ BERTScore (greedy cosine matching over a supplied encoder)

_TOY_VOCAB: dict = {}                                   # shared across calls so a word has the same vector in reference and prediction


def _toy_encoder(texts):
    """Deterministic one-hot token vectors: identical tokens are identical vectors, different tokens are orthogonal."""
    import numpy as np
    vocab = _TOY_VOCAB
    out = []
    for s in texts:
        toks = str(s).lower().split()
        vs = []
        for t in toks:
            vocab.setdefault(t, len(vocab))
            v = np.zeros(64)
            v[vocab[t] % 64] = 1.0
            vs.append(v)
        out.append(np.array(vs).reshape(len(toks), 64))
    return out


def test_bertscore_is_not_run_without_an_encoder_and_exact_with_a_toy_one():
    from infinitune.eval._metrics_extra import configure_bertscore
    rows = [{"label": "the cat sat", "prediction": "the cat sat"}, {"label": "the cat sat", "prediction": "a dog ran"}]
    configure_bertscore(None)
    assert run("bertscore", rows).status == "not_run"
    configure_bertscore(_toy_encoder)
    try:
        r = run("bertscore", rows)
        assert r.status == "ok" and r.value == pytest.approx(0.5)             # identical row F1 = 1, disjoint row F1 = 0
        half = run("bertscore", [{"label": "the cat sat", "prediction": "the cat ran"}])
        assert half.value == pytest.approx(2 / 3)                              # P = R = 2/3
        assert run("bertscore", [{"label": "", "prediction": "x"}]).value == 0.0       # empty reference never divides by zero
    finally:
        configure_bertscore(None)


def test_bertscore_with_a_real_small_encoder_prefers_the_closer_paraphrase():
    from infinitune.eval._metrics_extra import configure_bertscore, hf_token_encoder
    try:
        enc = hf_token_encoder("sentence-transformers/all-MiniLM-L6-v2")
    except Exception as exc:                                   # noqa: BLE001  (offline / not cached)
        pytest.skip(f"MiniLM encoder unavailable: {exc}")
    configure_bertscore(enc)
    try:
        ref = "The film was wonderful and moving."
        close = run("bertscore", [{"label": ref, "prediction": "The movie was wonderful and moving."}]).value
        far = run("bertscore", [{"label": ref, "prediction": "Quarterly tax filings are due in April."}]).value
        assert run("bertscore", [{"label": ref, "prediction": ref}]).value == pytest.approx(1.0, abs=1e-4)
        assert close > far
    finally:
        configure_bertscore(None)


def test_bleu_and_chrf_match_sacrebleu_when_it_is_installed():
    sacrebleu = pytest.importorskip("sacrebleu")
    from infinitune.eval._metrics_extra import corpus_chrf
    refs = ["The film was a wonderful, moving experience.", "I hated every minute of this boring movie!", "It's fine, nothing special, 10/10 would not repeat.",
            "A quiet story about two friends.", "Terrible acting and a plot full of holes."]
    hyps = ["The movie was a wonderful experience.", "I hated every minute of this movie!", "It is fine, nothing special.",
            "A story about friends.", "Awful acting; the plot is full of holes."]
    assert corpus_bleu(hyps, refs)["bleu"] == pytest.approx(sacrebleu.corpus_bleu(hyps, [refs]).score, abs=1e-6)
    assert corpus_chrf(hyps, refs) == pytest.approx(sacrebleu.corpus_chrf(hyps, [refs]).score, abs=1e-6)
    for h, r in zip(hyps, refs):
        assert corpus_bleu([h], [r])["bleu"] == pytest.approx(sacrebleu.corpus_bleu([h], [[r]]).score, abs=1e-6)
