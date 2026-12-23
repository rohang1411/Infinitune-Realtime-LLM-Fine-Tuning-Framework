"""The benchmark protocol itself: overrides, seeds, fair baselines, output cutting and data fingerprints (no model needed)."""
import dataclasses

import pytest

from infinitune.bench import tasks as T
from infinitune.bench.campaigns import CAMPAIGNS, get_campaign, total_minutes
from infinitune.bench.presets import PRESETS, apply_overrides, build_config, get_preset, parse_overrides


def test_overrides_change_only_what_is_named_keep_alpha_at_twice_the_rank_and_refuse_typos():
    p = get_preset("e2e-gpt2-medium")
    q = apply_overrides(p, parse_overrides(["lora_r=4", "learning_rate=1e-4", "label_masking=false"]))
    assert (q.lora_r, q.lora_alpha, q.learning_rate, q.label_masking) == (4, 8, 1e-4, False)
    assert dataclasses.replace(q, lora_r=p.lora_r, lora_alpha=p.lora_alpha, learning_rate=p.learning_rate, label_masking=True) == p      # nothing else moved
    assert apply_overrides(p, {"lora_r": "64", "lora_alpha": "16"}).lora_alpha == 16                                                        # an explicit alpha wins
    with pytest.raises(KeyError):
        apply_overrides(p, {"lora_rank": 4})
    with pytest.raises(ValueError):
        parse_overrides(["lora_r"])
    raw = build_config(q, seed=7)
    assert raw["splits"]["seed"] == 7 and raw["objective"]["label_masking"] is False and raw["lora"]["r"] == 4 and raw["lora"]["dropout"] == 0.05


def test_the_evaluation_rows_do_not_depend_on_the_training_seed_but_the_training_rows_do(monkeypatch):
    imdb = [{"text": f"review {i} " + ("great" if i % 2 else "awful"), "label": i % 2} for i in range(2000)]
    monkeypatch.setattr(T, "_hf", lambda names, split, config=None: imdb)
    p = dataclasses.replace(get_preset("imdb-distilgpt2"), max_steps=20, batch_size=4, grad_accum=1, eval_rows=40)
    tr1, ev1 = T.load_task(p, seed=1)
    tr2, ev2 = T.load_task(p, seed=2)
    assert ev1 == ev2 and T.rows_fingerprint(ev1) == T.rows_fingerprint(ev2)                   # same test set whatever the seed
    assert tr1 != tr2 and T.rows_fingerprint(tr1) != T.rows_fingerprint(tr2)                   # different training sample
    assert {r["label"] for r in ev1} == {"positive", "negative"} and sum(r["label"] == "positive" for r in ev1) == 20
    assert T.rows_fingerprint(ev1) != T.rows_fingerprint(list(reversed(ev1)))                  # the hash is order-sensitive


def test_alpaca_held_out_rows_are_fixed_and_never_in_the_training_sample(monkeypatch):
    rows = [{"instruction": f"do {i}", "input": "", "output": f"done {i}"} for i in range(500)]
    monkeypatch.setattr(T, "_hf", lambda names, split, config=None: rows)
    p = dataclasses.replace(get_preset("alpaca-qwen0.5b"), max_steps=10, batch_size=4, grad_accum=1, eval_rows=30)
    tr1, ev1 = T.load_task(p, seed=1)
    tr2, ev2 = T.load_task(p, seed=9)
    assert ev1 == ev2 and tr1 != tr2
    held = {r["prompt"] for r in ev1}
    assert not held & {r["prompt"] for r in tr1} and not held & {r["prompt"] for r in tr2}


def test_output_cutting_stops_a_run_on_base_model_inventing_the_next_example():
    assert T.clean_output("e2e", "Cotto is a pub.\nMeaning representation: name[X]") == "Cotto is a pub."
    assert T.clean_output("gsm8k", "so 4 * 3 = 12\n#### 12\nQuestion: next one") == "so 4 * 3 = 12\n#### 12"
    assert T.clean_output("imdb", " positive\n\nReview: blah") == "positive"
    assert T.clean_output("gsm8k", "plain answer 5") == "plain answer 5"


def test_few_shot_examples_come_from_training_rows_are_balanced_and_hashed():
    p = dataclasses.replace(get_preset("imdb-distilgpt2"), few_shot_k=4, few_shot_max_chars=20)
    train = [{"input": f"{'x' * 50} {i}", "label": "positive" if i % 2 == 0 else "negative"} for i in range(10)]
    text, meta = T.fewshot_prefix(p, train)
    assert meta["k"] == 4 and text.count("Sentiment: positive") == 2 and text.count("Sentiment: negative") == 2 and len(meta["prefix_sha256"]) == 16
    assert "x" * 21 not in text                                                               # long inputs are cut to few_shot_max_chars
    assert T.fewshot_prefix(dataclasses.replace(p, few_shot_k=0), train) == ("", {"k": 0})
    sft = dataclasses.replace(get_preset("gsm8k-qwen0.5b"), few_shot_k=2)
    t2, m2 = T.fewshot_prefix(sft, [{"prompt": "Question: 1+1?\nAnswer:", "completion": " 2\n#### 2"}, {"prompt": "Question: 2+2?\nAnswer:", "completion": " 4\n#### 4"}, {"prompt": "x", "completion": "y"}])
    assert m2["k"] == 2 and "#### 4" in t2 and "x" not in t2.replace("Answer", "")


def test_campaigns_list_known_presets_and_overrides_that_are_valid():
    for name in CAMPAIGNS:
        items = get_campaign(name)
        assert items and total_minutes(items) > 0
        for it in items:
            assert it.preset in PRESETS
            apply_overrides(get_preset(it.preset), it.overrides)                              # a typo in a campaign would fail here, not an hour into a session
    # no run is listed twice, except the 3B QLoRA run that "scale" (test 6) shares with "qlora" on purpose: a finished run is skipped, so naming both runs it once
    shared = {("gsm8k-qwen3b-qlora", 42, ())}
    keys = [(i.preset, i.seed, tuple(sorted(i.overrides.items()))) for n in CAMPAIGNS for i in get_campaign(n)]
    assert all(keys.count(k) == 1 for k in keys if k not in shared)
    assert all(keys.count(k) == 2 for k in shared)
