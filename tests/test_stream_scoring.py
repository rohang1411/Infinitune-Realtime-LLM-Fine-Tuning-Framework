"""Forced-choice scorer and the separate evaluation model (tiny hermetic GPT-2, CPU)."""

import copy
import random

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model

from infinitune.streaming import pools as P
from infinitune.streaming import scoring as S
from infinitune.testing import build_tiny_lm, build_tiny_tokenizer

LABELS = ["Sports", "Business News", "Tech", "Queer Voices"]
WORDS = "market music storm vote game star trade court school budget rocket planet river coffee garden bridge senate camera".split()
CORPUS = ["Headline: " + " ".join(WORDS[i:i + 6]) + "\nCategory: " + LABELS[i % 4] for i in range(len(WORDS) - 6)] * 6 + LABELS * 12


@pytest.fixture(scope="module")
def tok():
    t = build_tiny_tokenizer(CORPUS, vocab_size=500)
    t.pad_token = t.eos_token
    return t


def _rows(n, seed=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        k = rng.randint(2, 14)                                  # varied prompt lengths exercise left padding
        out.append(P.make_record(" ".join(rng.choice(WORDS) for _ in range(k)) + f" item {i}", rng.choice(LABELS), "2014-01-01"))
    return out


def _peft(tok, seed=0, dropout=0.0):
    torch.manual_seed(seed)
    base = build_tiny_lm(len(tok), n_layer=2, n_embd=32, n_positions=128, seed=seed)
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn", "c_proj"], lora_dropout=dropout, task_type="CAUSAL_LM")
    m = get_peft_model(base, cfg)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.2)
    return m, base, cfg


SPEC = S.ScorerSpec(labels=LABELS, max_seq_length=64)


def test_fast_scorer_equals_the_naive_reference(tok):
    m, _, _ = _peft(tok)
    m.eval()
    rows = _rows(23)
    ref = S.score_rows_naive(m, tok, rows, SPEC, "cpu")
    fast = S.score_rows(m, tok, rows, SPEC, "cpu", batch_size=5)
    assert np.allclose(ref.logp, fast.logp, atol=1e-4)
    assert (ref.pred == fast.pred).all() and ref.set_sha == fast.set_sha


def test_result_does_not_depend_on_batch_size(tok):
    m, _, _ = _peft(tok, seed=1)
    m.eval()
    rows = _rows(17, seed=3)
    a, b = S.score_rows(m, tok, rows, SPEC, "cpu", batch_size=1), S.score_rows(m, tok, rows, SPEC, "cpu", batch_size=16)
    assert np.allclose(a.logp, b.logp, atol=1e-4) and (a.pred == b.pred).all()


def test_label_that_is_a_token_prefix_of_another_is_refused(tok):
    with pytest.raises(ValueError, match="token-prefix"):
        S.label_token_ids(tok, S.ScorerSpec(labels=["Tech", "Tech News"], max_seq_length=64, score_eos=False))
    ids = S.label_token_ids(tok, S.ScorerSpec(labels=["Tech", "Tech News"], max_seq_length=64))      # with EOS scored they are distinct sequences
    assert ids[0][-1] == ids[1][-1] == tok.eos_token_id and ids[0] != ids[1][:len(ids[0])]
    with pytest.raises(ValueError):
        S.ScorerSpec(labels=["only"])


def test_long_prompt_is_truncated_from_the_left_so_the_cue_survives(tok):
    spec = S.ScorerSpec(labels=LABELS, max_seq_length=24)
    long_text = " ".join(WORDS * 5)
    ids = S.prompt_token_ids(tok, spec, long_text, max_label_len=max(len(x) for x in S.label_token_ids(tok, spec)))
    cue = tok.encode("\nCategory:", add_special_tokens=False)
    assert len(ids) <= 24 and ids[-len(cue):] == cue


def test_evaluation_model_is_in_eval_mode_and_deterministic(tok):
    train_m, _, cfg = _peft(tok, seed=2, dropout=0.5)             # heavy dropout on the training model
    train_m.train()
    ev = S.EvalModel(build_tiny_lm(len(tok), n_layer=2, n_embd=32, n_positions=128, seed=2), cfg, tok, SPEC, "cpu")
    ev.load_adapter(S.snapshot_adapter(train_m))
    assert not ev.model.training and not any(p.requires_grad for p in ev.model.parameters())
    rows = _rows(12, seed=4)
    a, b = ev.score(rows), ev.score(rows)
    assert np.array_equal(a.logp, b.logp)                          # dropout would make these differ
    ev.model.train()
    with pytest.raises(RuntimeError, match="train mode"):
        ev.score(rows)
    assert train_m.training                                        # scoring never touched the training model's mode


def test_evaluation_model_loads_exactly_the_candidate(tok):
    train_m, _, cfg = _peft(tok, seed=5)
    snap = S.snapshot_adapter(train_m)
    ev = S.EvalModel(build_tiny_lm(len(tok), n_layer=2, n_embd=32, n_positions=128, seed=5), cfg, tok, SPEC, "cpu")
    assert ev.current_digest() != S.adapter_digest(snap)           # starts as a different adapter
    assert ev.load_adapter(snap) == S.adapter_digest(snap) == ev.current_digest()
    rows = _rows(10, seed=6)
    train_m.eval()
    assert np.allclose(ev.score(rows).logp, S.score_rows(train_m, tok, rows, SPEC, "cpu").logp, atol=1e-5)   # same weights, same scores


def test_plain_load_state_dict_would_silently_load_nothing(tok):
    train_m, _, cfg = _peft(tok, seed=7)
    snap = S.snapshot_adapter(train_m)
    other, _, _ = _peft(tok, seed=8)
    before = S.adapter_digest(S.snapshot_adapter(other))
    other.load_state_dict(snap, strict=False)                      # the v1 bug: exported keys have no ".default."
    assert S.adapter_digest(S.snapshot_adapter(other)) == before != S.adapter_digest(snap)


def test_load_with_the_wrong_expected_digest_is_an_error(tok):
    train_m, _, cfg = _peft(tok, seed=9)
    ev = S.EvalModel(build_tiny_lm(len(tok), n_layer=2, n_embd=32, n_positions=128, seed=9), cfg, tok, SPEC, "cpu")
    with pytest.raises(S.AdapterLoadError):
        ev.load_adapter(S.snapshot_adapter(train_m), expect_digest="0" * 64)
    bad = {k: v for k, v in list(S.snapshot_adapter(train_m).items())[:-1]}     # a missing tensor
    with pytest.raises(S.AdapterLoadError):
        ev.load_adapter(bad)


def test_snapshot_is_independent_of_later_training(tok):
    m, _, _ = _peft(tok, seed=10)
    snap = S.snapshot_adapter(m)
    d0 = S.adapter_digest(snap)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(1.0)
    assert S.adapter_digest(snap) == d0 and S.adapter_digest(S.snapshot_adapter(m)) != d0


def test_set_hash_covers_rows_order_scorer_template_truncation(tok):
    rows = _rows(8)
    base = S.set_sha(rows, SPEC, tok)
    assert S.set_sha(list(rows), SPEC, tok) == base
    assert S.set_sha(rows[::-1], SPEC, tok) != base
    assert S.set_sha(rows[:-1], SPEC, tok) != base
    assert S.set_sha(rows, S.ScorerSpec(labels=LABELS, max_seq_length=32), tok) != base
    assert S.set_sha(rows, S.ScorerSpec(labels=LABELS, max_seq_length=64, prompt_template="Q: {{ input }}\nA:"), tok) != base
    assert S.set_sha(rows, S.ScorerSpec(labels=list(reversed(LABELS)), max_seq_length=64), tok) != base


def test_macro_f1_and_prediction_histogram_are_reported():
    r = S.ScoreResult(["a", "b", "c"], np.array([0, 0, 1, 1, 0]), np.array([0, 1, 1, 2, 0]), np.zeros((5, 3)))
    s = r.summary()
    assert s["n"] == 5 and s["accuracy"] == pytest.approx(3 / 5)
    assert s["predicted_histogram"] == {"a": 3, "b": 2, "c": 0}
    assert s["per_class_recall"] == {"a": 1.0, "b": 0.5, "c": 0.0}
    f1_a = 2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0)
    f1_b = 2 * 0.5 * 0.5 / (0.5 + 0.5)
    assert s["macro_f1"] == pytest.approx((f1_a + f1_b + 0.0) / 3)


def test_eos_scoring_fast_equals_naive_and_prefix_labels_work(tok):
    m, _, _ = _peft(tok, seed=11)
    m.eval()
    spec = S.ScorerSpec(labels=["Tech", "Tech News", "Sports"], max_seq_length=64)
    rows = [P.make_record(r["input"], ["Tech", "Tech News", "Sports"][i % 3], "2014-01-01") for i, r in enumerate(_rows(15, seed=9))]
    ref = S.score_rows_naive(m, tok, rows, spec, "cpu")
    fast = S.score_rows(m, tok, rows, spec, "cpu", batch_size=4)
    assert np.allclose(ref.logp, fast.logp, atol=1e-4) and (ref.pred == fast.pred).all()


def test_prompt_room_matches_training_with_and_without_eos_scoring(tok):
    text = " ".join(WORDS * 6)
    a = S.prompt_token_ids(tok, S.ScorerSpec(labels=LABELS, max_seq_length=30), text, 3 + 1)      # labels of 3 tokens + EOS = 4
    b = S.prompt_token_ids(tok, S.ScorerSpec(labels=LABELS, max_seq_length=30, score_eos=False), text, 3)
    assert len(a) == len(b) == 30 - 4
