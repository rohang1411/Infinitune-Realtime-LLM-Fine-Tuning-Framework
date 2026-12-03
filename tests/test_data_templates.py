import pytest

from infinitune.data.templates import (IGNORE, TemplateEngine, TemplateError, TemplateMismatch, pad_batch)
from infinitune.testing import NO_SYSTEM_CHAT_TEMPLATE, SIMPLE_CHAT_TEMPLATE, build_tiny_tokenizer

MSGS = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello there"},
        {"role": "assistant", "content": "hi"}, {"role": "user", "content": "how are you"}, {"role": "assistant", "content": "fine"}]


@pytest.fixture(scope="module")
def plain_tok():
    return build_tiny_tokenizer()


@pytest.fixture(scope="module")
def chat_tok():
    return build_tiny_tokenizer(chat_template=SIMPLE_CHAT_TEMPLATE)


def test_prompt_completion_masks_prompt_and_appends_eos(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=64)
    enc = eng.encode_prompt_completion("Review: great movie. Sentiment:", " positive")
    assert enc.valid and enc.input_ids[-1] == plain_tok.eos_token_id
    assert all(x == IGNORE for x in enc.labels[:enc.prompt_len])
    assert enc.labels[enc.prompt_len:] == enc.input_ids[enc.prompt_len:]
    assert len(enc.input_ids) == len(enc.labels) == len(enc.attention_mask)


def test_left_prompt_truncation_keeps_the_response(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=12)
    enc = eng.encode_prompt_completion("word " * 100, " positive")
    assert len(enc.input_ids) == 12 and enc.truncated and enc.n_trained >= 2
    resp = plain_tok.encode(" positive", add_special_tokens=False)
    assert enc.input_ids[-len(resp) - 1:-1] == resp


def test_response_longer_than_window_still_ends_with_eos(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=6)
    enc = eng.encode_prompt_completion("p", "long response " * 20)
    assert len(enc.input_ids) == 6 and enc.input_ids[-1] == plain_tok.eos_token_id and enc.prompt_len == 0


def test_right_truncation_mode(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=10, truncation_side="right")
    enc = eng.encode_prompt_completion("word " * 50, " positive")
    assert len(enc.input_ids) == 10 and enc.truncated and not enc.valid and enc.reason == "no_trained_tokens"


def test_label_masking_off_trains_everything(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=32, label_masking=False)
    enc = eng.encode_prompt_completion("a b", " c")
    assert enc.labels == enc.input_ids


def test_parity_with_the_trainers_function(plain_tok):
    trainer = pytest.importorskip("trainer")
    for side in ("left_prompt", "right"):
        for n in (8, 24, 128):
            for prompt, resp in (("Review: nice. Sentiment:", " positive"), ("x " * 90, " negative"), ("", " y"), ("short", "r " * 40)):
                ref = trainer.tokenize_with_label_masking(plain_tok, prompt, resp, n, True, side)
                got = TemplateEngine(plain_tok, max_seq_length=n, truncation_side=side).encode_prompt_completion(prompt, resp)
                assert list(ref["input_ids"]) == got.input_ids and list(ref["labels"]) == got.labels, (side, n, prompt[:10])


def test_chat_assistant_only_loss_multi_turn(chat_tok):
    eng = TemplateEngine(chat_tok, max_seq_length=200)
    enc = eng.encode_messages(MSGS)
    assert enc.valid
    trained_text = chat_tok.decode([t for t, l in zip(enc.input_ids, enc.labels) if l != IGNORE])
    assert "hi" in trained_text and "fine" in trained_text
    assert "hello" not in trained_text and "be brief" not in trained_text and "how are you" not in trained_text
    # the end-of-turn token is trained so the model learns to stop
    assert chat_tok.eos_token in trained_text


def test_preview_equals_what_the_trainer_sees(chat_tok):
    eng = TemplateEngine(chat_tok, max_seq_length=200)
    enc = eng.encode_messages(MSGS)
    prev = eng.preview(enc)
    assert [p["id"] for p in prev] == enc.input_ids
    assert [p["trained"] for p in prev] == [l != IGNORE for l in enc.labels]


def test_system_role_is_merged_when_template_rejects_it():
    tok = build_tiny_tokenizer(chat_template=NO_SYSTEM_CHAT_TEMPLATE)
    eng = TemplateEngine(tok, max_seq_length=200)
    assert eng.supports_system is False
    enc = eng.encode_messages(MSGS)
    assert enc.valid and "be brief" in enc.text and "[SYS]" not in enc.text
    assert "be brief" in eng.render_chat(MSGS[:2], add_generation_prompt=True)


def test_no_chat_template_falls_back_to_plain_roles(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=200)
    assert not eng.is_chat
    enc = eng.encode_messages(MSGS)
    assert enc.valid and "Assistant: hi" in enc.text
    trained = plain_tok.decode([t for t, l in zip(enc.input_ids, enc.labels) if l != IGNORE])
    assert "hi" in trained and "hello" not in trained


def test_truncated_conversation_without_assistant_tokens_is_invalid_not_trained(chat_tok):
    eng = TemplateEngine(chat_tok, max_seq_length=6)
    long_first = [{"role": "user", "content": "w " * 80}, {"role": "assistant", "content": "ok"}]
    enc = eng.encode_messages(long_first)
    assert enc.truncated
    # window keeps the tail, which contains the answer: still valid; flip the order to push the answer out
    mid = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "w " * 80}]
    enc2 = eng.encode_messages(mid)
    assert not enc2.valid and enc2.reason.startswith("no_trained_tokens")


def test_no_assistant_turn_is_invalid(chat_tok):
    enc = TemplateEngine(chat_tok, max_seq_length=50).encode_messages([{"role": "user", "content": "x"}])
    assert not enc.valid and enc.reason == "no_assistant_turn"


def test_generation_prompt_matches_training_prefix(chat_tok):
    eng = TemplateEngine(chat_tok, max_seq_length=200)
    train = eng.encode_messages(MSGS[:3])
    prompt_ids = eng.generation_prompt_ids(MSGS[:2])
    first_trained = next(i for i, l in enumerate(train.labels) if l != IGNORE)
    assert train.input_ids[:first_trained] == prompt_ids[:first_trained]


def test_template_hash_changes_with_template_and_guards_serving(plain_tok, chat_tok):
    a, b = TemplateEngine(plain_tok, max_seq_length=64), TemplateEngine(chat_tok, max_seq_length=64)
    assert a.template_hash != b.template_hash
    assert a.template_hash == TemplateEngine(plain_tok, max_seq_length=999).template_hash  # length is not part of the template
    a.check_template_compat(a.template_hash)
    with pytest.raises(TemplateMismatch):
        a.check_template_compat(b.template_hash)
    with pytest.raises(TemplateMismatch):
        a.check_template_compat(None)


def test_chunking_long_documents_masks_the_overlap(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=16)
    chunks = eng.chunk_text("the quick brown fox jumps over the lazy dog. " * 12, overlap=4)
    assert len(chunks) > 1
    assert all(len(c.input_ids) <= 16 for c in chunks)
    assert all(l == IGNORE for l in chunks[1].labels[:4]) and chunks[0].labels[0] != IGNORE


def test_classification_uses_jinja_templates(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=64)
    enc = eng.encode_classification({"input": "great", "label": "positive"}, "Review: {{ input }}\nSentiment:", " {{ target }}")
    assert plain_tok.decode(enc.input_ids).startswith("Review: great")
    assert plain_tok.decode([t for t, l in zip(enc.input_ids, enc.labels) if l != IGNORE]).startswith(" positive")


def test_pad_batch_never_touches_the_pad_token_and_masks_padding(plain_tok):
    eng = TemplateEngine(plain_tok, max_seq_length=32)
    encs = [eng.encode_prompt_completion("a", " b"), eng.encode_prompt_completion("a b c d e f", " g")]
    assert plain_tok.pad_token is None
    batch = pad_batch(encs, pad_id=0, multiple_of=4)
    assert batch["input_ids"].shape[1] % 4 == 0
    short = len(encs[0].input_ids)
    assert (batch["labels"][0, short:] == IGNORE).all() and (batch["attention_mask"][0, short:] == 0).all()
    assert plain_tok.pad_token is None


def test_bad_arguments():
    tok = build_tiny_tokenizer()
    with pytest.raises(ValueError):
        TemplateEngine(tok, max_seq_length=1)
    with pytest.raises(ValueError):
        TemplateEngine(tok, max_seq_length=10, truncation_side="middle")
    with pytest.raises(TemplateError):
        TemplateEngine(tok, max_seq_length=10).encode({"a": 1}, "preference")
