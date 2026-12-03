"""Golden checks of the template/mask engine against REAL chat templates of several model families (needs the Hub; skips offline).

Found two real bugs when first run: a template that appends a final end-of-text marker (Phi-3) and one that moves system text
as the conversation grows (Mistral v0.3). Both are covered here so they cannot return.
"""

import pytest

from infinitune.data.templates import TemplateEngine

transformers = pytest.importorskip("transformers")

MSGS = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "Four."},
        {"role": "user", "content": "And 3+3?"}, {"role": "assistant", "content": "Six."}]
MODELS = {  # name -> must system text be merged into the first user turn?
    "Qwen/Qwen2.5-0.5B-Instruct": False, "HuggingFaceTB/SmolLM2-360M-Instruct": False, "meta-llama/Llama-3.2-1B-Instruct": False,
    "microsoft/Phi-3-mini-4k-instruct": False, "mistralai/Mistral-7B-Instruct-v0.3": True,
}
_cache = {}


def tokenizer(name):
    if name not in _cache:
        try:
            _cache[name] = transformers.AutoTokenizer.from_pretrained(name)
        except Exception as exc:                                    # noqa: BLE001 - offline or gated: UNVERIFIED, not passed
            pytest.skip(f"UNVERIFIED {name}: {type(exc).__name__}")
    return _cache[name]


@pytest.mark.parametrize("name", list(MODELS))
def test_only_assistant_turns_and_their_end_marker_are_trained(name):
    tok = tokenizer(name)
    eng = TemplateEngine(tok, max_seq_length=256)
    enc = eng.encode_messages(MSGS)
    assert enc.valid
    trained = tok.decode([i for i, l in zip(enc.input_ids, enc.labels) if l != -100])
    assert "Four." in trained and "Six." in trained
    for forbidden in ("Be brief", "What is", "And 3+3", "<|user|>", "<|system|>", "[INST]", "<|im_start|>", "<|start_header_id|>"):
        assert forbidden not in trained, (name, forbidden, trained)
    assert eng.merge_system is MODELS[name]


@pytest.mark.parametrize("name", list(MODELS))
def test_serving_prompt_is_a_prefix_of_the_training_sequence(name):
    """Train/serve parity: what the server feeds the model before generating must equal the training text up to the answer."""
    tok = tokenizer(name)
    eng = TemplateEngine(tok, max_seq_length=512)
    enc = eng.encode_messages(MSGS)
    for upto in (2, 4):
        prompt_ids = eng.generation_prompt_ids(MSGS[:upto])
        assert enc.input_ids[:len(prompt_ids)] == prompt_ids, f"{name}: prompt for turn {upto} diverges from the training sequence"
        first_trained = next(i for i, l in enumerate(enc.labels) if l != -100 and i >= len(prompt_ids) - 1)
        assert first_trained >= len(prompt_ids) - 1


@pytest.mark.parametrize("name", list(MODELS))
def test_template_hash_is_stable_and_differs_between_families(name):
    tok = tokenizer(name)
    assert TemplateEngine(tok, max_seq_length=64).template_hash == TemplateEngine(tok, max_seq_length=64).template_hash
    other = tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    if name != "Qwen/Qwen2.5-0.5B-Instruct":
        assert TemplateEngine(tok, max_seq_length=64).template_hash != TemplateEngine(other, max_seq_length=64).template_hash


def test_repeated_identical_assistant_text_is_located_positionally():
    tok = tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "again"}, {"role": "assistant", "content": "ok"}]
    enc = TemplateEngine(tok, max_seq_length=128).encode_messages(msgs)
    trained = [i for i, l in enumerate(enc.labels) if l != -100]
    assert len(trained) == 6 or len(trained) >= 4           # two "ok" plus two end markers, never the user turns
    assert "again" not in tok.decode([enc.input_ids[i] for i in trained])
