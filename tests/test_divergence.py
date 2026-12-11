"""A diverged run must fail even when its loss stays finite (GPT-2's LayerNorm can keep a wrecked model's loss flat and finite).

Uses a tiny GPT-2 and tokenizer built here, so it needs no download and runs on every OS.
"""
import pytest

pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from test_cycle import GATE, ModelRegistry, cfg, rows, run_cycle  # noqa: E402
from infinitune.store.runs import RunStore  # noqa: E402
from infinitune.train import executor  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    d = tmp_path_factory.mktemp("tinygpt")
    texts = [r["input"] + " Sentiment: " + r["label"] for r in rows(400, 1)] * 3
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>", "<unk>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|endoftext|>", unk_token="<unk>", pad_token="<|endoftext|>")
    tok.save_pretrained(d)
    transformers.GPT2LMHeadModel(transformers.GPT2Config(vocab_size=len(tok), n_positions=128, n_embd=64, n_layer=2, n_head=2,
                                                         eos_token_id=tok.eos_token_id, bos_token_id=tok.eos_token_id)).save_pretrained(d)
    return str(d), tok


def _run(tmp_path, tiny, lr):
    path, tok = tiny
    c = cfg()
    c["model"]["name"], c["model"]["device"], c["training"]["learning_rate"] = path, "cpu", lr
    store = RunStore(tmp_path)
    try:
        return run_cycle(store, ModelRegistry(), c, records=rows(80, 3), gate=GATE, eval_records=rows(40, 4), tokenizer=tok)
    finally:
        store.close()


def test_a_finite_but_diverged_run_fails_on_its_weights(tmp_path, tiny):
    r = _run(tmp_path, tiny, 300.0)                     # loss stays finite and flat here; the adapter weights reach thousands
    assert not r.ok and "adapter weights reached magnitude" in r.reason and executor.ADAPTER_WEIGHT_LIMIT == 1e3


def test_a_healthy_run_is_not_flagged(tmp_path, tiny):
    r = _run(tmp_path, tiny, 3e-3)
    assert r.ok, r.reason
