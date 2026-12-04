"""v1 online evaluator: an over-length prompt must keep its trailing task cue (left truncation), as training does.
Regression for the run10 gap: right truncation cut "Sentiment:" off every long review and scored it as off-format."""

from types import SimpleNamespace

import pytest
import torch
from jinja2 import Template


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        t = transformers.AutoTokenizer.from_pretrained("distilgpt2")
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")
    t.pad_token = t.eos_token
    return t


class _FakeModel:
    def __init__(self):
        self.seen = []

    def generate(self, input_ids=None, attention_mask=None, generation_config=None, **kw):
        self.seen.append(input_ids.clone())
        extra = torch.full((input_ids.shape[0], 1), 7, dtype=input_ids.dtype)
        return torch.cat([input_ids, extra], dim=1)


def test_long_prompts_keep_the_cue_and_the_tokenizer_is_restored(tok):
    from transformers import GenerationConfig
    from utils.eval_metrics_train import Evaluator
    ev = SimpleNamespace(tokenizer=tok, prompt_template=Template("Review: {{ input }}\nSentiment:"), generation_batch_size=2,
                         max_seq_length=32, device=torch.device("cpu"))
    cue = tok("\nSentiment:")["input_ids"]
    samples = [{"input": "word " * 200, "target": "positive"}, {"input": "short", "target": "negative"}]
    model = _FakeModel()
    before = (tok.padding_side, tok.truncation_side)
    recs = Evaluator._generate_batch_records(ev, model, samples, GenerationConfig(max_new_tokens=1))
    assert len(recs) == 2
    ids = model.seen[0]
    assert ids.shape[1] == 32
    long_row = ids[0].tolist()                       # left padding only affects the short row
    assert long_row[-len(cue):] == cue, "the task cue was truncated away"
    assert (tok.padding_side, tok.truncation_side) == before
