import math

import pytest
import torch

from infinitune.data.templates import IGNORE, TemplateEngine
from infinitune.testing import SIMPLE_CHAT_TEMPLATE, build_tiny_lm, build_tiny_tokenizer
from infinitune.train.lm_head import choose_response_only, full_loss, response_only_loss, supports_response_only
from infinitune.train.objectives import REGISTRY, dpo_loss, get_objective, kto_loss, orpo_loss


@pytest.fixture(scope="module")
def tok():
    return build_tiny_tokenizer(chat_template=SIMPLE_CHAT_TEMPLATE)


def _batch(tok, n=4, seq=40):
    eng = TemplateEngine(tok, max_seq_length=seq)
    encs = [eng.encode_prompt_completion(f"Review: movie number {i} was fine and long enough. Sentiment:", " positive" if i % 2 else " negative") for i in range(n)]
    from infinitune.data.templates import pad_batch
    return pad_batch(encs, pad_id=0)


def test_response_only_matches_full_loss_and_gradients(tok):
    model = build_tiny_lm(len(tok), seed=1).eval()          # eval: dropout would make two passes differ
    b = _batch(tok)
    model.zero_grad()
    full = full_loss(model, b["input_ids"], b["attention_mask"], b["labels"])
    full.backward()
    g_full = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    ro = response_only_loss(model, b["input_ids"], b["attention_mask"], b["labels"])
    ro.backward()
    assert abs(full.item() - ro.item()) < 1e-5
    for n, g in g_full.items():
        assert torch.allclose(g, dict(model.named_parameters())[n].grad, atol=1e-5), n


def test_response_only_matches_with_peft_lora(tok):
    peft = pytest.importorskip("peft")
    model = build_tiny_lm(len(tok), seed=2).eval()
    pm = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], task_type="CAUSAL_LM"))
    for n, p in pm.named_parameters():                     # make B non-zero so the adapter really matters
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)
    b = _batch(tok)
    pm.zero_grad(); f = full_loss(pm, b["input_ids"], b["attention_mask"], b["labels"]); f.backward()
    gf = {n: p.grad.clone() for n, p in pm.named_parameters() if p.grad is not None and "lora" in n}
    pm.zero_grad(); r = response_only_loss(pm, b["input_ids"], b["attention_mask"], b["labels"]); r.backward()
    assert abs(f.item() - r.item()) < 1e-5 and gf
    for n, g in gf.items():
        assert torch.allclose(g, dict(pm.named_parameters())[n].grad, atol=1e-5), n


def test_lm_head_only_sees_labeled_positions(tok):
    model = build_tiny_lm(len(tok), seed=3)
    seen = []
    model.lm_head.register_forward_hook(lambda m, i, o: seen.append(tuple(i[0].shape)))
    b = _batch(tok, n=4, seq=40)
    response_only_loss(model, b["input_ids"], b["attention_mask"], b["labels"])
    n_labeled = int((b["labels"][:, 1:] != IGNORE).sum())
    assert seen == [(n_labeled, model.config.n_embd)]
    assert n_labeled < b["input_ids"].numel() * 0.2         # the full path would have projected every position
    seen.clear()
    full_loss(model, b["input_ids"], b["attention_mask"], b["labels"])
    assert seen == [tuple(b["input_ids"].shape) + (model.config.n_embd,)]


def test_all_masked_batch_is_zero_not_nan(tok):
    model = build_tiny_lm(len(tok))
    b = _batch(tok)
    loss = response_only_loss(model, b["input_ids"], b["attention_mask"], torch.full_like(b["labels"], IGNORE))
    assert loss.item() == 0.0 and torch.isfinite(loss)
    loss.backward()


def test_unsupported_model_returns_none_and_objective_falls_back(tok):
    class Odd(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.lin = torch.nn.Linear(2, 2)
    assert supports_response_only(Odd())[0] is False
    assert response_only_loss(Odd(), torch.zeros(1, 3, dtype=torch.long), torch.ones(1, 3), torch.zeros(1, 3, dtype=torch.long)) is None


def test_choose_response_only_policy():
    assert choose_response_only("auto", 0.05, True) and not choose_response_only("auto", 0.9, True)
    assert not choose_response_only("auto", 0.05, False) and not choose_response_only("off", 0.05, True)
    assert choose_response_only("on", 0.9, True)
    with pytest.raises(RuntimeError):
        choose_response_only("on", 0.1, False)


def test_registry_has_the_planned_objectives():
    assert set(REGISTRY) == {"sft", "cpt", "classification", "dpo", "orpo", "kto"}
    with pytest.raises(KeyError):
        get_objective("rlhf")


def _one_step(model, loss):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    loss.backward(); opt.step()
    assert torch.isfinite(loss)
    assert any(not torch.equal(a, p) for a, p in zip(before, [p for p in model.parameters() if p.requires_grad]))


def _model(tok, seed=0):
    return build_tiny_lm(len(tok), seed=seed)


def test_sft_prompt_completion_one_step_uses_response_only(tok):
    obj = get_objective("sft")
    eng = TemplateEngine(tok, max_seq_length=48)
    batch = obj.collate([obj.encode(eng, {"prompt": "Review: great film. Sentiment:", "completion": " positive"}) for _ in range(3)])
    m = _model(tok)
    _one_step(m, obj.loss(m, batch))
    assert obj.last_path == "response_only"


def test_sft_chat_one_step(tok):
    obj = get_objective("sft", response_only="off")
    eng = TemplateEngine(tok, max_seq_length=80)
    rec = {"messages": [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hi"}]}
    m = _model(tok)
    _one_step(m, obj.loss(m, obj.collate([obj.encode(eng, rec)] * 2)))
    assert obj.last_path == "full"


def test_cpt_one_step_falls_back_to_full_because_everything_is_labeled(tok):
    obj = get_objective("cpt")
    eng = TemplateEngine(tok, max_seq_length=32)
    m = _model(tok)
    _one_step(m, obj.loss(m, obj.collate([obj.encode(eng, {"text": "the quick brown fox jumps over the lazy dog"})] * 2)))
    assert obj.last_path == "full"


def test_classification_one_step(tok):
    obj = get_objective("classification", prompt_template="Review: {{ input }}\nSentiment:", response_template=" {{ label }}")
    eng = TemplateEngine(tok, max_seq_length=48)
    m = _model(tok)
    batch = obj.collate([obj.encode(eng, {"input": "wonderful", "label": "positive"}), obj.encode(eng, {"input": "awful", "label": "negative"})])
    _one_step(m, obj.loss(m, batch))
    assert obj.last_path == "response_only"


def test_dpo_orpo_kto_one_step_on_peft_model(tok):
    peft = pytest.importorskip("peft")
    eng = TemplateEngine(tok, max_seq_length=64)
    pair = {"prompt": "Question: two plus two? Answer:", "chosen": " four", "rejected": " five"}
    def make():
        m = build_tiny_lm(len(tok), seed=4).eval()
        return peft.get_peft_model(m, peft.LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"], task_type="CAUSAL_LM"))
    for name in ("dpo", "orpo"):
        obj = get_objective(name)
        m = make()
        batch = obj.collate_pairs([obj.encode_pair(eng, pair)] * 2)
        loss = obj.loss(m, batch)
        if name == "dpo":
            assert abs(loss.item() - math.log(2)) < 1e-4            # adapter is a no-op at init, so policy == reference
        _one_step(m, loss)
    obj = get_objective("kto")
    recs = [{"prompt": "Q: hi? A:", "completion": " hello", "label": True}, {"prompt": "Q: hi? A:", "completion": " go away", "label": False}]
    m = make()
    _one_step(m, obj.loss(m, obj.collate([obj.encode(eng, r) for r in recs])))


def test_dpo_loss_math():
    z = torch.zeros(2)
    assert abs(dpo_loss(z, z, z, z).item() - math.log(2)) < 1e-6
    better = dpo_loss(torch.tensor([2.0]), torch.tensor([-2.0]), z[:1], z[:1])
    worse = dpo_loss(torch.tensor([-2.0]), torch.tensor([2.0]), z[:1], z[:1])
    assert better < math.log(2) < worse


def test_orpo_prefers_the_chosen_sequence():
    lo = orpo_loss(torch.tensor([-0.1]), torch.tensor([-2.0]), torch.tensor([0.1]))
    hi = orpo_loss(torch.tensor([-2.0]), torch.tensor([-0.1]), torch.tensor([2.0]))
    assert lo < hi and torch.isfinite(lo) and torch.isfinite(hi)


def test_kto_rewards_desirable_and_penalises_undesirable():
    pi, ref = torch.tensor([2.0, 0.0]), torch.tensor([0.0, 0.0])
    aligned = kto_loss(pi, ref, torch.tensor([True, False]))      # high-reward sample is the desirable one
    flipped = kto_loss(pi, ref, torch.tensor([False, True]))
    assert aligned < flipped
