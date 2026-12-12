"""The gate controller with a tiny hermetic GPT-2 on CPU: promote the improved, refuse the damaged, never read the future."""

import copy
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from peft import LoraConfig, get_peft_model

from infinitune.streaming import controller as C
from infinitune.streaming import pools as P
from infinitune.streaming import scoring as S
from infinitune.testing import build_tiny_lm, build_tiny_tokenizer
import stream_harness as H

LABELS = ["Sports", "Business", "Tech", "Voices"]
KEY = {"Sports": ["game", "team", "coach"], "Business": ["market", "trade", "stock"], "Tech": ["rocket", "robot", "chip"], "Voices": ["pride", "story", "voice"]}
FILL = "the a of in on today new big small old city river".split()
CORPUS = ["Headline: " + w + " " + " ".join(FILL) + "\nCategory: " + lab for lab, ws in KEY.items() for w in ws] * 8 + LABELS * 12
SPEC = S.ScorerSpec(labels=LABELS, max_seq_length=48)


def _mk(i, day, rng, label=None):
    label = label or rng.choice(LABELS)
    text = f"{rng.choice(KEY[label])} {rng.choice(FILL)} {rng.choice(FILL)} item{i}"
    return P.make_record(text, label, day)


def _rows(n, start, span_days, seed, prefix=0):
    rng = random.Random(seed)
    from datetime import date, timedelta
    d0 = date.fromisoformat(start)
    return [_mk(prefix + i, (d0 + timedelta(days=int(i * span_days / n))).isoformat(), rng) for i in range(n)]


@pytest.fixture(scope="module")
def tok():
    t = build_tiny_tokenizer(CORPUS, vocab_size=500)
    t.pad_token = t.eos_token
    return t


_PRETRAINED = {}


def _fresh_base(tok):
    """A tiny GPT-2 that already knows the mapping shifted by one label (the old regime); built once per test run, copied on every call."""
    key = len(tok)
    if key not in _PRETRAINED:
        m = H.pretrain_rotated(build_tiny_lm(key, n_layer=2, n_embd=32, n_positions=128, seed=0), tok, LABELS, SPEC, steps=300)
        _PRETRAINED[key] = copy.deepcopy(m.state_dict())
    m = build_tiny_lm(key, n_layer=2, n_embd=32, n_positions=128, seed=0)
    m.load_state_dict(_PRETRAINED[key])
    return m


LR = 5e-3
LORA = LoraConfig(r=16, lora_alpha=32, target_modules=["c_attn", "c_proj", "c_fc"], lora_dropout=0.0, task_type="CAUSAL_LM")


def _train(tok, rows, steps=150, seed=0, rotate=False):
    torch.manual_seed(seed)
    m = get_peft_model(_fresh_base(tok), copy.deepcopy(LORA))
    init = S.snapshot_adapter(m)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=LR)
    lab_ids = S.label_token_ids(tok, SPEC)
    rng = random.Random(seed)
    m.train()
    for _ in range(steps):
        batch = rng.sample(rows, 16)
        loss = 0.0
        for r in batch:
            li = LABELS.index(r["target"])
            if rotate:
                li = (li + 1) % len(LABELS)
            p_ids = S.prompt_token_ids(tok, SPEC, r["input"], max(len(x) for x in lab_ids))
            ids = torch.tensor([p_ids + lab_ids[li]])
            logits = m(input_ids=ids).logits[0, len(p_ids) - 1:-1]
            loss = loss + torch.nn.functional.cross_entropy(logits, torch.tensor(lab_ids[li]))
        opt.zero_grad()
        (loss / len(batch)).backward()
        opt.step()
    return init, S.snapshot_adapter(m)


@pytest.fixture(scope="module")
def world(tok):
    """Train rows with clear keyword -> label structure, and the three states every test needs."""
    train = _rows(300, "2012-01-01", 700, seed=1)
    init, good = _train(tok, train)
    _, damaged = _train(tok, train, steps=150, seed=3, rotate=True)       # trained on rotated labels: confidently wrong
    return {"init": init, "good": good, "damaged": damaged}


def _settings(tmp_path, policies=None, **kw):
    base = dict(enabled=True, every_k_steps=10, eval_sets_dir=str(tmp_path / "sets"), out_dir=str(tmp_path / "gate"), n_fresh=40, n_fresh_max=60, n_anchor=40, draws=500,
                batch_size=16, policies=policies or [{"name": "two", "type": "two_set", "publish": True, "m_f": 0.02, "m_a": 0.02}])
    kw = {**base, **kw}
    return C.parse_gate_config(kw)


def _controller(tok, tmp_path, *, policies=None, clock="2014-06-30", fresh=None, anchor=None, monitor=None, **kw):
    s = _settings(tmp_path, policies, **kw)
    ev = S.EvalModel(_fresh_base(tok), LORA, tok, SPEC, "cpu")
    fresh = fresh if fresh is not None else _rows(80, "2013-08-01", 330, seed=11, prefix=10_000)
    anchor = anchor if anchor is not None else _rows(60, "2012-01-01", 300, seed=12, prefix=20_000)
    monitor = monitor if monitor is not None else _rows(60, "2014-07-01", 150, seed=13, prefix=30_000)
    ctl = C.GateController(s, SPEC, tok, ev, fresh_rows=fresh, anchor_rows=anchor, monitor_rows=monitor, base_model="tiny", template_hash="t", log=lambda *_: None)
    ctl.observe(P.make_record("clock row", "Sports", clock))
    return ctl


# ------------------------------------------------------------------------------------------------ config
def test_disabled_or_absent_gate_is_never_an_error():
    assert C.parse_gate_config(None).enabled is False
    assert C.parse_gate_config({}).enabled is False
    assert C.parse_gate_config({"enabled": False, "policies": [{"name": "x", "type": "two_set"}]}).enabled is False


def test_unknown_keys_are_refused_with_a_suggestion():
    with pytest.raises(C.GateConfigError, match="every_k_steps"):
        C.parse_gate_config({"enabled": True, "every_k_step": 5})
    with pytest.raises(C.GateConfigError, match="did you mean"):
        C.parse_gate_config({"enabled": True, "eval_sets_dir": "x", "policies": [{"name": "a", "type": "two_set", "publish": True, "mf": 1}]})
    with pytest.raises(C.GateConfigError, match="policy type"):
        C.parse_gate_config({"enabled": True, "eval_sets_dir": "x", "policies": [{"name": "a", "type": "two-set"}]})


@pytest.mark.parametrize("raw,msg", [
    ({"policies": []}, "at least one policy"),
    ({"policies": [{"name": "a", "type": "two_set"}]}, "publish: true"),
    ({"policies": [{"name": "a", "type": "two_set", "publish": True}, {"name": "b", "type": "anchor_only", "publish": True}]}, "at most one"),
    ({"policies": [{"name": "a", "type": "two_set", "publish": True}, {"name": "a", "type": "anchor_only"}]}, "unique"),
    ({"policies": [{"name": "a", "type": "two_set", "publish": True, "m_a": -1}]}, "margins"),
    ({"alpha": 2, "policies": [{"name": "a", "type": "two_set", "publish": True}]}, "alpha"),
    ({"multiplicity": "bonferroni", "policies": [{"name": "a", "type": "two_set", "publish": True}]}, "multiplicity"),
    ({"on_gate_error": "ignore", "policies": [{"name": "a", "type": "two_set", "publish": True}]}, "on_gate_error"),
])
def test_invalid_enabled_configs_are_refused(raw, msg):
    with pytest.raises(C.GateConfigError, match=msg):
        C.parse_gate_config({"enabled": True, "eval_sets_dir": "x", **raw})


def test_record_only_needs_no_publishing_policy():
    s = C.parse_gate_config({"enabled": True, "record_only": True, "eval_sets_dir": "x"})
    assert s.record_only and not s.policies


# ------------------------------------------------------------------------------------------------ stream bookkeeping
def test_clock_only_moves_forward_and_a_heldout_row_stops_the_run(tok, tmp_path):
    ctl = _controller(tok, tmp_path, clock="2014-06-30")
    ctl.observe(P.make_record("older row", "Tech", "2014-01-01"))
    assert ctl.clock.isoformat() == "2014-06-30"
    leaked = ctl.fresh_rows[0]
    with pytest.raises(C.LeakError):
        ctl.observe(dict(leaked))
    ctl2 = _controller(tok, tmp_path / "b", on_leak="count")
    ctl2.observe(dict(ctl2.anchor_rows[0]))
    assert ctl2.leak_guard.leaks and ctl2.summary()["leaks"] == 1
    with pytest.raises(C.GateConfigError, match="stream clock"):
        ctl2.observe({"input": "x", "output": "Tech", "id": "zz"})


def test_due_only_at_multiples_of_k(tok, tmp_path):
    ctl = _controller(tok, tmp_path, every_k_steps=10)
    assert [s for s in range(0, 35) if ctl.due(s)] == [10, 20, 30]


# ------------------------------------------------------------------------------------------------ decisions
def test_improved_candidate_is_promoted_and_published(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    out = ctl.check(10, world["good"])
    assert out.error is None and out.decisions["two"]["status"] == "promoted"
    assert out.publish is not None and out.publish.version == "step_10"
    assert out.publish.gate_block["approved"] and out.publish.gate_block["version"] == "step_10" and set(out.publish.gate_block["eval_sets"]) == {"fresh", "anchor"}
    assert ctl.live["two"] == "step_10" and out.served["two"] == "step_10"
    assert ctl.registries["two"].current == "step_10" if hasattr(ctl.registries["two"], "current") else True


def test_damaged_candidate_is_refused_and_nothing_is_published(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    assert ctl.check(10, world["good"]).publish is not None
    out = ctl.check(20, world["damaged"])
    d = out.decisions["two"]
    assert d["status"] == "refused" and not d["promote"] and out.publish is None
    assert ctl.live["two"] == "step_10" and out.served["two"] == "step_10"
    assert set(d["reason_codes"]) & {"fresh_inferior", "anchor_inferior"}


def test_anchor_not_ready_refuses_a_two_set_policy_but_not_a_fresh_only_one(tok, tmp_path, world):
    anchor = _rows(60, "2012-01-01", 300, seed=12, prefix=20_000)
    pol = [{"name": "two", "type": "two_set", "publish": True, "m_f": 0.02, "m_a": 0.02}, {"name": "fresh", "type": "fresh_only", "m": 0.02}]
    ctl = _controller(tok, tmp_path, policies=pol, clock="2012-06-30", anchor=anchor, fresh=_rows(80, "2012-01-01", 170, seed=11, prefix=10_000))
    ctl.start(world["init"])
    out = ctl.check(10, world["good"])
    assert out.decisions["two"]["status"] == "refused" and "anchor_not_ready" in out.decisions["two"]["reason_codes"] and out.publish is None
    assert out.decisions["fresh"]["status"] == "promoted"                       # shadow policy sees the same candidate
    assert ctl.live == {"two": "step_0", "fresh": "step_10"}


def test_too_few_fresh_rows_refuses_with_insufficient_rows(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path, fresh=_rows(10, "2014-01-01", 100, seed=11, prefix=10_000))
    ctl.start(world["init"])
    out = ctl.check(10, world["good"])
    assert out.decisions["two"]["status"] == "refused" and "insufficient_rows" in out.decisions["two"]["reason_codes"] and out.publish is None


def test_the_gate_never_scores_rows_from_the_future(tok, tmp_path, world):
    fresh = _rows(80, "2014-01-01", 300, seed=11, prefix=10_000)                 # runs to Oct 2014
    ctl = _controller(tok, tmp_path, clock="2014-05-31", fresh=fresh)
    ctl.start(world["init"])
    out = ctl.check(10, world["good"])
    ids = np.load(next((tmp_path / "gate" / "scores").glob("check_*.npz")))
    dates = {r["id"]: r["date"] for r in fresh}
    assert all(dates[i] <= "2014-05-31" for i in ids["ids|fresh"])
    mon = {r["id"]: r["date"] for r in ctl.monitor_rows}
    assert all("2014-05-31" < mon[i] for i in ids["ids|monitor"])
    assert out.decisions["two"]["info"]["fresh_window"]["newest"] <= "2014-05-31"


def test_candidate_and_incumbent_are_scored_on_identical_rows(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    ctl.check(10, world["good"])
    rec = [json.loads(l) for l in (tmp_path / "gate" / "gate_decisions.jsonl").read_text().splitlines()][-1]
    assert rec["candidate"]["fresh"]["set_sha"] == rec["incumbent"]["fresh"]["set_sha"]
    assert rec["candidate"]["anchor"]["set_sha"] == rec["incumbent"]["anchor"]["set_sha"]


def test_shadow_policies_share_candidates_but_keep_their_own_incumbent(tok, tmp_path, world):
    pol = [{"name": "ungated", "type": "publish_all", "publish": True}, {"name": "two", "type": "two_set", "m_f": 0.02, "m_a": 0.02},
           {"name": "anchor", "type": "anchor_only", "m": 0.02}]
    ctl = _controller(tok, tmp_path, policies=pol)
    ctl.start(world["init"])
    ctl.check(10, world["good"])
    out = ctl.check(20, world["damaged"])
    assert out.served == {"ungated": "step_20", "two": "step_10", "anchor": "step_10"}
    assert out.publish is not None and out.publish.version == "step_20" and out.publish.gate_block["policy"] == "ungated"


def test_anchor_scores_are_cached_per_version_and_set(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    ctl.check(10, world["good"])
    calls = []
    orig = ctl.ev.score
    ctl.ev.score = lambda rows, batch_size=32: (calls.append(len(rows)), orig(rows, batch_size))[1]
    ctl.check(20, world["good"])
    assert len(ctl.anchor_cache) == 3
    assert len(calls) == 5          # candidate on 3 sets + incumbent on 2 (its anchor score is cached): 6 without the cache


# ------------------------------------------------------------------------------------------------ failures
def test_a_failure_inside_the_gate_is_an_error_decision_never_a_publish(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory (simulated)")
    ctl.ev.score = boom
    out = ctl.check(10, world["good"])
    assert out.error and "out of memory" in out.error and out.publish is None
    assert out.decisions["two"]["status"] == "error" and ctl.live["two"] == "step_0"
    rec = [json.loads(l) for l in (tmp_path / "gate" / "gate_decisions.jsonl").read_text().splitlines()]
    assert rec[-1]["status"] == "error"


def test_repeated_failures_mark_the_gate_unhealthy_and_abort_mode_raises(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path, max_consecutive_errors=2)
    ctl.start(world["init"])
    ctl.ev.score = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
    ctl.check(10, world["good"])
    assert not ctl.unhealthy
    ctl.check(20, world["good"])
    assert ctl.unhealthy
    ab = _controller(tok, tmp_path / "ab", on_gate_error="abort")
    ab.start(world["init"])
    ab.ev.score = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
    with pytest.raises(C.GateAbort):
        ab.check(10, world["good"])


def test_a_clean_check_after_failures_resets_the_error_count(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    real = ctl.ev.score
    ctl.ev.score = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x"))
    ctl.check(10, world["good"])
    assert ctl.consecutive_errors == 1
    ctl.ev.score = real
    ctl.check(20, world["good"])
    assert ctl.consecutive_errors == 0


def test_staleness_alert_is_logged(tok, tmp_path, world):
    msgs = []
    ctl = _controller(tok, tmp_path, max_staleness_steps=15)
    ctl.log = msgs.append
    ctl.start(world["init"])
    ctl.check(10, world["good"])
    ctl.check(20, world["damaged"])
    out = ctl.check(30, world["damaged"])
    assert out.decisions["two"]["alert"] == "stale" and any("ALERT" in m for m in msgs)


# ------------------------------------------------------------------------------------------------ record-only, files, resume
def test_record_only_scores_candidate_and_lags_on_every_set_without_deciding(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path, record_only=True, policies=[])
    ctl.start(world["init"])
    o1 = ctl.check(10, world["good"])
    o2 = ctl.check(20, world["damaged"])
    assert o1.publish is None and o2.publish is None and o2.decisions == {}
    npz = np.load(tmp_path / "gate" / "scores" / "check_0000020.npz")
    keys = set(npz.files)
    for v in ("step_20", "step_10"):
        for s in ("fresh", "anchor", "monitor"):
            assert f"{v}|{s}|pred" in keys


def test_every_check_leaves_decision_scores_and_registry_files(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    ctl.check(10, world["good"])
    out = tmp_path / "gate"
    assert (out / "gate_decisions.jsonl").is_file() and (out / "checks.jsonl").is_file() and (out / "scores" / "check_0000010.npz").is_file()
    reg = json.loads((out / "registry_two.json").read_text())
    assert "step_10" in json.dumps(reg)


def test_state_dict_round_trip_resumes_the_same_decisions(tok, tmp_path, world):
    a = _controller(tok, tmp_path / "a")
    a.start(world["init"])
    a.check(10, world["good"])
    snap = copy.deepcopy(a.state_dict())
    b = _controller(tok, tmp_path / "b")
    b.load_state_dict(snap)
    assert b.live == a.live and b.clock == a.clock and b.n_checks == a.n_checks
    oa, ob = a.check(20, world["damaged"]), b.check(20, world["damaged"])
    assert oa.decisions["two"]["status"] == ob.decisions["two"]["status"] == "refused"
    assert oa.decisions["two"]["p_values"] == ob.decisions["two"]["p_values"] if "p_values" in oa.decisions["two"] else True
    assert b.live == a.live == {"two": "step_10"}


def test_old_versions_are_pruned_but_incumbents_stay(tok, tmp_path, world):
    ctl = _controller(tok, tmp_path)
    ctl.start(world["init"])
    for step, st in ((10, "good"), (20, "damaged"), (30, "damaged"), (40, "damaged")):
        ctl.check(step, world[st])
    assert set(ctl.states) == {"step_10"}
