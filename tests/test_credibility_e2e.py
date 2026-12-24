"""Test 3 logic: unique-MR evaluation rows, multi-reference scoring, beam search, the paper preset, the verdict rules, and one tiny end-to-end run through the real benchmark runner."""
import dataclasses

import pytest

from infinitune.bench import PRESETS, build_config, get_preset, quick_variant
from infinitune.bench import guards as GD, tasks as T
from infinitune.bench.generate import generate_texts
from infinitune.config import resolve
from infinitune.credibility import e2e_repro as ER
from infinitune.testing import build_tiny_lm, build_tiny_tokenizer

CORPUS = [f"Meaning representation: name[Cotto{i}], food[Italian]\nDescription: Cotto{i} serves Italian food near the river." for i in range(40)]


def _gem(n_mr=6, per=3, refs_in_list=True):
    rows = []
    for m in range(n_mr):
        mr = f"name[Cotto{m}], food[Italian]"
        refs = [f"Cotto{m} serves Italian food #{j}." for j in range(per)]
        for j in range(per):
            rows.append({"meaning_representation": mr, "target": refs[j], "references": refs if refs_in_list else []})
    return rows


def test_unique_mr_rows_group_every_reference_once():
    ev = T.e2e_unique_mr_rows(_gem())
    assert len(ev) == 6 and all(len(r["refs"]) == 3 and len(set(r["refs"])) == 3 for r in ev)
    assert ev[0]["prompt"].startswith("Meaning representation: name[Cotto0]") and ev[0]["prompt"].endswith("\nDescription:")
    assert T.e2e_unique_mr_rows(_gem(refs_in_list=False))[0]["refs"] == ev[0]["refs"]            # targets alone give the same references
    assert len(T.e2e_unique_mr_rows(_gem(), n_eval=4)) == 4
    assert [r["mr"] for r in T.e2e_unique_mr_rows(_gem(), n_eval=4, eval_seed=1)] == [r["mr"] for r in T.e2e_unique_mr_rows(_gem(), n_eval=4, eval_seed=1)]   # deterministic


def test_a_split_without_references_is_refused_not_scored_against_nothing():
    rows = [{"meaning_representation": "name[X]", "target": "", "references": []}]
    with pytest.raises(RuntimeError, match="no reference text"):
        T.e2e_unique_mr_rows(rows)


def test_multi_reference_scoring_adds_best_of_refs_rouge_and_multi_bleu():
    pytest.importorskip("sacrebleu")
    rows = [{"mr": "name[A]", "refs": ["A is a cheap pub.", "The pub A is cheap."]}, {"mr": "name[B]", "refs": ["B serves tea.", "Tea is served at B."]}]
    perfect_second = ["The pub A is cheap.", "Tea is served at B."]
    prim, per_row, m = T.score_e2e(rows, perfect_second)
    assert m["bleu_multi_ref_sacrebleu"]["value"] == pytest.approx(100.0, abs=0.01)             # matches the second reference exactly
    assert m["rouge_l_best_of_refs"]["value"] == pytest.approx(1.0) and m["rouge_l"]["value"] < 1.0   # the single-reference score only looks at the first reference
    one = T.score_e2e([{"mr": "name[A]", "refs": ["A is a pub."]}], ["A is a pub."])[2]
    assert "rouge_l_best_of_refs" not in one                                                   # nothing to take the best of


def test_the_paper_preset_follows_the_recipe_and_resolves_to_a_valid_config():
    p = get_preset("e2e-lora-paper")
    assert (p.lora_r, p.lora_alpha, p.num_beams, p.length_penalty, p.no_repeat_ngram_size, p.eval_split, p.unique_mr, p.eval_rows) == (4, 32, 10, 0.8, 4, "original:test", True, 0)
    assert p.max_steps * p.batch_size * p.grad_accum == pytest.approx(5 * 42061, rel=0.001)    # five epochs over the full training set
    cfg = resolve(raw=build_config(p)).data
    assert cfg["lora"]["target_modules"] == ["c_attn"] and cfg["lora"]["r"] == 4 and cfg["training"]["max_steps"] == p.max_steps
    q = quick_variant(p)
    assert q.num_beams == 2 and q.max_steps <= 30 and q.eval_rows == 40
    old = get_preset("e2e-gpt2-medium")
    assert old.num_beams == 1 and old.eval_split == "validation" and not old.unique_mr and old.lora_targets is None       # the existing preset is untouched
    assert resolve(raw=build_config(old)).data["lora"]["target_modules"] == "all-linear"


class _Download:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.data


def test_the_paper_preset_trains_and_scores_on_the_original_data_and_the_others_do_not(monkeypatch):
    """The first GPU run compared the paper with a score on the cleaned GEM copy, which is another dataset."""
    asked = []
    monkeypatch.setattr(T, "_e2e_original", lambda split: asked.append(("original", split)) or _gem())
    monkeypatch.setattr(T, "_e2e", lambda split: asked.append(("gem", split)) or _gem())
    _, ev = T.load_task(get_preset("e2e-lora-paper"))
    assert asked == [("original", "train"), ("original", "test")] and len(ev) == 6 and len(ev[0]["refs"]) == 3
    asked.clear()
    T.load_task(get_preset("e2e-gpt2-medium"))
    assert asked == [("gem", "train"), ("gem", "validation")]


def test_the_original_data_is_read_checked_and_retried(monkeypatch):
    import hashlib
    import io
    import urllib.request
    data = '\ufeffmr,ref\r\n"name[A], food[Thai]","A serves ""Thai"" food."\r\n"name[A], food[Thai]",Thai food at A.\r\n"name[B]",B is a pub.\r\n'.encode("utf-8")
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise OSError("reset")
        return _Download(data)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setitem(T.E2E_ORIGINAL, "test", ("testset_w_refs.csv", hashlib.sha256(data).hexdigest()))
    monkeypatch.setitem(GD.DATASET_ROWS, ("E2E original", "test"), 3)
    rows = T._e2e_original("test")
    assert len(calls) == 2 and calls[1].endswith("/testset_w_refs.csv") and len(rows) == 3
    ev = T.e2e_unique_mr_rows(rows)
    assert [r["mr"] for r in ev] == ["name[A], food[Thai]", "name[B]"] and ev[0]["refs"] == ['A serves "Thai" food.', "Thai food at A."]
    with pytest.raises(RuntimeError, match="not the expected file"):
        T._e2e_original("train")                                                                # other bytes than the pinned ones
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(ConnectionError, match="could not download"):                            # the wording the unattended run retries on
        T._e2e_original("test")


def test_beam_search_is_deterministic_and_differs_from_greedy_settings_without_breaking_the_batch_order():
    tok = build_tiny_tokenizer(CORPUS)
    tok.pad_token = tok.eos_token
    net = build_tiny_lm(len(tok), n_positions=128)
    prompts = ["Meaning representation: name[Cotto1], food[Italian]\nDescription:", "Meaning representation: name[Cotto2]\nDescription:", "Meaning representation: x\nDescription:"]
    kw = dict(max_prompt_tokens=64, max_new_tokens=12, batch_size=2)
    greedy = generate_texts(net, tok, prompts, **kw)
    b1 = generate_texts(net, tok, prompts, num_beams=3, length_penalty=0.8, no_repeat_ngram_size=2, **kw)
    b2 = generate_texts(net, tok, prompts, num_beams=3, length_penalty=0.8, no_repeat_ngram_size=2, **kw)
    assert b1 == b2 and len(b1) == len(greedy) == 3
    assert generate_texts(net, tok, prompts[::-1], num_beams=3, length_penalty=0.8, no_repeat_ngram_size=2, **kw) == b1[::-1]        # outputs follow the input order


def test_explicit_gpt2_targets_get_the_transposed_weight_flag():
    from infinitune.train.executor import _peft_model
    tok = build_tiny_tokenizer(CORPUS)
    net = build_tiny_lm(len(tok))
    cfg = {"lora": {"r": 4, "alpha": 32, "dropout": 0.0, "bias": "none", "target_modules": ["c_attn"]}}
    pm = _peft_model(net, cfg)
    assert pm.peft_config["default"].fan_in_fan_out is True and set(pm.peft_config["default"].target_modules) == {"c_attn"}


# ------------------------------------------------------------------------------------------------ verdicts
@pytest.mark.parametrize("bleu,label", [(70.4, "REPRODUCED"), (68.4, "REPRODUCED"), (68.3, "CLOSE"), (65.4, "CLOSE"), (65.3, "NOT REPRODUCED"), (44.2, "NOT REPRODUCED"), (72.0, "REPRODUCED"), (None, "NOT RUN")])
def test_verdict_rules(bleu, label):
    assert ER.verdict(bleu)["label"] == label


def _bench(bleu, seed=42, status="ok"):
    return {"status": status, "seed": seed, "reason": None if status == "ok" else "boom", "steps": {"train": {"steps": 13144}},
            "config": {"generation": {"tuned": {"decoding": "beam search, 10 beams"}}},
            "evaluation": {"n_eval_rows": 630, "tuned": {"bleu_multi_ref_official": {"value": bleu}, "bleu_single_ref": {"value": 31.0}, "rouge_l_best_of_refs": {"value": 0.7}, "rouge_l": {"value": 0.5},
                                                           "chrf": {"value": 0.6}, "slot_value_present_rate": {"value": 0.9}},
                           "base": {"bleu_multi_ref_official": {"value": 2.0}, "rouge_l_best_of_refs": {"value": 0.2}}}}


def test_the_report_states_the_gap_the_deviations_and_that_one_seed_is_one_seed():
    r = ER.summarise(_bench(60.2))
    assert r["verdict"]["label"] == "NOT REPRODUCED" and r["verdict"]["gap"] == pytest.approx(10.2)
    text = ER.render_report([r])
    for needle in ("NOT REPRODUCED", "+10.2", "70.4", "batch size 16", "c_attn", "single-seed result"):
        assert needle in text


def test_the_report_keeps_the_first_decimal_of_rouge_and_names_the_data():
    r = ER.summarise(_bench(60.2))
    r["tuned"]["rouge_l_best_of_refs"] = 0.5678
    text = ER.render_report([r])
    assert "| 56.8 |" in text and "original E2E challenge files" in text and "cleaned corpus" in text


def test_a_failed_run_is_not_run_not_a_zero():
    r = ER.summarise(_bench(None, status="error"))
    assert r["verdict"]["label"] == "NOT RUN"
    assert ER.render_report([r]).startswith("# Reproducing") and "NOT RUN" in ER.render_report([r])


# ------------------------------------------------------------------------------------------------ the real runner, tiny
def test_the_paper_preset_runs_end_to_end_on_a_tiny_gpt2(tmp_path, monkeypatch):
    pytest.importorskip("sacrebleu")
    tok = build_tiny_tokenizer(CORPUS)
    tok.pad_token = tok.eos_token
    net = build_tiny_lm(len(tok), n_positions=256)

    def loader(p, n_train, n_eval, seed):
        rows = _gem(n_mr=8, per=3)
        train = [{"prompt": f"Meaning representation: {r['meaning_representation']}\nDescription:", "completion": " " + r["target"]} for r in rows * 3]
        return train, T.e2e_unique_mr_rows(rows, n_eval, seed)
    monkeypatch.setitem(PRESETS, "e2e-lora-paper", dataclasses.replace(PRESETS["e2e-lora-paper"], model="tiny"))
    res = ER.run(tmp_path / "root", tmp_path / "out", seeds=(42,), quick=True, device="cpu", loaders={"e2e": loader}, model_override=net, tokenizer_override=tok)
    run = res["runs"][0]
    assert run["status"] == "ok", run
    assert run["tuned"]["bleu_multi_ref"] is not None and run["n_eval_mrs"] == 8 and "beam search" in (run["decoding"] or "")
    assert (tmp_path / "out" / ER.FILENAME).is_file() and "Reproducing" in (tmp_path / "out" / "report.md").read_text()
    assert res["summary_table"]["columns"][0] == "seed"


def test_three_seeds_that_agree_give_one_verdict_and_their_mean(tmp_path, monkeypatch):
    from infinitune.bench import runner as BR
    scores = {42: 66.0, 43: 67.0, 44: 68.0}

    def bench(preset, *, seed, **kw):
        return {"status": "ok", "seed": seed, "evaluation": {"n_eval_rows": 630, "tuned": {"bleu_multi_ref_official": {"value": scores[seed]}}, "base": {}}}
    monkeypatch.setattr(BR, "run_preset", bench)
    r = ER.run(tmp_path, tmp_path / "a", seeds=(42, 43, 44))
    assert r["verdict"] == "CLOSE" and "Mean BLEU over 3 seeds 67.0 (lowest 66.0, highest 68.0)" in ER.render_report(r["runs"])
    scores[43] = 69.0
    assert ER.run(tmp_path, tmp_path / "b", seeds=(42, 43, 44))["verdict"] == "MIXED"
