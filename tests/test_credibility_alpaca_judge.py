"""Test 10 logic: verdict parsing, the position-swap rule, the J1/J2 verdicts, NOT RUN without a judge, and one tiny end-to-end generate + judge run."""
import dataclasses
import json

import pytest

from infinitune.bench import PRESETS
from infinitune.credibility import alpaca_judge as AJ
from infinitune.testing import build_tiny_lm, build_tiny_tokenizer


@pytest.mark.parametrize("text,v", [("Clearer and correct.\nA", "A"), ("reason\n\nB\n", "B"), ("Both fine.\nTIE.", "TIE"), ("**A**", "A"), ("I think A is better", None), ("", None)])
def test_the_verdict_is_read_from_the_last_line_only(text, v):
    assert AJ.parse_verdict(text) == v


def test_only_a_verdict_that_survives_the_swap_is_a_win():
    assert AJ.combine("A", "B") == "tuned"            # tuned shown first and chosen; tuned shown second and chosen
    assert AJ.combine("B", "A") == "base"
    assert AJ.combine("TIE", "TIE") == "tie"
    assert AJ.combine("A", "A") == "inconsistent"     # the judge always picks the first answer: position bias, not a win
    assert AJ.combine("A", None) == "inconsistent"


def _pairs(w, l, t, inc):
    return [{"outcome": o} for o in ["tuned"] * w + ["base"] * l + ["tie"] * t + ["inconsistent"] * inc]


def test_verdict_rules_j1_and_j2():
    assert AJ.summarise(_pairs(70, 20, 10, 0))["verdict"] == "TUNED BETTER"
    assert AJ.summarise(_pairs(20, 70, 10, 0))["verdict"] == "BASE BETTER"
    assert AJ.summarise(_pairs(48, 42, 10, 0))["verdict"] == "NO CLEAR DIFFERENCE"
    s = AJ.summarise(_pairs(50, 10, 0, 40))                       # 60% consistent: below the 70% bar
    assert s["verdict"].startswith("TUNED BETTER (JUDGE UNRELIABLE") and not s["judge_reliable"]
    assert AJ.sign_test_p(5, 10) == 1.0 and AJ.sign_test_p(10, 10) == pytest.approx(2 / 1024)


def _gen_file(tmp_path, n=6):
    p = tmp_path / "gen" / AJ.GENERATIONS
    p.parent.mkdir(parents=True)
    p.write_text("\n".join(json.dumps({"row": i, "prompt": f"Instruction: say {i}\nResponse:", "reference": str(i), "tuned": f"{i}", "base": f"maybe {i}?"}) for i in range(n)))
    return p


def test_judge_with_an_injected_judge_and_the_instruction_only(tmp_path):
    seen = []

    def fake(ins, first, second):
        seen.append(ins)
        return {"verdict": "A" if not first.startswith("maybe") else "B", "input_tokens": 10, "output_tokens": 3}
    res = AJ.judge(_gen_file(tmp_path), tmp_path / "out", judge_fn=fake)
    assert res["status"] == "ok" and res["summary"]["tuned_wins"] == 6 and res["summary"]["position_consistency"] == 1.0
    assert res["judge_tokens"] == {"input": 120, "output": 36}
    assert all(not s.endswith("Response:") for s in seen)
    assert (tmp_path / "out" / AJ.FILENAME).is_file() and "pairwise" in (tmp_path / "out" / "report.md").read_text()


def test_no_credentials_is_not_run_never_a_number(tmp_path):
    class AuthenticationError(Exception):
        pass

    def broken(*_):
        raise AuthenticationError("no api_key")
    res = AJ.judge(_gen_file(tmp_path), tmp_path / "out", judge_fn=broken)
    assert res["status"] == "not_run" and res["verdict"] == "NOT RUN" and "ant auth login" in res["reason"] and "summary" not in res


def test_a_refusal_is_counted_and_never_a_verdict(tmp_path):
    def fake(ins, first, second):
        return {"verdict": None, "refusal": True}
    res = AJ.judge(_gen_file(tmp_path, 3), tmp_path / "out", judge_fn=fake)
    assert res["summary"]["inconsistent"] == 3 and res["summary"]["prompts_with_refusal"] == 3 and res["summary"]["decisive"] == 0


def test_the_result_kind_is_registered_for_studies_and_the_dashboard():
    from infinitune.bench import studies
    assert studies.KINDS[AJ.KIND] == AJ.FILENAME and AJ.KIND in studies.CREDIBILITY_TITLES


CORPUS = [f"Instruction: name color {i}\nResponse: The color is blue {i}." for i in range(40)]


def test_generate_end_to_end_on_a_tiny_model(tmp_path, monkeypatch):
    tok = build_tiny_tokenizer(CORPUS)
    tok.pad_token = tok.eos_token
    net = build_tiny_lm(len(tok), n_positions=256)

    def loader(p, n_train, n_eval, seed):
        rows = [{"prompt": f"Instruction: name color {i}\nResponse:", "completion": f" The color is blue {i}."} for i in range(30)]
        return rows[:20], rows[20:]
    monkeypatch.setitem(PRESETS, AJ.PRESET, dataclasses.replace(PRESETS[AJ.PRESET], model="tiny"))
    path = AJ.generate(tmp_path / "root", tmp_path / "out", n=4, quick=True, device="cpu", loaders={"alpaca": loader}, model_override=net, tokenizer_override=tok)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(rows) == 4 and {"tuned", "base", "prompt", "reference"} <= set(rows[0])
    meta = json.loads((tmp_path / "out" / "generations_meta.json").read_text())
    assert meta["n"] == 4 and meta["quick"] is True


def test_a_judge_that_fails_on_many_prompts_gives_no_verdict(tmp_path):
    calls = {"n": 0}

    def flaky(ins, first, second):
        calls["n"] += 1
        if calls["n"] > 2:
            raise TimeoutError("judge timed out")
        return {"verdict": "A" if first == ins[-1] else "B"}
    res = AJ.judge(_gen_file(tmp_path, 5), tmp_path / "out", judge_fn=flaky)
    assert res["status"] == "error" and res["verdict"] == "NOT RUN" and "summary" not in res


def test_the_local_open_weight_judge_runs_batched_through_the_same_rules(tmp_path):
    tok = build_tiny_tokenizer(CORPUS + ["A", "B", "TIE", "answer_a answer_b instruction"])
    tok.pad_token = tok.eos_token
    net = build_tiny_lm(len(tok), n_positions=512)
    fn = AJ.hf_judge("tiny-judge", device="cpu", model_override=net, tokenizer_override=tok, batch_size=4, max_new_tokens=6)
    assert hasattr(fn, "batch")
    res = AJ.judge(_gen_file(tmp_path, 3), tmp_path / "out", judge_fn=fn)
    s = res["summary"]
    assert res["status"] == "ok" and s["n_prompts"] == 3 and s["tuned_wins"] + s["base_wins"] + s["ties"] + s["inconsistent"] == 3
    assert all(len(p["reasons"]) == 2 for p in res["pairs"])                 # both orders were asked


def test_the_default_backend_is_the_free_local_judge_and_an_unknown_one_is_refused(tmp_path):
    import inspect
    assert inspect.signature(AJ.judge).parameters["backend"].default == "hf" and AJ.BACKENDS["hf"] == "microsoft/phi-4"
    with pytest.raises(ValueError, match="unknown judge backend"):
        AJ.judge(_gen_file(tmp_path, 1), tmp_path / "out", backend="nope")
