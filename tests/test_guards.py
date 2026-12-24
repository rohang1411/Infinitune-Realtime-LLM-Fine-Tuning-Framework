"""The alarms (infinitune/bench/guards.py) against the outputs of the runs that were measured wrongly in December 2026, kept in reports/ledger. The question every test here asks: would the run have been stopped,
and is a sound result left alone?"""
import dataclasses
import json
from pathlib import Path

import pytest

from infinitune.bench import PRESETS, guards as G, tasks as T
from infinitune.fsio import load_jsonl

ART = Path(__file__).resolve().parents[1] / "reports" / "ledger" / "artifacts"
GSM43, GSM44, IMDB43, IMDB44, E2E43 = "0ec24718cbfcaf3f", "021f915f291d3f41", "e6a11e4b3d6f3e94", "54d5b2e3faf61d20", "cacebb207fbcfc67"


def codes(alarms):
    return {a.code for a in alarms}


def saved(entry):
    p = list(load_jsonl(ART / entry / "telemetry" / "predictions.jsonl"))
    return [r["reference"] for r in p], {s: [r[s]["output_raw"] for r in p] for s in ("base", "base_fewshot", "tuned")}, {s: [r[s]["score"] for r in p] for s in ("base", "base_fewshot", "tuned")}


# ------------------------------------------------------------------------------------------------ the old mistakes

@pytest.mark.parametrize("entry", [GSM43, GSM44])
def test_the_gsm8k_run_that_recorded_5_percent_would_have_stopped_before_training(entry):
    rows, raw, score = saved(entry)
    assert sum(score["base"]) / len(rows) == pytest.approx(0.0533, abs=1e-3)                    # what was recorded and believed
    got = G.review("gsm8k", "base", rows, raw["base"], score["base"])
    assert codes(got) == {"gsm8k/base/two_scorers", "gsm8k/base/answer_missed"}
    assert "gsm8k/base/prompt_gap" in codes(G.compare_systems("gsm8k", None, sum(score["base"]) / 300, sum(score["base_fewshot"]) / 300))
    with pytest.raises(G.MeasurementStop, match="two independent scorers"):
        G.stop_on(got)
    for s in ("base_fewshot", "tuned"):
        assert not G.review("gsm8k", s, rows, raw[s], score[s])                                    # these two were scored correctly


@pytest.mark.parametrize("entry", [GSM43, GSM44])
def test_with_the_corrected_scorer_only_the_published_score_is_still_missed(entry):
    rows, raw, _ = saved(entry)
    per = {s: T.score_gsm8k(rows, [T.clean_output("gsm8k", o) for o in raw[s]])[1] for s in raw}
    m = {s: sum(v) / len(v) for s, v in per.items()}
    assert m["base"] == pytest.approx(107 / 300)
    assert not [a for s in raw for a in G.review("gsm8k", s, rows, raw[s], per[s])] + G.compare_systems("gsm8k", m["tuned"], m["base"], m["base_fewshot"])
    rec, al = G.against_published("gsm8k", "Qwen/Qwen2.5-0.5B", 4, m["base_fewshot"], 300)
    assert rec["matches"] is False and codes(al) == {"gsm8k/Qwen2.5-0.5B/published"}


def test_the_old_scorer_fails_the_answers_that_were_read_by_hand(monkeypatch):
    assert G.known_answers("gsm8k")["checked"] == 53

    def version_2(text):                                                                         # the rule of 2026-12-06: only 'Question:' ends the text, then the last number
        text = T.re.split(r"\n\s*Question\s*:", text)[0].split("\n\n\n")[0]
        if "####" in text:
            n = T._NUM.findall(text.split("####")[-1])
            return n[0].replace(",", "") if n else ""
        n = T._NUM.findall(text)
        return n[-1].replace(",", "") if n else ""
    monkeypatch.setattr(T, "gsm8k_extract", version_2)
    with pytest.raises(G.MeasurementStop, match="known_answers/scorer") as e:
        G.known_answers("gsm8k")
    assert codes(e.value.alarms) == {"gsm8k/known_answers/scorer"}                                 # the second scorer does not share the mistake


def test_the_cleaned_e2e_corpus_cannot_be_compared_with_the_paper():
    assert not G.same_data_as("LoRA paper, E2E", train_pairs=42061, test_inputs=630, refs_per_input=7.27)
    assert codes(G.same_data_as("LoRA paper, E2E", train_pairs=33525, test_inputs=1847, refs_per_input=2.5)) == {"paper/other_data"}      # the run of 2026-12-24
    with pytest.raises(G.MeasurementStop, match="33,525 rows, its published size is 42,061"):
        G.check_rows("E2E original", "train", 33525)
    with pytest.raises(G.MeasurementStop, match="no expected size"):
        G.check_rows("Yelp/yelp_polarity", "train", 560000)


def test_a_case_sensitive_bleu_fails_the_example_of_the_official_scorer(monkeypatch):
    sacrebleu = pytest.importorskip("sacrebleu")
    assert G.known_answers("e2e")["checked"] == 10
    old = sacrebleu.corpus_bleu
    monkeypatch.setattr(sacrebleu, "corpus_bleu", lambda *a, lowercase=False, **k: old(*a, **k))
    with pytest.raises(G.MeasurementStop, match="e2e/known_answers/scorer"):
        G.known_answers("e2e")


# ------------------------------------------------------------------------------------------------ sound results are left alone, weak baselines are not

def test_saved_results_of_the_other_tasks():
    assert codes(G.recheck_saved(ART / IMDB43 / "result.json")) == codes(G.recheck_saved(ART / IMDB44 / "result.json")) == {"imdb/base_fewshot/one_label"}
    pytest.importorskip("sacrebleu")
    assert not G.recheck_saved(ART / E2E43 / "result.json")


def test_each_published_comparison_on_what_was_measured():
    ok = lambda size, k, n: not G.against_published("gsm8k", f"Qwen/Qwen2.5-{size}", 4, k / n, n)[1]          # noqa: E731
    assert not ok("0.5B", 486, 1319) and not ok("1.5B", 182, 300) and ok("3B", 154, 200)          # 36.8 against 41.6, 60.7 against 68.5, 77.0 against 79.1
    assert G.against_published("gsm8k", "some/other-model", 4, 0.5, 300)[0]["compared"] is False


def test_plausibility_limits_on_made_up_outputs():
    rows = [{"gold": "7"}] * 100
    assert codes(G.review("gsm8k", "tuned", rows, [""] * 100, [0.0] * 100)) == {"gsm8k/tuned/empty"}
    assert codes(G.review("gsm8k", "tuned", rows, ["First we compute"] * 100, [0.0] * 100, hit_limit=[True] * 100)) == {"gsm8k/tuned/cut_off"}
    assert codes(G.review("gsm8k", "tuned", rows, ["#### 7"] * 100, [float("nan")] * 100)) == {"gsm8k/tuned/not_finite"}
    assert codes(G.compare_systems("gsm8k", 0.65, 0.36, 0.35)) == {"gsm8k/tuned/gain"}
    lab = [{"label": x} for x in ("positive", "negative") * 100]
    assert codes(G.review("imdb", "tuned", lab, ["great"] * 200, [0.0] * 200)) == {"imdb/tuned/off_format"}
    assert not G.review("imdb", "base", lab, ["great"] * 200, [0.0] * 200)                          # known not to be a result; it is withheld, not an alarm
    wrong = ["negative" if r["label"] == "positive" else "positive" for r in lab]
    assert codes(G.review("imdb", "tuned", lab, wrong, [0.0] * 200)) == {"imdb/tuned/below_chance"}
    assert codes(G.compare_systems("e2e", 0.5, 0.1, None, metrics_tuned={"bleu_multi_ref_official": {"value": 41.0}}, original_e2e=True)) == {"e2e/tuned/low_bleu"}


def test_an_alarm_can_be_accepted_only_with_a_reason_and_the_reason_is_kept(monkeypatch):
    a, b = G.Alarm("x/one", "t"), G.Alarm("x/two", "t")
    monkeypatch.setenv(G.ACCEPT_ENV, json.dumps({"x/one": "read all 40 outputs", "x/two": " "}))
    rec = {}
    G.stop_on([a], rec)
    assert rec["alarms"][0]["accepted_because"] == "read all 40 outputs"
    with pytest.raises(G.MeasurementStop) as e:
        G.stop_on([a, b], rec)
    assert codes(e.value.alarms) == {"x/two"}


# ------------------------------------------------------------------------------------------------ the benchmark runner stops before it trains

def test_the_runner_stops_before_training_and_leaves_the_outputs_to_read(tmp_path, monkeypatch):
    from infinitune.bench import runner
    from infinitune.testing import build_tiny_lm, build_tiny_tokenizer
    tok = build_tiny_tokenizer(["Question: What is 2 plus 3?\nAnswer: 2 + 3 = 5\n#### 5"] * 4)
    tok.pad_token = tok.eos_token
    rows, raw, _ = saved(GSM43)
    monkeypatch.setitem(PRESETS, "gsm8k-qwen0.5b", dataclasses.replace(PRESETS["gsm8k-qwen0.5b"], model="tiny", max_steps=2, eval_rows=300, max_seq_length=64, max_new_tokens=8))
    monkeypatch.setattr(runner, "generate_texts", lambda net, t, prompts, **k: raw["base"] if not prompts[0].count("Answer:") > 1 else raw["base_fewshot"])
    monkeypatch.setattr("infinitune.train.executor.execute_run", lambda *a, **k: pytest.fail("training started"))
    monkeypatch.setattr(T, "gsm8k_extract", lambda t: (T._NUM.findall(t) or [""])[-1].replace(",", ""))          # a scorer that reads the invented next question
    monkeypatch.setattr(G, "known_answers", lambda task: {})                                     # the first line of defence is taken away, the second one has to hold
    train = [{"prompt": "Question: What is 2 plus 3?\nAnswer:", "completion": " 2 + 3 = 5\n#### 5"}] * 8
    res = runner.run_preset("gsm8k-qwen0.5b", root=tmp_path, device="cpu", precision="fp32", loaders={"gsm8k": lambda *a: (train, rows)}, model_override=build_tiny_lm(len(tok), n_positions=2048),
                            tokenizer_override=tok, guards=True)
    assert res["status"] == G.STATUS_ALARM and G.is_alarm(res["reason"]) and "before training" in res["reason"] and "train" not in res["steps"]
    assert "gsm8k/base/two_scorers" in {a["code"] for a in res["guards"]["alarms"]}
    out = next((tmp_path / "bench").iterdir())
    text = (out / G.SAMPLES).read_text(encoding="utf-8")
    assert "scored 0" in text and "[Question]" in text and json.loads((out / "result.json").read_text())["status"] == "alarm"
