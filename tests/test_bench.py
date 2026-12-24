"""Benchmark presets: parsing helpers, generation batching, and a full tiny run (train -> generate -> score, tuned vs base) on CPU."""

import json
import random

import pytest

from infinitune.bench import PRESETS, build_config, get_preset, quick_variant
from infinitune.bench import tasks as T
from infinitune.bench.generate import generate_texts
from infinitune.config import resolve


def test_every_preset_and_its_quick_variant_resolve_to_a_valid_config():
    for p in PRESETS.values():
        for q in (p, quick_variant(p)):
            cfg = resolve(raw=build_config(q)).data
            assert cfg["training"]["max_steps"] == q.max_steps and cfg["model"]["name"] == p.model
        assert quick_variant(p).max_steps <= 30 and quick_variant(p).eval_rows <= 40
    with pytest.raises(KeyError, match="available"):
        get_preset("nope")


def test_the_quick_variant_reads_only_the_rows_it_will_use():
    p = quick_variant(get_preset("gsm8k-qwen0.5b"))
    assert p.rows_needed == p.max_steps * p.batch_size * p.grad_accum <= 120


def test_gsm8k_answers_are_parsed_the_same_way_for_gold_and_model():
    gold = "She sells 16 - 3 - 4 = <<16-3-4=9>>9 eggs.\nShe makes 9 * 2 = $<<9*2=18>>18 a day.\n#### 1,018"
    assert T.gsm8k_gold(gold) == "1018" and T.gsm8k_gold("no marker") == ""
    assert T.gsm8k_extract("so 9*2 = 18\n#### 18") == "18"
    assert T.gsm8k_extract("the answer is 1,018 dollars") == "1018"                 # no marker: last number
    assert T.gsm8k_extract("first 5 then 7 then 42.5") == "42.5"
    assert T.gsm8k_extract("no digits here") == ""
    assert T.gsm8k_extract("#### -7") == "-7"


def test_e2e_slots_are_parsed_even_with_commas_inside_values():
    mr = "name[The Eagle], eatType[coffee shop], priceRange[less than £20, cheap], customer rating[low]"
    assert T.parse_mr(mr) == [("name", "The Eagle"), ("eatType", "coffee shop"), ("priceRange", "less than £20, cheap"), ("customer rating", "low")]
    assert T.slot_value_rate(mr, "The Eagle is a coffee shop with a low rating.") == (3, 4)
    assert T.slot_value_rate("", "anything") == (0, 0)


def test_scorers_report_off_format_and_missing_answers_instead_of_hiding_them():
    rows = [{"input": "x", "label": "positive"}, {"input": "y", "label": "negative"}, {"input": "z", "label": "positive"}]
    _, per_row, m = T.score_imdb(rows, ["positive", "garbage", "Negative!"])
    assert per_row == [1.0, 0.0, 0.0] and m["off_format_rate"]["value"] == pytest.approx(1 / 3) and m["accuracy"]["value"] == pytest.approx(1 / 3)
    _, per_row, m = T.score_gsm8k([{"gold": "18"}, {"gold": "5"}], ["#### 18", "I do not know"])
    assert per_row == [1.0, 0.0] and m["no_answer_rate"]["value"] == 0.5


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        t = transformers.AutoTokenizer.from_pretrained("distilgpt2")
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")
    t.pad_token = t.eos_token
    return t


@pytest.fixture(scope="module")
def lm():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    except Exception as exc:                                # noqa: BLE001
        pytest.skip(f"distilgpt2 unavailable: {exc}")


def test_batched_left_padded_generation_equals_one_at_a_time_and_keeps_input_order(tok, lm):
    prompts = ["The capital of France is", "Once upon a time there was a very long story about a dragon who", "Hi", "2 + 2 ="]
    together = generate_texts(lm, tok, prompts, max_prompt_tokens=64, max_new_tokens=6, batch_size=4)
    alone = [generate_texts(lm, tok, [p], max_prompt_tokens=64, max_new_tokens=6, batch_size=1)[0] for p in prompts]
    assert together == alone and len(set(together)) > 1


def test_a_long_prompt_loses_its_head_not_its_tail(tok, lm):
    seen = []
    orig = lm.generate

    def spy(*a, **k):
        seen.append(k["input_ids"].clone())
        return orig(*a, **k)
    lm.generate = spy
    try:
        generate_texts(lm, tok, ["word " * 100 + "THE-END-CUE:"], max_prompt_tokens=16, max_new_tokens=2, batch_size=1)
    finally:
        del lm.generate
    ids = seen[0][0].tolist()
    assert len(ids) == 16 and ids[-3:] == tok.encode("THE-END-CUE:")[-3:]


def _imdb_like(p, n_train, n_eval, seed):
    rng = random.Random(seed)
    pos, neg = ["great", "superb", "wonderful", "brilliant"], ["awful", "dreadful", "boring", "terrible"]

    def row(i):
        lab = rng.choice(["positive", "negative"])
        return {"input": f"This was a {rng.choice(pos if lab == 'positive' else neg)} {rng.choice(['film', 'movie'])} number {i}", "label": lab}
    return [row(i) for i in range(n_train)], [row(10_000 + i) for i in range(n_eval)]


def _gsm_like(p, n_train, n_eval, seed):
    rng = random.Random(seed)

    def row():
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        return a, b
    train = []
    for _ in range(n_train):
        a, b = row()
        train.append({"prompt": f"Question: What is {a} plus {b}?\nAnswer:", "completion": f" {a} + {b} = {a + b}\n#### {a + b}"})
    ev = []
    for _ in range(n_eval):
        a, b = row()
        ev.append({"prompt": f"Question: What is {a} plus {b}?\nAnswer:", "gold": str(a + b)})
    return train, ev


def test_a_full_tiny_classification_run_scores_tuned_against_base_and_resumes_from_a_finished_result(tmp_path, tok):
    from infinitune.bench import runner
    res = runner.run_preset("imdb-distilgpt2", root=tmp_path, quick=True, loaders={"imdb": _imdb_like}, tokenizer_override=tok, device="cpu", precision="fp32")
    assert res["status"] == "ok", res.get("reason")
    ev = res["evaluation"]
    assert ev["primary_metric"] == "accuracy" and ev["n_eval_rows"] == 40
    assert ev["base"]["off_format_rate"]["value"] == 1.0                      # the untuned model never answers with a label word
    assert ev["tuned"]["off_format_rate"]["value"] < 0.2                       # fine-tuning teaches the answer format; 30 quick steps do not guarantee accuracy
    assert ev["tuned"]["accuracy"]["value"] > ev["base"]["accuracy"]["value"]
    assert ev["paired_comparison"] is None and "formatting" in ev["base_not_a_result"]       # a model that never writes a label is not a baseline, so nothing is compared with it
    assert res["steps"]["train"]["last_loss"] < res["steps"]["train"]["first_loss"] and res["steps"]["fit_check"]["predicted_peak_gb"] > 0
    out = tmp_path / "bench" / "imdb-distilgpt2_quick"
    assert (out / "result.json").is_file() and "QUICK smoke run: not a result" in (out / "report.md").read_text(encoding="utf-8")
    assert "NOT A RESULT" in (out / "report.md").read_text(encoding="utf-8") and res["baseline"]["scored_before_training"] and (out / "SAMPLES.md").is_file() and res["guards"]["on"] is False
    again = runner.run_preset("imdb-distilgpt2", root=tmp_path, quick=True, loaders={"imdb": _imdb_like}, tokenizer_override=tok)
    assert again["run_id"] == res["run_id"] and again["wall_seconds"] == res["wall_seconds"]      # reused, not retrained
    # everything needed to say "this exact config gave this result" is in the result
    cfg = res["config"]
    assert cfg["resolved"]["lora"]["r"] == 16 and cfg["preset"]["learning_rate"] == 3e-4 and cfg["seed"] == 42 and cfg["eval_seed"] == 42 and len(cfg["config_hash"]) == 64
    assert cfg["few_shot"]["k"] == 2 and cfg["generation"]["base_fewshot"]["few_shot_prefix_tokens"] > 0 and cfg["generation"]["tuned"]["decoding"] == "greedy"
    assert res["environment"]["packages"]["torch"] and "pip_freeze" not in res["environment"] and res["environment"]["pip_freeze_sha256"]
    pred = [json.loads(l) for l in (out / "telemetry" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(pred) == 40 and {"tuned", "base", "base_fewshot"} <= set(pred[0]) and "output_raw" in pred[0]["tuned"] and "label" in pred[0]["reference"]   # every row, every system
    assert (out / "telemetry" / "environment.json").is_file() and (out / "telemetry" / "train_metrics.jsonl").is_file()
    d = res["steps"]["data"]
    assert len(d["train_rows_sha"]) == 16 and res["provenance"]["config_hash"] == cfg["config_hash"] and res["provenance"]["eval_set_sha"] == d["eval_rows_sha"]
    assert res["result_version"] == runner.RESULT_VERSION and res["evaluation"]["base_fewshot"]["accuracy"]["status"] == "ok"
    assert res["evaluation"]["paired_comparison_vs_fewshot"]["n"] == 40 and "base_fewshot_output" in res["evaluation"]["samples"][0]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "base with 2 examples" in report and "config hash" in report and "LoRA r=16" in report
    # a different seed trains on different rows but is scored on exactly the same held-out rows, and gets its own folder
    seeded = runner.run_preset("imdb-distilgpt2", root=tmp_path, quick=True, loaders={"imdb": _imdb_like}, tokenizer_override=tok, seed=7, device="cpu", precision="fp32")
    assert seeded["status"] == "ok" and seeded["variant"].endswith("__seed7") and (tmp_path / "bench" / seeded["variant"] / "result.json").is_file()
    assert seeded["config"]["resolved"]["splits"]["seed"] == 7 and seeded["run_id"] != res["run_id"]


def test_a_generation_task_runs_through_the_sft_path_and_a_data_failure_is_a_recorded_error(tmp_path, tok, monkeypatch):
    import dataclasses
    from infinitune.bench import runner
    monkeypatch.setitem(PRESETS, "gsm8k-qwen0.5b", dataclasses.replace(PRESETS["gsm8k-qwen0.5b"], model="distilgpt2"))
    res = runner.run_preset("gsm8k-qwen0.5b", root=tmp_path, quick=True, loaders={"gsm8k": _gsm_like}, tokenizer_override=tok, device="cpu", precision="fp32")
    assert res["status"] == "ok", res.get("reason")
    ev = res["evaluation"]
    assert ev["primary_metric"] == "numeric_answer_accuracy" and ev["tuned"]["numeric_answer_accuracy"]["status"] == "ok"
    assert ev["samples"] and any(s["tuned_output"] != s["base_output"] for s in ev["samples"])      # tuning changed what the model writes (30 quick steps do not guarantee the format)
    assert all("####" not in s["base_output"] for s in ev["samples"])            # the base model did not
    bad = runner.run_preset("imdb-distilgpt2", root=tmp_path / "x", quick=True, loaders={"imdb": lambda *a: (_ for _ in ()).throw(OSError("no network"))})
    assert bad["status"] == "error" and "data: OSError: no network" in bad["reason"]
    assert json.loads((tmp_path / "x" / "bench" / "imdb-distilgpt2_quick" / "result.json").read_text())["status"] == "error"


def test_the_bench_notebook_is_valid_runs_only_known_presets_and_holds_no_secrets():
    import ast
    import re
    from pathlib import Path
    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "infinitune_bench_colab.ipynb").read_text(encoding="utf-8"))
    src = []
    for c in nb["cells"]:
        text = "".join(c["source"])
        if c["cell_type"] == "code" and not text.lstrip().startswith("%%"):
            ast.parse("\n".join(l for l in text.splitlines() if not l.lstrip().startswith(("!", "%"))))       # every python cell is syntactically valid
        src.append(text)
    joined = "\n".join(src)
    listed = re.findall(r'"([a-z0-9.\-]+-[a-z0-9.\-]+)"', re.search(r"PRESETS_TO_RUN = \[(.*?)\]", joined, re.S).group(1))
    assert listed and all(p in PRESETS for p in listed)
    assert "imdb-distilgpt2" in joined and "--quick" in joined                                            # smoke test before the long runs
    assert not re.search(r"(hf_|ghp_|sk-)[A-Za-z0-9]{10,}", joined)


def test_dataset_loader_falls_back_to_the_second_id_and_reports_every_failed_id(monkeypatch):
    import datasets
    from infinitune.bench import tasks as T
    calls = []

    def fake_load(name, *a, **k):
        calls.append(name)
        if name == "stanfordnlp/imdb":
            raise ValueError("Invalid HF URI")                   # what a new client says about a bare id, mirrored for the namespaced one here
        return list(range(25000))                                # the published size: any other is refused
    monkeypatch.setattr(datasets, "load_dataset", fake_load)
    assert len(T._hf(T.IMDB_IDS, "train")) == 25000 and calls == ["stanfordnlp/imdb", "imdb"]
    monkeypatch.setattr(datasets, "load_dataset", lambda name, *a, **k: (_ for _ in ()).throw(ValueError("nope " + name)))
    with pytest.raises(RuntimeError) as ei:
        T._hf(T.IMDB_IDS, "test")
    assert "stanfordnlp/imdb" in str(ei.value) and "imdb: ValueError" in str(ei.value)       # both candidates are named in the error


def test_preflight_reports_each_failing_check_with_its_exception_and_keeps_going(monkeypatch, tmp_path, capsys):
    from infinitune.bench import preflight as PF
    monkeypatch.setattr(PF, "_env", lambda root: "ok")
    monkeypatch.setattr(PF, "_hub", lambda: (_ for _ in ()).throw(ConnectionError("offline")))
    monkeypatch.setattr(PF, "_data", lambda pid: "ok")
    monkeypatch.setattr(PF, "_model_files", lambda pid: "ok")
    res = PF.run_checks(["imdb-distilgpt2"], tmp_path)
    bad = [c for c in res["checks"] if not c["ok"]]
    assert not res["ok"] and [c["check"] for c in bad] == ["huggingface hub"] and "offline" in bad[0]["detail"] and "Traceback" in bad[0]["traceback"]
    assert any(c["check"] == "imdb-distilgpt2: data" and c["ok"] for c in res["checks"])      # later checks still ran


def test_gsm8k_extract_ignores_a_made_up_next_question_after_the_answer():
    from infinitune.bench.tasks import gsm8k_extract
    run_on = "He pays 3 * 4 = 12 dollars so the answer is 12.\nQuestion: A shop sells 7 apples at 5 each.\nAnswer: 35"
    assert gsm8k_extract(run_on) == "12"
    assert gsm8k_extract("so 2 + 2 = 4\n#### 4") == "4" and gsm8k_extract("no digits here") == ""


def test_gsm8k_extract_reads_the_answer_an_untuned_model_states_before_it_runs_on():
    """The outputs Qwen2.5 really produced on 2026-12-24: right answers that scorer version 2 marked wrong, which made fine-tuning look 48 points better than it was."""
    out = "The average of the three tests is (47 + 52 + 57) / 3 = 156 / 3 = 52 WPM. The answer is 52.\n[Question]A school has 100 students. Half of the students are girls"
    assert T.gsm8k_extract(T.clean_output("gsm8k", out)) == "52"
    assert T.gsm8k_extract("So the answer is $1,250.\nHere are 3 more problems: 7 + 7") == "1250"
    assert T.gsm8k_extract("The final answer is: -4.5 degrees, as 2 of 3 agree") == "-4.5"
    assert T.gsm8k_extract("The answer is 7.\n#### 9") == "9"                                    # the marker the training data uses still decides
    assert T.gsm8k_extract("[Question]\nstarts with it, then 12") == "12"
    assert T.scorer_version("gsm8k") == 3 and T.scorer_version("imdb") == T.scorer_version("e2e") == T.SCORER_VERSION == 2      # other tasks stay comparable with their earlier runs


def _gsm_run(led, eid, *, rows, seed, keep_rows=True, samples_from=None):
    import json
    art = led / "artifacts" / eid
    (art / "telemetry").mkdir(parents=True)
    if keep_rows:
        (art / "telemetry" / "predictions.jsonl").write_text("".join(json.dumps(
            {"row": i, "reference": {"prompt": q, "gold": g}, "tuned": {"score": 0, "output_raw": t}, "base": {"score": 0, "output_raw": b}}) + "\n" for i, (q, g, t, b) in enumerate(rows)))
    (art / "result.json").write_text(json.dumps({"evaluation": {"samples": [{"prompt": q, "base_output": b[:600]} for q, _, _, b in (samples_from or rows)[:2]]}}))
    wrong = {"numeric_answer_accuracy": {"status": "ok", "value": 0.0, "ci95": None}}
    return {"ledger_version": 1, "entry_id": eid, "preset": "gsm8k-qwen0.5b", "task": "gsm8k", "model": "m", "status": "ok", "seed": seed, "n_eval_rows": len(rows), "primary_metric": "numeric_answer_accuracy",
            "metrics_tuned": {"numeric_answer_accuracy": {"status": "ok", "value": 0.5, "ci95": None}}, "metrics_base": wrong, "metrics_base_fewshot": None, "paired_vs_fewshot": None,
            "paired_comparison": {"delta_tuned_minus_base": 0.5, "ci95": [0.4, 0.6], "n": len(rows), "higher_is_better": True, "mcnemar_exact_p_two_sided": 0.1}}


def test_saved_outputs_are_scored_again_without_touching_the_record(tmp_path):
    import json
    from infinitune.bench import ledger as L
    rows = [(f"q{i}", str(i), "#### " + str(i if i < 2 else 99), f"The answer is {i}.\n[Question]Another 7") for i in range(4)]
    other = [("q0", "0", "", "The answer is 5.")] * 2
    entries = [_gsm_run(tmp_path, "full", rows=rows, seed=1), _gsm_run(tmp_path, "same", rows=rows, seed=2, keep_rows=False),
               _gsm_run(tmp_path, "differs", rows=rows, seed=3, keep_rows=False, samples_from=other)]
    jl = tmp_path / "runs.jsonl"
    jl.write_text("".join(json.dumps(e) + "\n" for e in entries))
    before = jl.read_bytes()
    assert {c["entry_id"] for c in L.rescore(tmp_path, "gsm8k", "why")} == {"full", "same"}        # other untuned answers: nothing is assumed about that run
    assert jl.read_bytes() == before
    got = {e["entry_id"]: e for e in L.load(tmp_path)}
    base = lambda e: got[e]["metrics_base"]["numeric_answer_accuracy"]["value"]                      # noqa: E731
    assert base("full") == base("same") == 1.0 and base("differs") == 0.0
    assert got["full"]["paired_comparison"]["delta_tuned_minus_base"] == -0.5 and got["same"]["paired_comparison"] is None
    assert got["full"]["corrected"]["scorer_version"] == 3 and "corrected" not in got["differs"]
    first = (tmp_path / L.CORRECTIONS).read_bytes()
    L.rescore(tmp_path, "gsm8k", "why")
    assert (tmp_path / L.CORRECTIONS).read_bytes() == first                                          # running it twice changes nothing
    L.rescore(tmp_path, "gsm8k", "a later reason, given for runs added since")
    assert (tmp_path / L.CORRECTIONS).read_bytes() == first                                          # and never rewrites why an earlier correction was made


def test_the_notebook_restores_finished_runs_from_a_results_zip_or_an_unpacked_folder(tmp_path):
    """Progress can move to another account or machine: the restore function in the notebook is run on a made-up zip and folder."""
    import zipfile
    from pathlib import Path
    nb = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "infinitune_bench_colab.ipynb").read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if "def restore_from_results" in "".join(c["source"]))
    fn = cell[cell.index("def restore_from_results"):cell.index("restore_from_drive()\nrestore_from_results")]
    ns: dict = {}
    exec(fn, ns)                                                          # noqa: S102 - our own notebook's function
    up, kag, root = tmp_path / "content", tmp_path / "kaggle" / "input", tmp_path / "root"
    up.mkdir()
    with zipfile.ZipFile(up / "infinitune_bench_results (3).zip", "w") as z:
        z.writestr("bench/a/result.json", "A")
        z.writestr("infinitune_bench/bench/a/telemetry/predictions.jsonl", "p")        # the layout of a downloaded Drive folder
        z.writestr("bench/a/weights.bin", "x")                            # not a result: left behind
        z.writestr("bench/../../evil/result.json", "x")                   # never outside the root
        z.writestr("ledger/runs.jsonl", "x")
    (kag / "old-run" / "bench" / "b").mkdir(parents=True)
    (kag / "old-run" / "bench" / "b" / "result.json").write_text("B")
    (root / "bench" / "a").mkdir(parents=True)
    (root / "bench" / "a" / "report.md").write_text("newer")
    got = ns["restore_from_results"](root, search=(str(up), str(kag)))
    assert sorted(got) == ["a", "b"] and (root / "bench" / "a" / "result.json").read_text() == "A" and (root / "bench" / "b" / "result.json").read_text() == "B"
    assert (root / "bench" / "a" / "telemetry" / "predictions.jsonl").is_file() and (root / "bench" / "a" / "report.md").read_text() == "newer"
    assert not (root / "bench" / "a" / "weights.bin").exists() and not (root / "ledger").exists() and not list(tmp_path.rglob("evil"))
    assert ns["restore_from_results"](root, search=(str(up), str(kag))) == []                  # a second run changes nothing
