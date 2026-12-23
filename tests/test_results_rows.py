"""Row-level results: the documented counts on the repository's saved answers, the reference check, the two endpoints and the export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from infinitune.results import build_bundle
from infinitune.results.rows import BINARY_GROUPS, GRADED_GROUPS, OFFLINE_EXAMPLES, RowStore, Unknown, evaluate, gsm8k_failure

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def loaded():
    files: dict = {}
    bundle = build_bundle([str(REPO / "reports")], row_files=files)
    return bundle, RowStore(bundle["tests"], files)


def run_of(bundle, test, seed, key="default"):
    t = next(t for t in bundle["tests"] if t["id"] == test)
    return next(r for r in next(c for c in t["configs"] if c["key"] == key)["runs"] if t["runs"][r]["seed"] == seed)


def test_confusion_and_length_groups(loaded):
    bundle, store = loaded
    scores = store.scores("imdb")
    assert scores["n"] == 1000 and not scores["warnings"] and len(scores["runs"]) == 7
    run = run_of(bundle, "imdb", 43)
    c = scores["runs"][run]["confusion"]["tuned"]
    assert [c["positive"]["positive"], c["positive"]["negative"], c["negative"]["positive"], c["negative"]["negative"]] == [456, 44, 38, 462]
    tuned, length = scores["runs"][run]["tuned"], scores["tags"]["length"]
    groups = [[s for s, g in zip(tuned, length) if g == k] for k in (0, 1, 2)]
    assert [(len(g), round(100 * sum(g) / len(g), 1)) for g in groups] == [(428, 90.2), (363, 93.7), (209, 91.9)]


def test_gsm8k_fixed_and_broken(loaded):
    bundle, store = loaded
    for seed, fixed, broken in ((43, 37, 31), (44, 40, 28)):
        counts = store.groups("gsm8k", run_of(bundle, "gsm8k", seed))
        assert (counts["fixed"], counts["broken"]) == (fixed, broken) and sum(counts.values()) == 300
    failures = store.scores("gsm8k")["runs"][run_of(bundle, "gsm8k", 43)]["failure"]
    assert len(failures) == 300 and set(failures) <= {0, 1, 2, 3} and failures.count(0) == round(300 * .3767)


def test_every_test_has_groups_and_alpaca_says_why_it_has_no_text(loaded):
    bundle, store = loaded
    for test, graded in (("imdb", False), ("gsm8k", False), ("e2e", True), ("alpaca", True)):
        run = run_of(bundle, test, 43)
        counts = store.groups(test, run)
        assert tuple(counts) == (GRADED_GROUPS if graded else BINARY_GROUPS) and sum(counts.values()) == store.scores(test)["n"]
        page = store.examples(test, run, group=next(iter(counts)))
        assert page["total"] == next(iter(counts.values()))
        if test == "alpaca":
            assert page["items"] == [] and "scores only" in page["reason"]
        else:
            item = page["items"][0]
            assert item["input"] and item["expected"] and [a["label"] for a in item["answers"]] == ["Prompted", "Fine-tuned"]
            assert len(page["items"]) == min(20, page["total"])
    assert len(json.dumps(store.scores("imdb"))) < 250_000
    assert set(store.scores("e2e")["tags"]["facts"]) <= set(range(1, 10))      # an input may name one thing twice


def test_examples_are_in_a_fixed_shuffle_and_compare_two_runs(loaded):
    bundle, store = loaded
    run, other = run_of(bundle, "imdb", 43), run_of(bundle, "imdb", 42, "lora_r=64")
    first = [i["row"] for i in store.examples("imdb", run)["items"]]
    assert first != sorted(first) and first == [i["row"] for i in store.examples("imdb", run)["items"]]
    assert [a["label"] for a in store.examples("imdb", run, vs=other)["items"][0]["answers"]] == ["LoRA rank 64", "Default"]
    second = store.examples("imdb", run, page=1)
    assert second["items"][0]["row"] not in first


@pytest.mark.parametrize("kwargs", [{"test": "nope"}, {"test": "gate"}, {"run": "../x"}, {"group": "helped"}, {"vs": "nope"}])
def test_unknown_names_are_refused(loaded, kwargs):
    bundle, store = loaded
    args = {"test": "imdb", "run": run_of(bundle, "imdb", 43), "vs": "prompted", "group": "fixed", **kwargs}
    with pytest.raises(Unknown):
        store.examples(args["test"], args["run"], args["vs"], args["group"])


def test_a_run_with_a_changed_reference_is_left_out_with_a_warning(tmp_path):
    shutil.copytree(REPO / "reports" / "ledger", tmp_path / "ledger")
    files: dict = {}
    bundle = build_bundle([str(tmp_path)], row_files=files)
    changed = run_of(bundle, "imdb", 44)
    path = tmp_path / "ledger" / "artifacts" / changed / "telemetry" / "predictions.jsonl"
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    row = json.loads(lines[5])
    row["reference"]["input"] += " changed"
    lines[5] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    scores = RowStore(bundle["tests"], files).scores("imdb")
    assert changed not in scores["runs"] and len(scores["runs"]) == 6
    assert any(changed in w and "left out" in w for w in scores["warnings"])


def test_offline_copy_carries_scores_and_a_few_examples(loaded):
    _, store = loaded
    offline = store.offline()
    assert set(offline) == {"imdb", "e2e", "gsm8k", "alpaca"}
    assert all(len(g["items"]) <= OFFLINE_EXAMPLES for t in offline.values() for g in t["examples"].values())
    assert offline["imdb"]["examples"]["fixed"]["total"] > OFFLINE_EXAMPLES == len(offline["imdb"]["examples"]["fixed"]["items"])
    assert len(json.dumps(offline)) < 2_000_000


def test_the_endpoints(tmp_path, loaded):
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from infinitune.service.app import create_app
    bundle, _ = loaded
    app = create_app(tmp_path, token="t", allowed_hosts=["testserver"], results_dirs=[str(REPO / "reports")])
    client = fastapi_testclient.TestClient(app)
    assert client.get("/api/results/rows", params={"test": "imdb"}).status_code == 401
    head = {"x-infinitune-token": "t"}
    assert client.get("/api/results/rows", params={"test": "gsm8k"}, headers=head).json()["n"] == 300
    run = run_of(bundle, "gsm8k", 43)
    assert client.get("/api/results/examples", params={"test": "gsm8k", "run": run}, headers=head).json()["total"] == 37
    assert client.get("/api/results/row", params={"test": "gsm8k", "row": 7}, headers=head).json()["index"] == 7
    assert client.get("/api/results/row", params={"test": "gsm8k", "row": 300}, headers=head).status_code == 404
    for params in ({"test": "gsm8k", "run": "../../etc/passwd"}, {"test": "../x", "run": run}, {"test": "gsm8k", "run": run, "group": "x"}):
        res = client.get("/api/results/examples", params=params, headers=head)
        assert res.status_code == 404 and res.json()["error"]["code"] == "not_found"


def test_one_item_with_every_runs_answer(loaded):
    bundle, store = loaded
    got = store.row("imdb", 595)
    runs = list(store.scores("imdb")["runs"])
    assert got["index"] == 595 and got["input"] and got["expected"] in ("positive", "negative")
    assert [a["run"] for a in got["answers"] if a["kind"] == "tuned"] == runs and len(got["answers"]) == 2 * len(runs)
    assert got["answers"][0]["label"] == "Prompted, run 43" and got["answers"][1]["label"] == "Default, run 43"
    assert all(a["file"].endswith("predictions.jsonl") and not Path(a["file"]).is_absolute() for a in got["answers"])
    for test, row in (("imdb", 1000), ("imdb", -1), ("alpaca", 0), ("nope", 0)):
        with pytest.raises(Unknown):
            store.row(test, row)


def test_the_arithmetic_reader_never_executes_anything():
    assert evaluate("52-47") == 5 and evaluate("(2+3)*4") == 20 and evaluate("1,000/8") == 125 and evaluate("-3+5") == 2
    for bad in ("__import__('os')", "2**8", "1/0", "a+1", "", "((1)", "1 2", "9" * 500):
        assert evaluate(bad) is None, bad
    assert gsm8k_failure(1.0, "anything") == "right"
    assert gsm8k_failure(0.0, "I think it is five") == "no_number"
    assert gsm8k_failure(0.0, "<<2+2=5>> so\n#### 5") == "arithmetic"
    assert gsm8k_failure(0.0, "<<5/3=1.67>>\n#### 8") == "method"
