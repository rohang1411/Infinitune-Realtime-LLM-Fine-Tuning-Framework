"""The counter of missing, wrong and added facts in E2E descriptions, against answers labelled by hand (spec 03, section 7)."""
import json
from pathlib import Path

from infinitune.eval.e2e_slots import count, parse_mr, slot_errors
from infinitune.results.bundle import build_bundle
from infinitune.results.rows import RowStore

REPO = Path(__file__).resolve().parent.parent
LABELLED = REPO / "tests" / "fixtures" / "e2e_slots_labelled.jsonl"
KINDS = ("missing", "wrong", "added")


def labelled():
    return [json.loads(line) for line in LABELLED.read_text(encoding="utf-8").splitlines()]


def test_the_labelled_sample_is_half_tuned_half_prompted_and_says_who_labelled_it():
    rows = labelled()
    assert [r["system"] for r in rows].count("tuned") == [r["system"] for r in rows].count("prompted") == 30
    assert all(r["labelled_by"] and r["text"] is not None and r["mr"] for r in rows)


def test_the_counter_agrees_with_the_labels_on_at_least_95_percent_of_decisions():
    total = same = 0
    for r in labelled():
        got, given = slot_errors(r["mr"], r["text"]), set(parse_mr(r["mr"]))
        for attr in given | {a for k in KINDS for a in r[k] + got[k]}:
            said = lambda d: next((k for k in KINDS if attr in d[k]), "present" if attr in given else "none")
            total += 1
            same += said(r) == said(got)
    assert total > 300 and same / total >= 0.95, f"{same} of {total}"


def test_known_cases():
    mr = "name[The Rice Boat], eatType[pub], food[Italian], priceRange[cheap], customer rating[5 out of 5], area[riverside], familyFriendly[yes], near[The Golden Curry]"
    good = "The Rice Boat is a family friendly Italian pub by the river near The Golden Curry. It costs less than £20 and has a high customer rating."
    assert slot_errors(mr, good) == {"missing": [], "wrong": [], "added": []}            # words inside a name are not facts
    bad = "The Rice Boat is a French restaurant that is not family friendly. It has a low customer rating and high prices."
    assert slot_errors(mr, bad) == {"missing": ["area", "near"], "wrong": ["eatType", "food", "priceRange", "customer rating", "familyFriendly"], "added": []}
    assert slot_errors("name[Aromi]", "Aromi serves Indian food near Burger King.")["added"] == ["food", "near"]
    swapped = slot_errors("name[Cotto], near[The Portland Arms]", "The Portland Arms is in the city centre.")
    assert swapped["wrong"] == ["name"] and "near" in swapped["missing"]
    totals = count([(mr, good), (mr, bad)])
    assert totals["facts"] == 16 and totals["by"]["food"] == [0, 1, 0, 2]


def test_every_run_with_saved_answers_gets_counts_and_so_do_the_human_descriptions():
    files = {}
    bundle = build_bundle([str(REPO / "reports" / "ledger")], row_files=files)
    scores = RowStore(bundle["tests"], files).scores("e2e")
    assert scores["runs"] and all(set(e["slots"]) == {"tuned", "prompted"} for e in scores["runs"].values())
    assert scores["slots_human"]["texts"] > scores["n"]                                   # several descriptions for each input
