import json

import pytest

from schema_fixtures import SCHEMAS, fuzz_rows
from infinitune.data.detect import Detection, detect_format, maybe_json, norm_name, normalize_role


@pytest.mark.parametrize("name", sorted(SCHEMAS))
def test_fixture_schema_detected_or_asked(name):
    rows, (status, canonical) = SCHEMAS[name]
    det = detect_format(rows)
    assert det.status == status, (name, det.to_dict())
    if canonical:
        assert det.canonical == canonical, (name, det.to_dict())
    assert det.evidence, "every detection explains itself"


def test_precision_over_fixture_set_and_every_miss_asks():
    wrong_silent = 0
    for name, (rows, (status, canonical)) in SCHEMAS.items():
        det = detect_format(rows)
        if det.status == "ok" and (status != "ok" or det.canonical != canonical):
            wrong_silent += 1
    assert wrong_silent == 0
    assert len(SCHEMAS) >= 30


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_fuzzed_column_names_do_not_change_the_answer(mode):
    for name, (rows, (status, canonical)) in SCHEMAS.items():
        if name in ("empty_file", "unknown_columns"):
            continue
        # json strings keep their keys; only top-level column names are fuzzed
        det = detect_format(fuzz_rows(rows, mode))
        assert det.status == status, (name, mode, det.to_dict())
        if canonical:
            assert det.canonical == canonical, (name, mode)


def test_ambiguity_is_reported_not_resolved_silently():
    rows, _ = SCHEMAS["messages_and_text_both"]
    det = detect_format(rows)
    assert det.status == "ask" and det.questions
    canon = {det.canonical} | {a["canonical"] for a in det.alternatives}
    assert {"conversational", "language_modeling"} <= canon


def test_vision_and_tools_and_multilabel_are_rejected_clearly():
    for name, fmt in (("llava_vision", "vision"), ("hermes_tool_calls", "tool_calls")):
        det = detect_format(SCHEMAS[name][0])
        assert det.status == "unsupported" and det.format == fmt
    ml = detect_format(SCHEMAS["go_emotions_multilabel"][0])
    assert ml.status == "unsupported" and ml.options["label_kind"] == "multi_label"


def test_ordinal_labels_are_flagged():
    det = detect_format(SCHEMAS["yelp_review_full_ordinal"][0])
    assert det.options["label_kind"] == "ordinal_score"


def test_mixed_rows_use_the_majority_but_sample_is_bounded():
    rows = list(SCHEMAS["imdb"][0]) + [{"unrelated": 1}] * 5
    det = detect_format(rows, sample=200)
    assert det.canonical == "classification"
    assert detect_format(rows, sample=5).n_sampled == 5


def test_expect_pins_a_type_but_still_verifies():
    det = detect_format(SCHEMAS["imdb"][0], expect="conversational")
    assert det.status == "ask"
    assert detect_format(SCHEMAS["imdb"][0], expect="classification").status == "ok"


def test_helpers():
    assert norm_name(" Chosen-Response ") == "chosen_response"
    assert norm_name("promptId") == "prompt_id"
    assert normalize_role("Human") == "user" and normalize_role("GPT") == "assistant"
    assert normalize_role("martian") is None
    assert maybe_json("[1, 2]") == [1, 2] and maybe_json("[oops") == "[oops" and maybe_json("plain") == "plain"
    assert json.dumps(Detection().to_dict())


def test_text_plus_label_is_classification_even_when_the_texts_repeat_a_lot():
    """Found by the probe: 120 rows built from 14 distinct sentences were read as plain text, so the label column was ignored."""
    rows = [{"text": ("this was great and I loved it " if i % 2 else "this was awful and I hated it ") + "really " * (i % 7), "label": "positive" if i % 2 else "negative"} for i in range(120)]
    d = detect_format(rows)
    assert d.status == "ok" and d.canonical == "classification" and d.columns == {"input": "text", "label": "label"}
