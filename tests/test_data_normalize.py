import pytest

from schema_fixtures import SCHEMAS
from infinitune.data.detect import detect_format
from infinitune.data.dlq import DeadLetterQueue, TooManyBadRows
from infinitune.data.normalize import LabelMap, Normalizer, RowProblem, normalize_messages, normalize_rows


def _norm(name, **kw):
    rows, _ = SCHEMAS[name]
    det = detect_format(rows)
    lm = LabelMap.from_values(r[det.columns["label"]] for r in rows) if det.canonical == "classification" else None
    return rows, Normalizer(det, label_map=lm, **kw), det


def test_every_ok_fixture_normalizes_to_its_canonical_shape():
    shape = {"language_modeling": {"text"}, "prompt_completion": {"prompt", "completion"}, "conversational": {"messages"},
             "preference": {"prompt", "chosen", "rejected"}, "unpaired_preference": {"prompt", "completion", "label"},
             "classification": {"input", "label"}}
    for name, (rows, (status, canonical)) in SCHEMAS.items():
        if status != "ok":
            continue
        rows, nz, det = _norm(name)
        dlq = DeadLetterQueue()
        out = list(normalize_rows(rows, nz, dlq))
        assert out and not dlq.total_rejected, (name, dlq.report())
        assert shape[canonical] <= set(out[0]), (name, out[0].keys())


def test_alpaca_template_is_visible_and_input_is_merged():
    rows, nz, _ = _norm("alpaca")
    with_input = nz(rows[1])
    no_input = nz(rows[0])
    assert "### Input:" in with_input["prompt"] and "### Input:" not in no_input["prompt"]
    assert with_input["prompt"].rstrip().endswith("### Response:")


def test_sharegpt_roles_are_mapped_and_consecutive_turns_merged():
    msgs = normalize_messages([{"from": "human", "value": "a"}, {"from": "human", "value": "b"}, {"from": "gpt", "value": "c"}])
    assert msgs == [{"role": "user", "content": "a\n\nb"}, {"role": "assistant", "content": "c"}]
    assert normalize_messages([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "x"}])[0]["role"] == "system"


@pytest.mark.parametrize("raw,reason", [
    ([], "bad_messages"), ("nope", "bad_messages"), ([{"role": "user"}], "bad_messages"),
    ([{"role": "alien", "content": "x"}], "unknown_role"),
    ([{"role": "user", "content": "x"}], "no_assistant_turn"),
    ([{"role": "user", "content": " "}, {"role": "assistant", "content": ""}], "empty_conversation"),
    ([{"role": "user", "content": [{"type": "image_url", "image_url": "u"}]}, {"role": "assistant", "content": "x"}], "unsupported_content"),
    ([{"role": "tool", "content": "x"}, {"role": "assistant", "content": "y"}], "unsupported_content"),
])
def test_bad_conversations_get_a_reason(raw, reason):
    with pytest.raises(RowProblem) as e:
        normalize_messages(raw)
    assert e.value.reason == reason


def test_content_parts_and_json_strings_are_accepted():
    msgs = normalize_messages('[{"role":"user","content":[{"type":"text","text":"hi "},{"type":"text","text":"you"}]},{"role":"assistant","content":"yo"}]')
    assert msgs[0]["content"] == "hi you"


def test_bad_rows_go_to_dlq_with_reasons_and_threshold_stops():
    rows, nz, det = _norm("imdb")
    bad = list(rows) + [{"text": "", "label": 1}, {"text": "ok " * 20, "label": None}, {"text": 5.5, "label": 0}, {"label": 1}]
    dlq = DeadLetterQueue()
    out = list(normalize_rows(bad, nz, dlq))
    assert len(out) == 30
    assert dlq.counts["empty_field"] == 1 and dlq.counts["missing_label"] == 1 and dlq.counts["missing_field"] == 1 and dlq.counts["wrong_type"] == 1
    assert dlq.total_rejected == 4
    flood = [{"text": "", "label": 1}] * 80 + rows
    dlq2 = DeadLetterQueue()
    list(normalize_rows(flood, nz, dlq2))
    with pytest.raises(TooManyBadRows):
        dlq2.check(0.02)


def test_new_label_with_a_frozen_map_is_rejected_not_trained():
    rows, _, det = _norm("imdb")
    nz = Normalizer(det, label_map=LabelMap.from_user({0: "negative", 1: "positive"}))
    ok = nz({"text": "fine review text here", "label": 1})
    assert ok["label"] == "positive"
    with pytest.raises(RowProblem) as e:
        nz({"text": "a new class appears", "label": 7})
    assert e.value.reason == "unknown_label"


def test_label_map_handles_floats_bools_and_strings():
    lm = LabelMap.from_values([1.0, 0, "2", True])
    assert lm.key(1.0) == "1" and lm.key(True) == "true"
    assert LabelMap.from_values(["b", "a"]).words == ["a", "b"]
    assert LabelMap.from_values([10, 9, 2]).words == ["2", "9", "10"]


def test_preference_rules():
    rows, nz, _ = _norm("hh_rlhf")
    assert set(nz(rows[0])) >= {"chosen", "rejected"}
    with pytest.raises(RowProblem) as e:
        nz({"chosen": "same", "rejected": "same"})
    assert e.value.reason == "identical_pair"
    with pytest.raises(RowProblem) as e:
        nz({"chosen": "text", "rejected": [{"role": "assistant", "content": "x"}]})
    assert e.value.reason == "mixed_pair"


def test_unconfirmed_detection_cannot_be_used():
    det = detect_format(SCHEMAS["mnli_sentence_pair"][0])
    with pytest.raises(ValueError):
        Normalizer(det)


def test_column_name_drift_between_files_is_tolerated():
    rows, nz, _ = _norm("imdb")
    assert nz({"TEXT": "a perfectly fine review", "Label": 1})["label"] == "1"
