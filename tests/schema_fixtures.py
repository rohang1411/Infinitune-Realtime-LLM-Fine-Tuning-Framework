"""Fixture set for format detection (plan WP-D.2): column layouts of well-known public dataset shapes.

Only the *schema* (column names and value types) mirrors the public dataset; every row below is invented text,
so the fixtures carry no licensed content. Each entry: name -> (rows, expected) where ``expected`` is
``(status, canonical_type_or_None)``. Entries expecting ``ask`` or ``unsupported`` are deliberate: the detector
must not guess for them.
"""

from __future__ import annotations

import json

LONG = ("This is a fairly long invented passage used only as test content so that the column looks like free "
        "text rather than a short categorical value {i}. ")


def _t(i, n=1):
    return (LONG.format(i=i)) * n


def _rows(n, fn):
    return [fn(i) for i in range(n)]


def _cls(text_col, label_col, n_labels=2, extra=None, label_fn=None):
    def make(i):
        row = {text_col: _t(i)}
        row[label_col] = label_fn(i) if label_fn else i % n_labels
        if extra:
            row.update(extra(i))
        return row
    return _rows(30, make)


SCHEMAS = {
    # ---- classification
    "imdb": (_cls("text", "label"), ("ok", "classification")),
    "sst2": (_cls("sentence", "label", extra=lambda i: {"idx": i}), ("ok", "classification")),
    "ag_news": (_cls("text", "label", 4), ("ok", "classification")),
    "yelp_polarity": (_cls("text", "label"), ("ok", "classification")),
    "emotion": (_cls("text", "label", 6), ("ok", "classification")),
    "tweet_eval": (_cls("text", "label", 3), ("ok", "classification")),
    "csv_text_sentiment_strings": (_cls("Text", "Sentiment", label_fn=lambda i: ("positive", "negative")[i % 2]),
                                   ("ok", "classification")),
    "yelp_review_full_ordinal": (_cls("text", "label", 5), ("ok", "classification")),
    # ---- prompt / completion family
    "alpaca": (_rows(10, lambda i: {"instruction": _t(i), "input": _t(i) if i % 2 else "", "output": _t(i)}), ("ok", "prompt_completion")),
    "dolly": (_rows(10, lambda i: {"instruction": _t(i), "context": "", "response": _t(i), "category": "open_qa"}), ("ok", "prompt_completion")),
    "code_alpaca": (_rows(10, lambda i: {"instruction": _t(i), "input": "", "output": "def f(x):\n    return x"}), ("ok", "prompt_completion")),
    "gsm8k": (_rows(10, lambda i: {"question": _t(i), "answer": _t(i) + " #### 42"}), ("ok", "prompt_completion")),
    "prompt_completion": (_rows(10, lambda i: {"prompt": _t(i), "completion": _t(i)}), ("ok", "prompt_completion")),
    "e2e_nlg": (_rows(10, lambda i: {"gem_id": f"e2e-{i}", "meaning_representation": f"name[Cafe {i}], food[Thai]" + _t(i), "target": _t(i), "references": [_t(i)]}),
                ("ok", "prompt_completion")),
    "cnn_dailymail": (_rows(10, lambda i: {"article": _t(i, 3), "highlights": _t(i), "id": f"x{i}"}), ("ok", "prompt_completion")),
    "samsum": (_rows(10, lambda i: {"id": str(i), "dialogue": _t(i, 2), "summary": _t(i)}), ("ok", "prompt_completion")),
    "input_output_synonyms": (_rows(10, lambda i: {"input": _t(i), "output": _t(i, 2)}), ("ok", "prompt_completion")),
    # ---- conversational
    "openai_messages": (_rows(10, lambda i: {"messages": [{"role": "user", "content": _t(i)}, {"role": "assistant", "content": _t(i)}]}), ("ok", "conversational")),
    "sharegpt": (_rows(10, lambda i: {"id": f"s{i}", "conversations": [{"from": "human", "value": _t(i)}, {"from": "gpt", "value": _t(i)}]}), ("ok", "conversational")),
    "ultrachat": (_rows(10, lambda i: {"prompt": _t(i), "prompt_id": "a" * 64, "messages": [{"role": "user", "content": _t(i)}, {"role": "assistant", "content": _t(i)}]}), ("ok", "conversational")),
    "lmsys_conversation": (_rows(10, lambda i: {"conversation_id": f"c{i}", "conversation": [{"role": "user", "content": _t(i)}, {"role": "assistant", "content": _t(i)}], "model": "m"}), ("ok", "conversational")),
    "messages_as_json_string_csv": (_rows(10, lambda i: {"messages": json.dumps([{"role": "user", "content": _t(i)}, {"role": "assistant", "content": _t(i)}])}), ("ok", "conversational")),
    # ---- preference
    "hh_rlhf": (_rows(10, lambda i: {"chosen": "Human: " + _t(i) + "Assistant: ok", "rejected": "Human: " + _t(i) + "Assistant: no"}), ("ok", "preference")),
    "ultrafeedback_binarized": (_rows(10, lambda i: {
        "prompt": _t(i), "prompt_id": "b" * 64,
        "chosen": [{"role": "user", "content": _t(i)}, {"role": "assistant", "content": "good " + _t(i)}],
        "rejected": [{"role": "user", "content": _t(i)}, {"role": "assistant", "content": "bad " + _t(i)}],
        "messages": [{"role": "user", "content": _t(i)}, {"role": "assistant", "content": "good " + _t(i)}],
        "score_chosen": 8.0, "score_rejected": 3.0}), ("ok", "preference")),
    "orca_dpo_pairs": (_rows(10, lambda i: {"system": "be nice", "question": _t(i), "chosen": "yes " + _t(i), "rejected": "no " + _t(i)}), ("ok", "preference")),
    "kto_boolean": (_rows(20, lambda i: {"prompt": _t(i), "completion": _t(i), "label": bool(i % 2)}), ("ok", "unpaired_preference")),
    # ---- plain text
    "wikitext": (_rows(10, lambda i: {"text": _t(i, 3)}), ("ok", "language_modeling")),
    "c4": (_rows(10, lambda i: {"text": _t(i, 3), "timestamp": "2019-04-25T12:57:54Z", "url": f"https://example.com/{i}"}), ("ok", "language_modeling")),
    "guanaco_single_text": (_rows(10, lambda i: {"text": "### Human: " + _t(i) + "### Assistant: " + _t(i)}), ("ok", "language_modeling")),
    # ---- deliberate asks and rejections
    "squad": (_rows(10, lambda i: {"id": str(i), "title": "T", "context": _t(i, 3), "question": _t(i), "answers": {"text": ["x"], "answer_start": [1]}}), ("ask", None)),
    "mnli_sentence_pair": (_rows(30, lambda i: {"premise": _t(i), "hypothesis": _t(i + 1), "label": i % 3, "idx": i}), ("ask", None)),
    "boolq": (_rows(10, lambda i: {"question": _t(i), "answer": bool(i % 2), "passage": _t(i, 2)}), ("ask", None)),
    "messages_and_text_both": (_rows(10, lambda i: {"text": _t(i, 2), "messages": [{"role": "user", "content": _t(i)}, {"role": "assistant", "content": _t(i)}]}), ("ask", None)),
    "unknown_columns": (_rows(10, lambda i: {"foo": i, "bar": i * 2}), ("ask", None)),
    "go_emotions_multilabel": (_rows(30, lambda i: {"text": _t(i), "labels": [i % 3, (i + 1) % 3], "id": f"g{i}"}), ("unsupported", None)),
    "llava_vision": (_rows(10, lambda i: {"image": f"img{i}.png", "conversations": [{"from": "human", "value": "<image>" + _t(i)}, {"from": "gpt", "value": _t(i)}]}), ("unsupported", None)),
    "hermes_tool_calls": (_rows(10, lambda i: {"conversations": [{"from": "human", "value": _t(i)}, {"from": "gpt", "value": _t(i)}], "tools": "[]", "messages": [{"role": "user", "content": _t(i), "tool_calls": [{"x": 1}]}]}), ("unsupported", None)),
    "empty_file": ([], ("empty", None)),
}


def fuzz_name(name: str, mode: int) -> str:
    """Rename a column the way real files drift: case, padding, hyphens, camelCase."""
    if mode == 0:
        return name.upper()
    if mode == 1:
        return f" {name.title()} "
    if mode == 2:
        return name.replace("_", "-")
    parts = name.split("_")
    return parts[0] + "".join(p.title() for p in parts[1:])


def fuzz_rows(rows, mode: int):
    return [{fuzz_name(k, mode): v for k, v in r.items()} for r in rows]
