"""Sources must survive hostile files and say what they did (WP-D.1)."""

import json

import pytest

from infinitune.data.dlq import DeadLetterQueue, TooManyBadRows
from infinitune.data.sources import ReadInfo, SourceError, content_hash, read_rows


def rows_of(path, **kw):
    dlq, info = DeadLetterQueue(), ReadInfo()
    return list(read_rows(path, dlq=dlq, info=info, **kw)), dlq, info


def test_jsonl_bad_lines_go_to_dlq_with_reasons(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"text":"ok","label":1}\n\nnot json\n[1,2]\n{"text":"fine","label":0}\n{"text": "trunc', encoding="utf-8")
    rows, dlq, _ = rows_of(p)
    assert [r["text"] for r in rows] == ["ok", "fine"]
    assert dlq.counts["not_json"] == 2 and dlq.counts["not_object"] == 1
    assert dlq.total_seen == 5          # the empty line is not a row


def test_bom_utf16_and_cp1252_decoding_are_reported(tmp_path):
    (tmp_path / "bom.jsonl").write_bytes(b"\xef\xbb\xbf" + '{"t": "caf\u00e9"}\n'.encode("utf-8"))
    rows, _, info = rows_of(tmp_path / "bom.jsonl")
    assert rows == [{"t": "caf\u00e9"}] and info.encoding == "utf-8-sig"

    (tmp_path / "u16.jsonl").write_bytes('{"t": "x"}\n'.encode("utf-16"))
    rows, _, info = rows_of(tmp_path / "u16.jsonl")
    assert rows == [{"t": "x"}] and info.encoding == "utf-16"

    (tmp_path / "latin.jsonl").write_bytes(b'{"t": "caf\xe9"}\n')   # not valid UTF-8
    rows, _, info = rows_of(tmp_path / "latin.jsonl")
    assert rows == [{"t": "caf\u00e9"}] and info.encoding_fallback and info.notes


def test_nul_bytes_and_surrogates_are_removed_and_counted(tmp_path):
    p = tmp_path / "n.jsonl"
    p.write_bytes(b'{"t": "a\\u0000b"}\n{"t": "x"}\x00\n')
    rows, _, info = rows_of(p)
    assert rows[0]["t"] == "ab" and info.nul_bytes_removed >= 1
    assert rows[1]["t"] == "x"


def test_json_array_wrapper_columnar_and_jsonl_in_json(tmp_path):
    (tmp_path / "arr.json").write_text(json.dumps([{"a": 1}, {"a": 2}, 3]), encoding="utf-8")
    rows, dlq, _ = rows_of(tmp_path / "arr.json")
    assert len(rows) == 2 and dlq.counts["not_object"] == 1

    (tmp_path / "wrap.json").write_text(json.dumps({"meta": 1, "data": [{"a": 1}]}), encoding="utf-8")
    rows, _, info = rows_of(tmp_path / "wrap.json")
    assert rows == [{"a": 1}] and "wrapper" in info.notes[0]

    (tmp_path / "col.json").write_text(json.dumps({"text": ["x", "y"], "label": [0, 1]}), encoding="utf-8")
    rows, _, _ = rows_of(tmp_path / "col.json")
    assert rows == [{"text": "x", "label": 0}, {"text": "y", "label": 1}]

    (tmp_path / "lines.json").write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    rows, _, info = rows_of(tmp_path / "lines.json")
    assert len(rows) == 2 and "JSON Lines" in info.notes[0]


def test_csv_sniffing_headers_ragged_rows_and_embedded_newlines(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text('text;label;text\n"line one\nline two";1;extra\nshort\nfine;0;e\n;;\n', encoding="utf-8")
    rows, dlq, info = rows_of(p)
    assert info.delimiter == ";"
    assert list(rows[0].keys()) == ["text", "label", "text_1"]
    assert rows[0]["text"] == "line one\nline two"
    assert dlq.counts["ragged_row"] == 1     # "short" has 1 of 3 cells
    assert len(rows) == 2                    # all-empty row ignored


def test_csv_with_extra_unquoted_delimiters_merges_overflow_into_last_column(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("label,text\n1,hello, world, again\n0,bye\n", encoding="utf-8")
    rows, _, _ = rows_of(p)
    assert rows[0]["text"] == "hello, world, again" and rows[1]["text"] == "bye"


def test_txt_paragraph_line_and_file_modes(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("para one\nstill one\n\n\npara two\n", encoding="utf-8")
    assert [r["text"] for r in rows_of(p)[0]] == ["para one\nstill one", "para two"]
    assert len(rows_of(p, txt_mode="line")[0]) == 3
    assert len(rows_of(p, txt_mode="file")[0]) == 1
    with pytest.raises(SourceError):
        rows_of(p, txt_mode="bogus")


def test_directory_mixed_files_and_hidden_files_skipped(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"x": 1}\n', encoding="utf-8")
    (tmp_path / "b.csv").write_text("x\n2\n", encoding="utf-8")
    (tmp_path / ".hidden.jsonl").write_text('{"x": 99}\n', encoding="utf-8")
    (tmp_path / "pic.png").write_bytes(b"\x89PNG")
    rows, _, info = rows_of(tmp_path)
    assert sorted(str(r["x"]) for r in rows) == ["1", "2"] and {r["__file__"] for r in rows} == {"a.jsonl", "b.csv"}
    assert info.kind == "directory"


def test_limit_counts_good_rows_only(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("bad\n" + "\n".join(json.dumps({"i": i}) for i in range(10)), encoding="utf-8")
    rows, _, _ = rows_of(p, limit=3)
    assert [r["i"] for r in rows] == [0, 1, 2]


def test_missing_empty_and_unsupported_sources(tmp_path):
    with pytest.raises(SourceError):
        rows_of(tmp_path / "nope.jsonl")
    (tmp_path / "e.jsonl").write_text("", encoding="utf-8")
    rows, _, info = rows_of(tmp_path / "e.jsonl")
    assert rows == [] and "empty" in info.notes[0]
    (tmp_path / "z.arrow").write_bytes(b"x")
    with pytest.raises(SourceError):
        rows_of(tmp_path / "z.arrow")
    empty_dir = tmp_path / "d"
    empty_dir.mkdir()
    with pytest.raises(SourceError):
        rows_of(empty_dir)


def test_parquet_roundtrip(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    table = pa.table({"text": ["a", "b"], "label": [0, 1]})
    pq.write_table(table, tmp_path / "x.parquet")
    rows, _, info = rows_of(tmp_path / "x.parquet")
    assert rows == [{"text": "a", "label": 0}, {"text": "b", "label": 1}] and info.kind == "parquet"


def test_memory_iterables_and_dicts():
    rows, dlq, _ = rows_of([{"a": 1}, "oops", {"b": 2}])
    assert len(rows) == 2 and dlq.counts["not_object"] == 1
    rows, _, _ = rows_of({"a": 1})
    assert rows == [{"a": 1}]


def test_content_hash_is_order_independent_and_ignores_private_keys():
    assert content_hash({"a": 1, "b": 2}) == content_hash({"b": 2, "a": 1, "__file__": "x"})
    assert content_hash({"a": 1}) != content_hash({"a": 2})


def test_dlq_threshold_stops_the_run_but_not_tiny_files():
    d = DeadLetterQueue()
    d.seen(100)
    for i in range(5):
        d.add(i, "not_json")
    with pytest.raises(TooManyBadRows) as e:
        d.check(max_rate=0.02)
    assert "not_json" in str(e.value) and e.value.report["rejected"] == 5
    tiny = DeadLetterQueue()
    tiny.seen(3)
    tiny.add(0, "not_json")
    tiny.check(max_rate=0.02)          # 1 of 3 rows, too few rows for a rate to mean anything: no abort


def test_gated_hub_dataset_fails_early_with_the_license_url(monkeypatch):
    import datasets

    def boom(*a, **k):
        raise Exception("401 Client Error: gated dataset, authentication required")

    monkeypatch.setattr(datasets, "load_dataset", boom)
    with pytest.raises(SourceError) as e:
        rows_of("hf://org/gated-set")
    assert "https://huggingface.co/datasets/org/gated-set" in str(e.value) and "HF_TOKEN" in str(e.value)
