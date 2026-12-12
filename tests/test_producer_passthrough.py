import json

from producer import generate_training_examples


def _cfg(path, **extra):
    return {"dataset": {"name": "json", "split": "train", "data_files": str(path), "column_mapping": {"input_col": "input", "target_col": "target"}, **extra}}


def _data(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps({"id": f"i{i}", "date": f"2014-01-0{i + 1}", "input": f"headline {i}", "target": "A"}) for i in range(3)))
    return p


def test_default_record_has_only_input_and_target(tmp_path):
    rows = list(generate_training_examples(_cfg(_data(tmp_path))))
    assert rows[0] == {"input": "headline 0", "target": "A"}


def test_passthrough_columns_are_carried_in_stream_order(tmp_path):
    rows = list(generate_training_examples(_cfg(_data(tmp_path), passthrough_columns=["id", "date"])))
    assert [r["date"] for r in rows] == ["2014-01-01", "2014-01-02", "2014-01-03"]
    assert rows[1] == {"input": "headline 1", "target": "A", "id": "i1", "date": "2014-01-02"}
