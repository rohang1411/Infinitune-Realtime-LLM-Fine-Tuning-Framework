import json

import pytest

from infinitune.streaming.replay import ReplayConsumer


def _file(tmp_path, n=7):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps({"input": f"r{i}", "target": "A", "date": "2014-01-01"}) for i in range(n)) + "\n", encoding="utf-8")
    return p


def test_poll_is_bounded_by_max_records_and_loses_nothing(tmp_path):
    c = ReplayConsumer(_file(tmp_path))
    got = []
    while True:
        m = c.poll(timeout_ms=0, max_records=3)
        if not m:
            break
        got += [json.loads(x.value) for x in next(iter(m.values()))]
    assert [g.get("input") for g in got[:-1]] == [f"r{i}" for i in range(7)] and got[-1] == {"_eof": True}
    assert c.position(next(iter(c.assignment()))) == 8 == c.end_offsets(list(c.assignment()))[next(iter(c.assignment()))]


def test_resume_at_an_offset_continues_with_the_next_record(tmp_path):
    p = _file(tmp_path)
    c = ReplayConsumer(p, start_offset=4)
    m = next(iter(c.poll(max_records=1).values()))
    assert json.loads(m[0].value)["input"] == "r4" and m[0].offset == 4


def test_bad_file_and_bad_offset_are_errors(tmp_path):
    bad = tmp_path / "b.jsonl"
    bad.write_text('{"a": 1}\nnot json\n')
    with pytest.raises(ValueError, match="line 2"):
        ReplayConsumer(bad)
    with pytest.raises(ValueError, match="start_offset"):
        ReplayConsumer(_file(tmp_path), start_offset=99)


def test_no_eof_marker_option(tmp_path):
    c = ReplayConsumer(_file(tmp_path, 2), eof_marker=False)
    assert len(c) == 2
