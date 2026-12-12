import json

import pytest

from infinitune.streaming import fetch as F


def _file(path, n=300, keys=("headline", "category", "date")):
    path.write_text("\n".join(json.dumps({k: f"{k}{i}" if k != "date" else "2014-01-01" for k in keys}) for i in range(n)))
    return path


def test_an_uploaded_file_wins_and_a_download_is_not_attempted(tmp_path, monkeypatch):
    up = tmp_path / "up"
    up.mkdir()
    f = _file(up / "News_Category_Dataset_v3.json")
    monkeypatch.setattr(F, "find_uploaded", lambda search=(): f)
    calls = []
    monkeypatch.setattr(F, "MIN_ROWS", 100)
    got = F.fetch_raw(tmp_path / "d", search=(str(up),), download=lambda **k: calls.append(k), log=lambda *_: None)
    assert not calls and got["rows"] == 300 and got["sha256"] == F.sha256_of(f) and (tmp_path / "d" / "raw_source.json").is_file() and "uploaded" in got["source"]


def test_download_is_used_when_nothing_is_uploaded_and_a_failure_tells_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "MIN_ROWS", 100)
    src = _file(tmp_path / "src.json")
    got = F.fetch_raw(tmp_path / "d", search=(str(tmp_path / "none"),), download=lambda **k: str(src), log=lambda *_: None)
    assert got["source"].startswith("Hugging Face") and got["rows"] == 300

    def boom(**k):
        raise OSError("403")
    with pytest.raises(RuntimeError, match="drop it into the Files panel"):
        F.fetch_raw(tmp_path / "d2", search=(str(tmp_path / "none"),), download=boom, log=lambda *_: None)


def test_a_truncated_or_wrong_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="rows"):
        F.check_raw(_file(tmp_path / "a.json", n=50))
    with pytest.raises(ValueError, match="no \\['date'\\]"):
        F.check_raw(_file(tmp_path / "b.json", n=200, keys=("headline", "category")), min_rows=100)
