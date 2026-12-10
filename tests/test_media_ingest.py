"""FFmpeg + Whisper media ingest. FFmpeg runs for real on a clip it generates itself; the transcriber is a FAKE (no Whisper model is run here)."""

import json
import shutil
import subprocess

import pytest

from infinitune.data import media as M

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed")


def _clip(path, seconds=3, audio=True):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=64x48:rate=10:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "mpeg4", str(path)]
    subprocess.run(cmd, check=True, timeout=120)
    return path


def fake_transcriber(segments):
    def run(wav):
        info = M.wav_info(wav)
        assert info["sample_rate"] == 16000 and info["channels"] == 1           # what Whisper expects
        return list(segments)
    run.__name__ = "fake"
    return run


SEGS = [M.Segment(0.0, 1.0, "Hello and welcome to the show.", 0.05, -0.2),
        M.Segment(1.0, 2.0, "", 0.9, -0.5),                                         # empty
        M.Segment(2.0, 3.0, "uh", 0.95, -0.3),                                      # no speech
        M.Segment(3.0, 4.0, "Today we talk about streaming fine-tuning.", 0.1, -1.6),   # low confidence
        M.Segment(4.0, 5.0, "thank you " * 20, 0.1, -0.1),                         # repetitive (Whisper loop)
        M.Segment(65.0, 66.0, "Call me at 555-123-4567 or mail a@b.com.", 0.1, -0.3),
        M.Segment(70.0, 71.0, "That is all for today.", 0.1, -0.2)]


@needs_ffmpeg
def test_probe_and_extract_audio_from_a_real_clip(tmp_path):
    clip = _clip(tmp_path / "c.mp4")
    info = M.probe(clip)
    assert info["audio_streams"] == 1 and info["video_streams"] == 1 and 2.5 < info["duration_s"] < 3.6
    wav = M.extract_audio(clip, tmp_path / "a.wav")
    w = M.wav_info(wav)
    assert w["sample_rate"] == 16000 and w["channels"] == 1 and w["sample_width"] == 2 and 2.5 < w["seconds"] < 3.6
    short = M.wav_info(M.extract_audio(clip, tmp_path / "b.wav", max_seconds=1))
    assert 0.9 < short["seconds"] < 1.2
    with pytest.raises(M.MediaError, match="ffprobe could not read"):
        (tmp_path / "junk.mp4").write_bytes(b"not a video")
        M.probe(tmp_path / "junk.mp4")


def test_segment_filter_drops_whisper_failure_signals_by_reason():
    f = M.SegmentFilter()
    reasons = [f.reason(s) for s in SEGS]
    assert reasons == [None, "empty", "no_speech", "low_confidence", "repetitive", None, None]
    assert f.reason(M.Segment(2.0, 1.0, "backwards time")) == "bad_timestamps"


def test_windows_and_record_modes_keep_the_source_and_times():
    kept = [s for s in SEGS if M.SegmentFilter().reason(s) is None]
    ws = M.windows(kept, window_s=60)
    assert [(w["start"], w["end"]) for w in ws] == [(0.0, 1.0), (65.0, 71.0)]
    cpt = M.records_from_segments(kept, source="x.mp4", source_sha256="ab" * 32, mode="cpt")
    assert cpt[0] == {"text": "Hello and welcome to the show.", "source": "x.mp4", "source_sha256": "ab" * 32, "start_s": 0.0, "end_s": 1.0}
    cont = M.records_from_segments(kept, source="x.mp4", source_sha256="cd" * 32, mode="continuation")
    assert len(cont) == 1 and cont[0]["prompt"].startswith("Hello") and cont[0]["completion"].startswith("Call me") and cont[0]["end_s"] == 71.0
    from infinitune.data.privacy import RegexRedactor
    red = M.records_from_segments(kept, source="x", source_sha256="0", redactor=RegexRedactor())
    assert "a@b.com" not in red[1]["text"] and "555-123-4567" not in red[1]["text"]
    with pytest.raises(ValueError):
        M.records_from_segments(kept, source="x", source_sha256="0", mode="qa")


@needs_ffmpeg
def test_ingest_writes_rows_and_a_manifest_and_skips_files_without_audio(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    _clip(media / "talk.mp4")
    _clip(media / "silent.mp4", audio=False)
    (media / "notes.txt").write_text("ignored: not a media suffix")
    out = tmp_path / "out" / "rows.jsonl"
    m = M.ingest_media([media], out, transcriber=fake_transcriber(SEGS), mode="cpt", redact_pii=True)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert m["records"] == len(rows) == 2 and rows[0]["source"] == "talk.mp4" and "[EMAIL]" in rows[1]["text"]
    by = {f["file"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1]: f for f in m["files"]}
    assert by["silent.mp4"]["status"] == "skipped" and by["talk.mp4"]["status"] == "ok" and by["talk.mp4"]["kept_segments"] == 3
    assert m["dropped"] == {"empty": 1, "no_speech": 1, "low_confidence": 1, "repetitive": 1} and m["transcriber"] == "fake"
    assert rows[0]["source_sha256"] == M.sha256_file(media / "talk.mp4") and m["ffmpeg"].startswith("ffmpeg version")
    saved = json.loads((tmp_path / "out" / "rows.jsonl.manifest.json").read_text())
    assert saved["output_sha256"] == M.sha256_file(out) and not (tmp_path / "out" / "rows_audio").exists()     # temporary audio removed


@needs_ffmpeg
def test_a_failing_transcriber_is_recorded_per_file(tmp_path):
    clip = _clip(tmp_path / "c.mp4", seconds=1)

    def boom(wav):
        raise RuntimeError("model download blocked")
    m = M.ingest_media([clip], tmp_path / "o.jsonl", transcriber=boom)
    assert m["records"] == 0 and m["files"][0]["status"] == "error" and "model download blocked" in m["files"][0]["reason"]


def test_missing_paths_and_tools_fail_clearly(tmp_path, monkeypatch):
    with pytest.raises(M.MediaError, match="does not exist"):
        M.find_media([tmp_path / "nope.mp4"])
    monkeypatch.setattr(M.shutil, "which", lambda name: None)
    with pytest.raises(M.MediaError, match="ffmpeg is not installed"):
        M.extract_audio(tmp_path / "x.mp4", tmp_path / "x.wav")
    with pytest.raises(M.MediaError, match="unknown transcription engine"):
        M.get_transcriber("whisper.cpp")


def test_cli_ingest_media_reports_a_missing_engine(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from infinitune.cli import app

    def no_engine(*a, **k):
        raise M.MediaError("no Whisper engine is installed: pip install faster-whisper")
    monkeypatch.setattr(M, "get_transcriber", no_engine)
    r = CliRunner().invoke(app, ["data", "ingest-media", str(tmp_path), "--out", str(tmp_path / "o.jsonl")])
    assert r.exit_code == 1 and "no Whisper engine" in r.output
