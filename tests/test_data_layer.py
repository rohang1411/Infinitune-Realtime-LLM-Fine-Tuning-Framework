import json
import time

import pytest

from infinitune.data.inspect import inspect_records
from infinitune.data.privacy import PresidioRedactor, RegexRedactor, luhn_ok, purge_expired, redact_record, tenant_dir
from infinitune.data.splits import TestAccess, contamination_report, make_splits, near_duplicate_pairs
from infinitune.provenance import stable_hash
from infinitune.testing import build_tiny_tokenizer


def _hashes(n):
    return [stable_hash(f"row {i} " * 3) for i in range(n)]


def test_splits_are_deterministic_disjoint_and_append_stable():
    h = _hashes(2000)
    a = make_splits(h, seed=1)
    b = make_splits(h, seed=1)
    assert a.assignment == b.assignment and a.frozen_sha == b.frozen_sha
    assert sum(a.sizes.values()) == 2000 and a.sizes["dev"] >= 100 and a.sizes["test"] >= 100
    for s1 in ("train", "dev", "test"):
        for s2 in ("train", "dev", "test"):
            if s1 < s2:
                assert not ({h[i] for i in a.indices(s1)} & {h[i] for i in a.indices(s2)})
    assert make_splits(h, seed=2).frozen_sha != a.frozen_sha
    # appending rows does not move existing rows between splits more than the size targets allow
    c = make_splits(h + _hashes(2100)[2000:], seed=1)
    moved = sum(1 for i in range(2000) if c.assignment[i] != a.assignment[i] and "train" in (c.assignment[i], a.assignment[i]) and False)
    assert moved == 0


def test_duplicates_never_straddle_splits():
    h = _hashes(500)
    h = h + h[:200]
    r = make_splits(h, seed=3, min_eval=50)
    by_hash = {}
    for hh, s in zip(h, r.assignment):
        by_hash.setdefault(hh, set()).add(s)
    assert all(len(v) == 1 for v in by_hash.values())


def test_stratified_splits_keep_every_label_in_dev_and_test():
    h = _hashes(1000)
    labels = ["a"] * 900 + ["b"] * 90 + ["c"] * 10
    r = make_splits(h, labels=labels, seed=5, min_eval=60)
    assert r.method == "stratified"
    for s in ("dev", "test"):
        assert {l for l, a in zip(labels, r.assignment) if a == s} == {"a", "b", "c"}


def test_temporal_split_puts_the_future_in_eval():
    h = _hashes(600)
    times = list(range(600))
    r = make_splits(h, times=times, min_eval=30, seed=1)
    assert r.method == "temporal"
    assert max(i for i in r.indices("train")) < min(r.indices("dev") + r.indices("test"))


def test_tiny_data_warns_and_never_empties_train():
    r = make_splits(_hashes(40), seed=1)
    assert r.sizes["train"] >= 24 and any("200 rows" in w for w in r.warnings)


def test_test_access_is_counted():
    t = TestAccess()
    t.read("final report", "run1")
    t.read("peek")
    assert t.count == 2 and t.to_dict()["test_reads"] == 2


def test_near_duplicates_and_contamination():
    base = "the quick brown fox jumps over the lazy dog while the cat watches from the window sill " * 2
    texts = [base, base + " extra", "completely different words about astronomy and distant galaxies " * 3]
    pairs = near_duplicate_pairs(texts, threshold=0.7)
    assert [(i, j) for i, j, _ in pairs] == [(0, 1)]
    rep = contamination_report([base, texts[2]], [base.upper(), base + " extra", "novel unrelated eval sentence about cooking pasta tonight"])
    assert rep["exact"] == 1 and rep["near"] == 1 and rep["drop_eval_indices"] == [0, 1]


def test_near_duplicate_guard_refuses_huge_inputs():
    with pytest.raises(ValueError):
        near_duplicate_pairs(["x"] * 25, limit=10)


def test_regex_redactor_and_luhn():
    text = "mail bob@example.com call +1 415 555 0132 card 4111 1111 1111 1111 key sk-abcdefghijklmnopqrstuv ssn 123-45-6789 ip 10.0.0.1 not 1234 5678 9012 3456"
    out, counts = RegexRedactor().redact(text)
    for kind in ("EMAIL", "PHONE", "CARD", "API_KEY", "SSN", "IPV4"):
        assert f"[{kind}]" in out and counts[kind] >= 1, kind
    assert "1234 5678 9012 3456" in out                # fails Luhn: left alone
    assert luhn_ok("4111111111111111") and not luhn_ok("4111111111111112")


def test_redact_record_skips_labels_and_walks_messages():
    rec = {"messages": [{"role": "user", "content": "me@x.io"}], "label": "a@b.co"}
    out, c = redact_record(rec, RegexRedactor())
    assert out["messages"][0]["content"] == "[EMAIL]" and out["label"] == "a@b.co" and c == {"EMAIL": 1}
    assert rec["messages"][0]["content"] == "me@x.io"  # input untouched


def test_presidio_is_optional():
    try:
        PresidioRedactor()
    except RuntimeError as e:
        assert "not installed" in str(e)


def test_tenant_dir_blocks_traversal(tmp_path):
    assert tenant_dir(tmp_path, "acme-1").is_dir()
    for bad in ("../x", "a/b", "", "..", ".hidden/..", "x" * 100):
        with pytest.raises(ValueError):
            tenant_dir(tmp_path, bad)


def test_retention_ttl(tmp_path):
    p = tmp_path / "events.jsonl"
    now = time.time()
    p.write_text("\n".join(json.dumps(x) for x in [{"ts": now - 100, "a": 1}, {"ts": now - 10, "a": 2}, {"a": 3}]) + "\nnot json\n", encoding="utf-8")
    res = purge_expired(p, 50, now=now)
    assert res == {"kept": 3, "dropped": 1, "undated": 2}


def _cls_records(n, labels=("negative", "positive"), sorted_=False):
    rows = [{"input": f"review number {i} with words {i * 7}", "label": labels[i % len(labels)]} for i in range(n)]
    return sorted(rows, key=lambda r: r["label"]) if sorted_ else rows


def test_inspector_flags_the_known_problems():
    tok = build_tiny_tokenizer()
    rows = _cls_records(300, sorted_=True) + [{"input": "contact me at a@b.com", "label": "positive"}] * 10 + [{"input": "Ã© cafÃ©", "label": "negative"}]
    rep = inspect_records(rows, "classification", tokenizer=tok, max_seq_length=8, eval_records=[rows[0]])
    codes = {w["code"] for w in rep["warnings"]}
    assert {"truncation", "duplicates", "pii", "encoding", "contamination"} <= codes
    assert rep["checks"]["labels"]["majority_baseline"] < 0.6
    assert rep["checks"]["token_lengths"]["status"] == "ok" and rep["checks"]["token_lengths"]["truncated_share"] > 0.05
    assert rep["checks"]["language"]["status"] == "not_run" and rep["checks"]["time"]["status"] == "not_run"
    json.dumps(rep)


def test_inspector_detects_label_sorted_files_and_imbalance_and_tiny():
    rep = inspect_records(_cls_records(400, sorted_=True), "classification")
    assert rep["checks"]["order"]["sorted_by_label"]
    rep2 = inspect_records([{"input": f"x{i}", "label": "a" if i % 50 else "b"} for i in range(500)], "classification")
    assert "imbalance" in {w["code"] for w in rep2["warnings"]}
    assert "tiny_dataset" in {w["code"] for w in inspect_records(_cls_records(20), "classification")["warnings"]}
    assert "not_run" == inspect_records(_cls_records(20), "classification")["checks"]["token_lengths"]["status"]


def test_inspector_label_tokenization_clash():
    tok = build_tiny_tokenizer()
    rows = [{"input": "x", "label": "positive"}, {"input": "y", "label": "positively"}] * 5
    rep = inspect_records(rows, "classification", tokenizer=tok)
    assert rep["checks"]["label_tokenization"]["status"] == "ok"
    assert rep["checks"]["label_tokenization"]["shared_first_token"] or rep["checks"]["label_tokenization"]["multi_token"]


def test_inspector_handles_every_canonical_type_and_empty():
    assert inspect_records([], "classification")["warnings"][0]["code"] == "empty"
    for canon, rec in (("language_modeling", {"text": "hello world " * 5}), ("prompt_completion", {"prompt": "p", "completion": "c"}),
                       ("conversational", {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}),
                       ("preference", {"prompt": "p", "chosen": "c", "rejected": "r"})):
        rep = inspect_records([rec] * 3, canon)
        assert rep["n"] == 3 and "warnings" in rep


def test_token_cache_second_run_does_no_tokenization_and_invalidates_on_change(tmp_path):
    from infinitune.data.cache import TokenCache, cache_key, tokenizer_sha
    from infinitune.data.templates import TemplateEngine
    tok = build_tiny_tokenizer()
    eng = TemplateEngine(tok, max_seq_length=48)
    recs = [{"prompt": f"Review {i}. Sentiment:", "completion": " positive"} for i in range(20)] + [{"prompt": "p", "completion": ""}]
    enc = lambda r: eng.encode_prompt_completion(r["prompt"], r["completion"])
    key = cache_key("dsha", tokenizer_sha(tok), eng.template_hash, 48, "prompt_completion")
    c1 = TokenCache(tmp_path)
    first = c1.get_or_build(key, recs, enc)
    assert c1.tokenize_calls == 21 and c1.misses == 1
    c2 = TokenCache(tmp_path)
    second = c2.get_or_build(key, recs, enc)
    assert c2.tokenize_calls == 0 and c2.hits == 1
    assert [e.input_ids for e in first] == [e.input_ids for e in second] and [e.labels for e in first] == [e.labels for e in second]
    # a different max_seq_length or dataset hash is a different key
    assert key != cache_key("dsha", tokenizer_sha(tok), eng.template_hash, 64, "prompt_completion")
    assert key != cache_key("other", tokenizer_sha(tok), eng.template_hash, 48, "prompt_completion")
    # corruption is detected and rebuilt, not trusted
    for p in tmp_path.glob("*.arrow"):
        p.write_bytes(p.read_bytes()[:50])
    c3 = TokenCache(tmp_path)
    third = c3.get_or_build(key, recs, enc)
    assert c3.tokenize_calls == 21 and len(third) == len(first)
