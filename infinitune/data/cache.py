"""Tokenized dataset cache (WP-1.11).

Key = ``(dataset_sha, tokenizer_sha, template_hash, max_seq_length, canonical, options)``. Entries are Arrow IPC
files (columnar, memory-mappable) with a JSON sidecar; a missing, truncated or mismatched entry is rebuilt, never
trusted. ``tokenize_calls`` counts how many examples were actually tokenized so tests (and the run manifest) can
prove a second run did no tokenization.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from infinitune.data.templates import Encoded
from infinitune.provenance import stable_hash

CACHE_VERSION = 1


def tokenizer_sha(tokenizer) -> str:
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    specials = {k: str(v) for k, v in getattr(tokenizer, "special_tokens_map", {}).items()}
    return stable_hash({"vocab": sorted(vocab.items()), "specials": specials, "class": type(tokenizer).__name__})


def cache_key(dataset_sha: str, tok_sha: str, template_hash: str, max_seq_length: int, canonical: str, **options: Any) -> str:
    return stable_hash({"v": CACHE_VERSION, "d": dataset_sha, "t": tok_sha, "tpl": template_hash, "n": max_seq_length,
                        "c": canonical, "o": options})


class TokenCache:
    def __init__(self, root: os.PathLike):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tokenize_calls = 0
        self.hits = 0
        self.misses = 0

    def _paths(self, key: str):
        return self.root / f"{key[:32]}.arrow", self.root / f"{key[:32]}.json"

    def get_or_build(self, key: str, records: Sequence[Dict[str, Any]], encode: Callable[[Dict[str, Any]], Encoded]) -> List[Encoded]:
        data_path, meta_path = self._paths(key)
        cached = self._load(key, data_path, meta_path)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        encoded: List[Encoded] = []
        dropped = 0
        for r in records:
            self.tokenize_calls += 1
            e = encode(r)
            if e.valid:
                encoded.append(e)
            else:
                dropped += 1
        self._store(key, encoded, dropped, data_path, meta_path)
        return encoded

    def _store(self, key: str, encoded: Sequence[Encoded], dropped: int, data_path: Path, meta_path: Path) -> None:
        import pyarrow as pa
        table = pa.table({
            "input_ids": pa.array([e.input_ids for e in encoded], type=pa.list_(pa.int32())),
            "labels": pa.array([e.labels for e in encoded], type=pa.list_(pa.int32())),
            "truncated": pa.array([e.truncated for e in encoded], type=pa.bool_()),
        })
        tmp = data_path.with_suffix(".arrow.tmp")
        with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, table.schema) as w:
            w.write_table(table)
        os.replace(tmp, data_path)
        meta_path.write_text(json.dumps({"key": key, "rows": len(encoded), "dropped": dropped, "version": CACHE_VERSION}), encoding="utf-8")

    def _load(self, key: str, data_path: Path, meta_path: Path) -> Optional[List[Encoded]]:
        if not (data_path.is_file() and meta_path.is_file()):
            return None
        try:
            import pyarrow as pa
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("key") != key or meta.get("version") != CACHE_VERSION:
                return None
            with pa.memory_map(str(data_path), "r") as src:
                table = pa.ipc.open_file(src).read_all()
            if table.num_rows != meta["rows"]:
                return None
            ids, labs, trunc = table["input_ids"].to_pylist(), table["labels"].to_pylist(), table["truncated"].to_pylist()
            return [Encoded(i, l, [1] * len(i), next((k for k, x in enumerate(l) if x != -100), len(l)), t) for i, l, t in zip(ids, labs, trunc)]
        except Exception:
            return None                            # corrupt or unreadable: rebuild rather than train on garbage
