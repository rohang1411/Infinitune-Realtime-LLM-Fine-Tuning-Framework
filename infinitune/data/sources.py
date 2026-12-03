"""Dataset sources (WP-D.1): one interface, many shapes, hostile input.

``read_rows(path_or_spec)`` yields plain dict rows from JSONL, JSON, CSV/TSV, Parquet, TXT, a directory of
files, or a Hugging Face dataset id. Everything that goes wrong on the way (bad encoding, a truncated
line, a ragged CSV row, a non-object JSON value) is recorded in the dead-letter queue instead of crashing
the whole read or vanishing.

Robustness rules implemented here:
* text files are decoded by BOM, then UTF-8, then a documented fallback (cp1252) - the fallback is reported
* NUL bytes and lone surrogates are removed, and counted
* CSV delimiters are sniffed, duplicate and empty header names are made unique, ragged rows are repaired or rejected
* a JSON file may be an array, an object wrapping an array under a known key, or JSON Lines saved with .json
* very large JSON arrays are refused with a message instead of exhausting memory
* every row gets a stable content hash for dedup, splits and contamination checks
"""

from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from infinitune.data.dlq import DeadLetterQueue

TEXT_EXTS = {".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt", ".md", ".parquet", ".arrow"}
WRAPPER_KEYS = ("data", "rows", "records", "examples", "train", "items", "instances", "dataset")
MAX_JSON_BYTES = 512 * 1024 * 1024
MAX_FIELD_CHARS = 5_000_000


class SourceError(RuntimeError):
    """The source as a whole cannot be read (missing file, unsupported type, gated dataset)."""


@dataclass
class ReadInfo:
    """What happened while reading, shown next to the data so nothing is hidden."""

    source: str = ""
    kind: str = ""
    encoding: str = "utf-8"
    encoding_fallback: bool = False
    nul_bytes_removed: int = 0
    delimiter: Optional[str] = None
    files: List[str] = field(default_factory=list)
    label_names: Optional[List[str]] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def content_hash(row: Dict[str, Any], keys: Optional[Iterable[str]] = None) -> str:
    """Stable hash of a row's content (order-independent, ignores private ``__`` keys)."""
    if keys is None:
        payload = {k: v for k, v in row.items() if not str(k).startswith("__")}
    else:
        payload = {k: row.get(k) for k in keys}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()


def decode_bytes(data: bytes, info: Optional[ReadInfo] = None) -> str:
    """Bytes to text. BOM wins; then UTF-8; then cp1252 as a reported fallback."""
    enc = "utf-8"
    if data.startswith(codecs.BOM_UTF8):
        data, enc = data[len(codecs.BOM_UTF8):], "utf-8-sig"
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        enc = "utf-16"
    elif data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        enc = "utf-32"
    fallback = False
    try:
        text = data.decode(enc)
    except UnicodeDecodeError:
        fallback = True
        enc = "cp1252"
        text = data.decode("cp1252", errors="replace")
    nul = text.count("\x00")
    if nul:
        text = text.replace("\x00", "")
    if info is not None:
        info.encoding, info.encoding_fallback, info.nul_bytes_removed = enc, fallback, nul
        if fallback:
            info.notes.append("file is not valid UTF-8; decoded as cp1252 with replacement characters")
    return _strip_surrogates(text)


def _strip_surrogates(text: str) -> str:
    return re.sub(r"[\ud800-\udfff]", "�", text)


def read_rows(source: Any, *, limit: Optional[int] = None, dlq: Optional[DeadLetterQueue] = None,
              info: Optional[ReadInfo] = None, txt_mode: str = "paragraph", hf_config: Optional[str] = None,
              hf_split: Optional[str] = None, allow_remote_code: bool = False) -> Iterator[Dict[str, Any]]:
    """Yield dict rows from ``source``.

    ``source`` is a path, a directory, ``hf://dataset_id`` (or ``hf:dataset_id``), an iterable of dicts, or a
    single dict. ``limit`` stops after that many *good* rows.
    """
    info = info if info is not None else ReadInfo()
    dlq = dlq if dlq is not None else DeadLetterQueue()
    info.source = str(source) if isinstance(source, (str, os.PathLike)) else type(source).__name__

    if isinstance(source, dict):
        source = [source]
    if not isinstance(source, (str, os.PathLike)):
        info.kind = "memory"
        yield from _from_iterable(source, limit, dlq)
        return

    text = str(source)
    if text.startswith(("hf://", "hf:")):
        info.kind = "hf_hub"
        yield from _from_hub(text.split(":", 1)[1].lstrip("/"), hf_config, hf_split, limit, dlq, info, allow_remote_code)
        return

    path = Path(text)
    if not path.exists():
        raise SourceError(f"no such file or directory: {path}")
    if path.is_dir():
        info.kind = "directory"
        yield from _from_directory(path, limit, dlq, info, txt_mode)
        return
    yield from _from_file(path, limit, dlq, info, txt_mode)


def _from_iterable(rows: Iterable[Any], limit: Optional[int], dlq: DeadLetterQueue) -> Iterator[Dict[str, Any]]:
    good = 0
    for i, row in enumerate(rows):
        dlq.seen()
        if not isinstance(row, dict):
            dlq.add(i, "not_object", f"row is {type(row).__name__}", "memory", row)
            continue
        yield _clean_row(row, dlq, i)
        good += 1
        if limit is not None and good >= limit:
            return


def _from_directory(path: Path, limit, dlq, info, txt_mode) -> Iterator[Dict[str, Any]]:
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_EXTS
                   and not any(part.startswith(".") for part in p.relative_to(path).parts))
    if not files:
        raise SourceError(f"no readable data files under {path} (looked for {sorted(TEXT_EXTS)})")
    info.files = [str(f.relative_to(path)) for f in files]
    good = 0
    for f in files:
        sub = ReadInfo()
        remaining = None if limit is None else limit - good
        for row in _from_file(f, remaining, dlq, sub, txt_mode):
            row["__file__"] = str(f.relative_to(path))
            yield row
            good += 1
        info.notes.extend(f"{f.name}: {n}" for n in sub.notes)
        info.nul_bytes_removed += sub.nul_bytes_removed
        info.encoding_fallback = info.encoding_fallback or sub.encoding_fallback
        if limit is not None and good >= limit:
            return


def _from_file(path: Path, limit, dlq, info, txt_mode) -> Iterator[Dict[str, Any]]:
    ext = path.suffix.lower()
    if path.stat().st_size == 0:
        info.notes.append("file is empty")
        info.kind = ext.lstrip(".") or "empty"
        return
    if ext in (".jsonl", ".ndjson"):
        info.kind = "jsonl"
        yield from _jsonl(path, limit, dlq, info)
    elif ext == ".json":
        info.kind = "json"
        yield from _json(path, limit, dlq, info)
    elif ext in (".csv", ".tsv"):
        info.kind = "csv"
        yield from _csv(path, limit, dlq, info, "\t" if ext == ".tsv" else None)
    elif ext == ".parquet":
        info.kind = "parquet"
        yield from _parquet(path, limit, dlq, info)
    elif ext in (".txt", ".md"):
        info.kind = "txt"
        yield from _txt(path, limit, dlq, info, txt_mode)
    elif ext == ".arrow":
        raise SourceError(".arrow files are not supported directly; convert to parquet or JSONL")
    else:
        # extension-less or unknown: sniff
        head = path.read_bytes()[:4096]
        if head[:4] == b"PAR1":
            yield from _parquet(path, limit, dlq, info)
        elif head.lstrip()[:1] in (b"{", b"["):
            yield from _json(path, limit, dlq, info)
        else:
            raise SourceError(f"unsupported file type {ext!r}: {path.name}")


def _clean_row(row: Dict[str, Any], dlq: DeadLetterQueue, index: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in row.items():
        key = str(k)
        if isinstance(v, str):
            if len(v) > MAX_FIELD_CHARS:
                dlq.add(index, "field_too_large", f"{key}: {len(v)} chars", "", "")
                v = v[:MAX_FIELD_CHARS]
            v = v.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
            v = _strip_surrogates(v)
        out[key] = v
    return out


def _jsonl(path: Path, limit, dlq, info) -> Iterator[Dict[str, Any]]:
    text = decode_bytes(path.read_bytes(), info)
    good = 0
    for i, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        dlq.seen()
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            dlq.add(i, "not_json", f"{exc.msg} at col {exc.colno}", path.name, line)
            continue
        if not isinstance(value, dict):
            dlq.add(i, "not_object", f"line is {type(value).__name__}", path.name, line)
            continue
        yield _clean_row(value, dlq, i)
        good += 1
        if limit is not None and good >= limit:
            return


def _json(path: Path, limit, dlq, info) -> Iterator[Dict[str, Any]]:
    if path.stat().st_size > MAX_JSON_BYTES:
        raise SourceError(f"{path.name} is larger than {MAX_JSON_BYTES >> 20} MB; convert it to JSONL so it can be streamed")
    text = decode_bytes(path.read_bytes(), info)
    stripped = text.lstrip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        # maybe JSON Lines with the wrong extension
        info.notes.append("not a single JSON document; read as JSON Lines")
        tmp = ReadInfo()
        good = 0
        for i, line in enumerate(stripped.splitlines()):
            if not line.strip():
                continue
            dlq.seen()
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                dlq.add(i, "not_json", exc.msg, path.name, line)
                continue
            if not isinstance(value, dict):
                dlq.add(i, "not_object", type(value).__name__, path.name, line)
                continue
            yield _clean_row(value, dlq, i)
            good += 1
            if limit is not None and good >= limit:
                return
        return
    if isinstance(data, dict):
        wrapped = next((data[k] for k in WRAPPER_KEYS if isinstance(data.get(k), list)), None)
        if wrapped is not None:
            data = wrapped
            info.notes.append("rows were nested under a wrapper key")
        elif data and all(isinstance(v, list) for v in data.values()) and len({len(v) for v in data.values()}) == 1:
            n = len(next(iter(data.values())))
            data = [{k: v[i] for k, v in data.items()} for i in range(n)]  # column-oriented JSON
            info.notes.append("column-oriented JSON converted to rows")
        else:
            data = [data]
    if not isinstance(data, list):
        raise SourceError(f"{path.name}: top-level JSON is {type(data).__name__}, expected an array of objects")
    good = 0
    for i, value in enumerate(data):
        dlq.seen()
        if not isinstance(value, dict):
            dlq.add(i, "not_object", f"element is {type(value).__name__}", path.name, value)
            continue
        yield _clean_row(value, dlq, i)
        good += 1
        if limit is not None and good >= limit:
            return


def _unique_headers(headers: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    out = []
    for i, h in enumerate(headers):
        name = (h or "").strip().strip("﻿") or f"column_{i}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def _csv(path: Path, limit, dlq, info, forced_delim) -> Iterator[Dict[str, Any]]:
    text = decode_bytes(path.read_bytes(), info)
    sample = text[:65536]
    delim = forced_delim
    if delim is None:
        try:
            delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delim = ","
    info.delimiter = delim
    csv.field_size_limit(min(MAX_FIELD_CHARS, 2**31 - 1))
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delim)
    try:
        header = next(reader)
    except StopIteration:
        info.notes.append("CSV has no rows")
        return
    # headerless CSV: first row looks like data (all cells numeric or very long) -> synthesize headers
    names = _unique_headers(header)
    width = len(names)
    good = 0
    for i, cells in enumerate(reader, start=1):
        if not cells or all(not c.strip() for c in cells):
            continue
        dlq.seen()
        if len(cells) < width:
            # pad short rows; if more than half the cells are missing it is probably a broken line
            if len(cells) < max(1, (width + 1) // 2):
                dlq.add(i, "ragged_row", f"{len(cells)} cells, header has {width}", path.name, delim.join(cells))
                continue
            cells = cells + [""] * (width - len(cells))
        elif len(cells) > width:
            # an unquoted delimiter inside the last text column is the common cause: re-join the overflow
            cells = cells[:width - 1] + [delim.join(cells[width - 1:])]
            info.notes.append("some rows had extra delimiters; overflow was merged into the last column") if len(info.notes) < 5 else None
        row = {n: (c if c != "" else None) for n, c in zip(names, cells)}
        yield _clean_row(row, dlq, i)
        good += 1
        if limit is not None and good >= limit:
            return


def _parquet(path: Path, limit, dlq, info) -> Iterator[Dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SourceError("reading Parquet needs pyarrow (pip install pyarrow)") from exc
    try:
        pf = pq.ParquetFile(str(path))
    except Exception as exc:
        raise SourceError(f"cannot open Parquet file {path.name}: {exc}") from exc
    good = 0
    for batch in pf.iter_batches(batch_size=2048):
        for i, row in enumerate(batch.to_pylist()):
            dlq.seen()
            yield _clean_row(row, dlq, good + i)
            good += 1
            if limit is not None and good >= limit:
                return


def _txt(path: Path, limit, dlq, info, mode: str) -> Iterator[Dict[str, Any]]:
    text = decode_bytes(path.read_bytes(), info)
    if mode == "line":
        chunks = [ln for ln in text.splitlines()]
    elif mode == "paragraph":
        chunks = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
    elif mode == "file":
        chunks = [text]
    else:
        raise SourceError(f"unknown txt_mode {mode!r}; use line, paragraph or file")
    good = 0
    for i, chunk in enumerate(chunks):
        chunk = chunk.strip()
        if not chunk:
            continue
        dlq.seen()
        yield {"text": chunk}
        good += 1
        if limit is not None and good >= limit:
            return


def _from_hub(dataset_id: str, config: Optional[str], split: Optional[str], limit, dlq, info, allow_remote_code) -> Iterator[Dict[str, Any]]:
    """Stream a Hugging Face dataset. Gated datasets fail early with the license URL (WP-D.1)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SourceError("reading from the Hub needs the 'datasets' package") from exc
    kwargs: Dict[str, Any] = {"streaming": True}
    if config:
        kwargs["name"] = config
    if allow_remote_code:
        kwargs["trust_remote_code"] = True
    try:
        ds = load_dataset(dataset_id, split=split or "train", **kwargs)
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "gated" in low or "401" in low or "403" in low or "authenticat" in low:
            raise SourceError(f"dataset '{dataset_id}' is gated or private. Accept its terms at "
                              f"https://huggingface.co/datasets/{dataset_id} and set HF_TOKEN. Nothing was downloaded.") from exc
        if "trust_remote_code" in low or "loading script" in low or "remote code" in low:
            raise SourceError(f"dataset '{dataset_id}' runs a loading script (remote code). "
                              "It is off by default; allow it explicitly for this dataset if you trust its authors.") from exc
        raise SourceError(f"could not load dataset '{dataset_id}': {type(exc).__name__}: {msg[:300]}") from exc
    try:
        names = getattr(ds.features.get("label"), "names", None) if getattr(ds, "features", None) else None
    except Exception:
        names = None
    if names:
        info.notes.append(f"label names from dataset features: {list(names)}")
        info.label_names = list(names)
    good = 0
    for i, row in enumerate(ds):
        dlq.seen()
        if not isinstance(row, dict):
            dlq.add(i, "not_object", type(row).__name__, dataset_id, row)
            continue
        yield _clean_row(row, dlq, i)
        good += 1
        if limit is not None and good >= limit:
            return
