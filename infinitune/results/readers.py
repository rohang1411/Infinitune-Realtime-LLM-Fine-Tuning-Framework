"""Find and read result files: folders, zips (also zips inside zips), CSV/TSV, JSON, JSONL, Excel (.xlsx) and Parquet.

Nothing here knows what a result means; it only turns bytes into ``SourceFile`` objects and rows. ``extractors.py`` gives the
rows meaning. Every row keeps a pointer to the file it came from (path, member inside a zip, SHA-256), so every number the
dashboard shows can be traced back to a raw file.

Excel is read with the standard library (an .xlsx file is a zip of XML parts), so no extra dependency is needed. The old binary
.xls format is not supported: the reader says so instead of guessing.
"""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple
from xml.etree import ElementTree as ET

TABLE_EXTS = {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".xlsx", ".xlsm", ".parquet"}
ARCHIVE_EXTS = {".zip"}
MAX_FILE_BYTES = 64 * 1024 * 1024          # a single member larger than this is listed but not read
MAX_ROWS_PER_TABLE = 50_000                 # generic tables are cut here (the cut is reported)
MAX_ZIP_DEPTH = 2

DEFAULT_EXCLUDE = [
    "**/predictions*.jsonl",                 # per-row model outputs: large, and the metrics computed from them are already in result.json
    "**/*.npz", "**/*.png", "**/*.jpg", "**/*.log", "**/*.done", "**/__pycache__/**", "**/.git/**",
    "raw/*.zip",                             # reports/raw keeps the original Colab zips; the same files are already unpacked in the ledger
]
# Local run output that can be gigabytes (benchmarks/run.py writes reports/benchmark_runs). Not read when it sits inside a loaded
# folder, and reported as skipped; a folder named here that is loaded by its own path is read like any other.
SKIP_DIRS = ("benchmark_runs",)


@dataclass
class SourceFile:
    """One file, on disk or inside an archive. ``path`` is what a person can open: a relative path, plus ``!member`` for zip members."""

    path: str
    name: str
    size: int
    mtime: float
    _read: Callable[[], bytes] = field(repr=False)
    origin: str = "dir"                      # dir | zip | upload
    _cache: Optional[bytes] = field(default=None, repr=False)

    @property
    def ext(self) -> str:
        return PurePosixPath(self.name).suffix.lower()

    @property
    def rel(self) -> str:
        """The path inside the scanned root (for a zip member: the member path), used for path-based matching."""
        return self.path.split("!", 1)[-1] if "!" in self.path else self.path

    def read(self) -> bytes:
        if self._cache is None:
            self._cache = self._read()
        return self._cache

    def text(self) -> str:
        data = self.read()
        for enc in ("utf-8-sig", "utf-16", "latin-1"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="replace")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.read()).hexdigest()

    def sibling(self, rel: str) -> Optional["SourceFile"]:
        """Not resolved here; the loader keeps an index of every file so extractors can find related files."""
        return None


def _excluded(rel: str, patterns: List[str]) -> bool:
    rel = rel.replace("\\", "/")
    for p in patterns:
        if fnmatch.fnmatch(rel, p) or fnmatch.fnmatch("/" + rel, p) or (p.startswith("**/") and fnmatch.fnmatch(rel, p[3:])):
            return True
    return False


def _skip_dir(rel: str, skip_dirs: Iterable[str]) -> Optional[str]:
    """The part of ``rel`` up to and including the first folder that is skipped by default, or None."""
    parts = PurePosixPath(rel).parts
    for i, part in enumerate(parts[:-1]):
        if part in skip_dirs:
            return "/".join(parts[:i + 1])
    return None


def _is_row_file(name: str) -> bool:
    return fnmatch.fnmatch(PurePosixPath(name).name, "predictions*.jsonl")


def _zip_members(label: str, data_or_path: Any, depth: int, exclude: List[str], warnings: List[str], mtime: float,
                 row_files: Optional[Dict[str, SourceFile]] = None) -> Iterator[SourceFile]:
    try:
        zf = zipfile.ZipFile(data_or_path if not isinstance(data_or_path, bytes) else io.BytesIO(data_or_path))
    except (zipfile.BadZipFile, OSError) as exc:
        warnings.append(f"{label}: not a readable zip ({exc})")
        return
    for info in zf.infolist():
        if info.is_dir():
            continue
        member = info.filename.replace("\\", "/")
        if member.startswith("__MACOSX/") or PurePosixPath(member).name.startswith("._"):
            continue
        if _excluded(member, exclude):
            if row_files is not None and _is_row_file(member):
                path = f"{label}!{member}"
                row_files[path] = SourceFile(path=path, name=PurePosixPath(member).name, size=info.file_size, mtime=mtime,
                                             _read=lambda zf=zf, name=info.filename: zf.read(name), origin="zip")
            continue
        ext = PurePosixPath(member).suffix.lower()
        if ext not in TABLE_EXTS and ext not in ARCHIVE_EXTS and ext not in (".md", ".yaml", ".yml"):
            continue
        if info.file_size > MAX_FILE_BYTES:
            warnings.append(f"{label}!{member}: {info.file_size / 1e6:.0f} MB, larger than the {MAX_FILE_BYTES // 2**20} MB limit; skipped")
            continue

        def _reader(zf=zf, name=info.filename) -> bytes:
            return zf.read(name)
        sf = SourceFile(path=f"{label}!{member}", name=PurePosixPath(member).name, size=info.file_size, mtime=mtime, _read=_reader, origin="zip")
        if ext in ARCHIVE_EXTS:
            if depth >= MAX_ZIP_DEPTH:
                warnings.append(f"{sf.path}: zip nested deeper than {MAX_ZIP_DEPTH} levels; skipped")
                continue
            yield from _zip_members(sf.path, sf.read(), depth + 1, exclude, warnings, mtime, row_files)
        else:
            yield sf


def discover(paths: Iterable[Any], exclude: Optional[List[str]] = None, warnings: Optional[List[str]] = None,
             skipped: Optional[List[Dict[str, Any]]] = None, row_files: Optional[Dict[str, SourceFile]] = None) -> List[SourceFile]:
    """Every readable file under ``paths`` (folders are walked, zips opened). Paths may be str/Path or ``(label, bytes)`` uploads.

    ``skipped`` receives one entry per folder of ``SKIP_DIRS`` that was not read; ``row_files`` receives the per-row
    prediction files by path: they are not loaded here, but rows.py reads them when asked."""
    paths = list(paths)
    explicit = [Path(p).resolve() for p in paths if not isinstance(p, tuple)]
    heavy: Dict[Path, Dict[str, Any]] = {}
    exclude = list(DEFAULT_EXCLUDE if exclude is None else exclude)
    warnings = warnings if warnings is not None else []
    out: List[SourceFile] = []
    for item in paths:
        if isinstance(item, tuple):                                   # an upload: (file name, bytes)
            label, data = item
            ext = PurePosixPath(label).suffix.lower()
            if ext in ARCHIVE_EXTS:
                out.extend(_zip_members(label, data, 1, [p for p in exclude if p != "raw/*.zip"], warnings, 0.0, row_files))
            else:
                out.append(SourceFile(path=label, name=PurePosixPath(label).name, size=len(data), mtime=0.0, _read=lambda d=data: d, origin="upload"))
            continue
        root = Path(item)
        if not root.exists():
            warnings.append(f"{root}: does not exist")
            continue
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        base = root.parent if root.is_file() else root
        for p in files:
            rel = p.relative_to(base).as_posix()
            folder = _skip_dir(rel, SKIP_DIRS) if root.is_dir() else None
            if folder is not None:
                full = p.resolve()
                if any(e == full or e in full.parents for e in explicit if e != root.resolve()):
                    continue                                          # read through its own, explicitly named path
                entry = heavy.setdefault((root / folder).resolve(), {"folder": str(root / folder), "files": 0, "bytes": 0,
                                         "include": f'infinitune ui --results "{root}" --results "{root / folder}"'})
                try:
                    entry["bytes"] += p.stat().st_size
                    entry["files"] += 1
                except OSError as exc:
                    warnings.append(f"{rel}: cannot stat ({exc})")
                continue
            if root.is_dir() and _excluded(rel, exclude):
                if row_files is not None and _is_row_file(rel):
                    row_files[rel] = SourceFile(path=rel, name=p.name, size=p.stat().st_size, mtime=p.stat().st_mtime, _read=lambda p=p: p.read_bytes())
                continue
            ext = p.suffix.lower()
            try:
                st = p.stat()
            except OSError as exc:
                warnings.append(f"{rel}: cannot stat ({exc})")
                continue
            if ext in ARCHIVE_EXTS:
                out.extend(_zip_members(rel if root.is_dir() else p.name, p, 1, exclude, warnings, st.st_mtime, row_files))
            elif ext in TABLE_EXTS or ext in (".md", ".yaml", ".yml"):
                if st.st_size > MAX_FILE_BYTES:
                    warnings.append(f"{rel}: {st.st_size / 1e6:.0f} MB, larger than the {MAX_FILE_BYTES // 2**20} MB limit; skipped")
                    continue
                out.append(SourceFile(path=rel if root.is_dir() else p.name, name=p.name, size=st.st_size, mtime=st.st_mtime,
                                      _read=lambda p=p: p.read_bytes()))
            elif ext == ".xls":
                warnings.append(f"{rel}: the old binary .xls format is not supported; save it as .xlsx or CSV")
    if skipped is not None:
        skipped.extend(heavy.values())
    return out


def fingerprint(paths: Iterable[Any], exclude: Optional[List[str]] = None) -> str:
    """Cheap change detector: names, sizes and modification times of every candidate file (no content is read)."""
    h = hashlib.sha256()
    exclude = list(DEFAULT_EXCLUDE if exclude is None else exclude)
    for item in paths:
        if isinstance(item, tuple):
            h.update(item[0].encode())
            h.update(hashlib.sha256(item[1]).digest())
            continue
        root = Path(item)
        if not root.exists():
            h.update(f"missing:{root}".encode())
            continue
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        base = root.parent if root.is_file() else root
        for p in files:
            rel = p.relative_to(base).as_posix()
            if root.is_dir() and (_excluded(rel, exclude) or _skip_dir(rel, SKIP_DIRS)):
                continue
            if p.suffix.lower() not in TABLE_EXTS | ARCHIVE_EXTS | {".yaml", ".yml"}:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------- parsing

def parse_json(sf: SourceFile) -> Any:
    return json.loads(sf.text())


def parse_jsonl(sf: SourceFile, warnings: Optional[List[str]] = None) -> List[Any]:
    rows = []
    for i, line in enumerate(sf.text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if warnings is not None:
                warnings.append(f"{sf.path}: line {i} is not JSON ({exc.msg}); skipped")
    return rows


_NUM = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


def coerce(value: Any) -> Any:
    """CSV and Excel cells arrive as text; turn numbers, booleans and empty cells into real values."""
    if not isinstance(value, str):
        return value
    v = value.strip()
    if v == "" or v.lower() in ("na", "n/a", "nan", "null", "none", "-"):
        return None
    if _NUM.match(v):
        f = float(v)
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f
    if v.endswith("%") and _NUM.match(v[:-1].strip()):
        return float(v[:-1]) / 100.0
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def parse_delimited(sf: SourceFile) -> List[Dict[str, Any]]:
    text = sf.text()
    delim = "\t" if sf.ext == ".tsv" else None
    if delim is None:
        try:
            delim = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
        except csv.Error:
            delim = ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delim)
    rows = []
    for r in reader:
        rows.append({(k or "").strip(): coerce(v) for k, v in r.items() if k is not None})
        if len(rows) >= MAX_ROWS_PER_TABLE:
            break
    return rows


_XNS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _col_index(ref: str) -> int:
    n = 0
    for ch in ref:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - 64)
        else:
            break
    return n - 1


def parse_xlsx(data: bytes) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Every sheet of an .xlsx workbook as ``(sheet name, rows)``; the first non-empty row is the header."""
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = set(zf.namelist())
    shared: List[str] = []
    if "xl/sharedStrings.xml" in names:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", _XNS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{_XNS['m']}}}t")))
    rels = {}
    if "xl/_rels/workbook.xml.rels" in names:
        for rel in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels")):
            rels[rel.get("Id")] = rel.get("Target", "")
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    out = []
    for sheet in wb.findall("m:sheets/m:sheet", _XNS):
        target = rels.get(sheet.get(f"{{{_XNS['r']}}}id"), "")
        part = target.lstrip("/") if target.startswith("/") else "xl/" + target
        if part not in names:
            continue
        grid: List[List[Any]] = []
        for row in ET.fromstring(zf.read(part)).iter(f"{{{_XNS['m']}}}row"):
            cells: Dict[int, Any] = {}
            for c in row.findall("m:c", _XNS):
                t, ref = c.get("t"), c.get("r", "")
                v = c.find("m:v", _XNS)
                if t == "s" and v is not None:
                    val: Any = shared[int(v.text)] if v.text and int(v.text) < len(shared) else None
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(f"{{{_XNS['m']}}}t"))
                elif t == "b" and v is not None:
                    val = v.text == "1"
                elif v is not None and v.text is not None:
                    val = coerce(v.text) if t != "str" else v.text
                else:
                    val = None
                cells[_col_index(ref) if ref else len(cells)] = val
            if cells:
                width = max(cells) + 1
                grid.append([cells.get(i) for i in range(width)])
            if len(grid) > MAX_ROWS_PER_TABLE:
                break
        grid = [r for r in grid if any(x not in (None, "") for x in r)]
        if not grid:
            continue
        header = [str(h).strip() if h not in (None, "") else f"column_{i + 1}" for i, h in enumerate(grid[0])]
        rows = []
        for r in grid[1:]:
            rows.append({header[i]: coerce(r[i]) if i < len(r) else None for i in range(len(header))})
        out.append((sheet.get("name") or "sheet", rows))
    return out


def parse_parquet(sf: SourceFile) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq                                         # optional dependency; ImportError is reported by the caller
    return pq.read_table(io.BytesIO(sf.read())).slice(0, MAX_ROWS_PER_TABLE).to_pylist()


def flatten(obj: Any, prefix: str = "", out: Optional[Dict[str, Any]] = None, depth: int = 0) -> Dict[str, Any]:
    """Nested dicts become dotted columns; short lists of scalars become one text cell; long lists are left out."""
    out = {} if out is None else out
    if isinstance(obj, dict) and depth < 6:
        for k, v in obj.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(obj, list):
        if all(not isinstance(x, (dict, list)) for x in obj) and len(obj) <= 8:
            out[prefix] = ", ".join("" if x is None else str(x) for x in obj)
    else:
        out[prefix or "value"] = obj
    return out


def generic_tables(sf: SourceFile, warnings: List[str]) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Rows from any table-shaped file, for the Explore view: ``[(table name, rows)]``."""
    ext = sf.ext
    stem = PurePosixPath(sf.name).stem
    if ext in (".csv", ".tsv"):
        return [(stem, parse_delimited(sf))]
    if ext in (".xlsx", ".xlsm"):
        return [(f"{stem} / {name}", rows) for name, rows in parse_xlsx(sf.read())]
    if ext == ".parquet":
        try:
            return [(stem, parse_parquet(sf))]
        except ImportError:
            warnings.append(f"{sf.path}: reading Parquet needs pyarrow (pip install pyarrow)")
            return []
    if ext in (".jsonl", ".ndjson"):
        rows = parse_jsonl(sf, warnings)
        return [(stem, [flatten(r) if isinstance(r, dict) else {"value": r} for r in rows[:MAX_ROWS_PER_TABLE]])]
    if ext == ".json":
        obj = parse_json(sf)
        if isinstance(obj, list):
            return [(stem, [flatten(r) if isinstance(r, dict) else {"value": r} for r in obj[:MAX_ROWS_PER_TABLE]])]
        if isinstance(obj, dict):
            tables = []
            # a dict holding lists of records (e.g. {"rows": [...]}) gives one table per list; the scalars give a one-row table
            for k, v in obj.items():
                if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    tables.append((f"{stem}.{k}", [flatten(x) for x in v[:MAX_ROWS_PER_TABLE]]))
            scalars = {k: v for k, v in flatten({k: v for k, v in obj.items() if not (isinstance(v, list) and v and isinstance(v[0], dict))}).items()}
            if scalars:
                tables.insert(0, (stem, [scalars]))
            return tables
    return []
