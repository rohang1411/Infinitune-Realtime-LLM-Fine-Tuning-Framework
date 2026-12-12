"""Get the raw HuffPost News Category file onto the machine and make sure it is the right thing before anything is prepared from it.

Order: a file you uploaded (Kaggle's ``News_Category_Dataset_v3.json`` or the same name from anywhere) wins over a download, because it is the original release; otherwise the
Hugging Face mirror ``heegyu/news-category-dataset`` (``data.json``, 87 MB; licence on that page: cc-by-4.0, while the Wild-Time README says CC0 - both are recorded in the report).
The file's size and SHA-256 are returned so they go into the run's data fingerprint.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

HF_REPO, HF_FILE = "heegyu/news-category-dataset", "data.json"
UPLOAD_DIRS = ("/content", "/kaggle/input", ".")
NEEDED_KEYS = ("headline", "category", "date")
MIN_ROWS = 150_000          # the 2012-2022 release has about 210,000; the 2012-2018 one about 200,000


def find_uploaded(search: Sequence[str] = UPLOAD_DIRS) -> Optional[Path]:
    for base in map(Path, search):
        if not base.is_dir():
            continue
        for pat in ("News_Category_Dataset*.json*", "*news*categor*.json*", "*News*Categor*.json*"):
            hits = sorted(p for p in (base.rglob(pat) if str(base).endswith("kaggle/input") else base.glob(pat)) if p.is_file() and p.stat().st_size > 10_000_000)
            if hits:
                return hits[0]
    return None


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_raw(path: Path, *, min_rows: Optional[int] = None) -> Dict[str, Any]:
    """Raise ValueError unless the file looks like the HuffPost release: JSON lines (or one JSON array) with headline, category and date, and enough rows."""
    from infinitune.streaming import prep as R
    min_rows = MIN_ROWS if min_rows is None else min_rows
    rows = R.read_raw(path)
    if len(rows) < min_rows:
        raise ValueError(f"{path} has {len(rows)} rows; the HuffPost release has about 200,000 (at least {min_rows} expected). Is it the whole file?")
    missing = [k for k in NEEDED_KEYS if k not in rows[0]]
    if missing:
        raise ValueError(f"{path}: the first row has no {missing}; columns found: {sorted(rows[0])}")
    years = sorted({str(r.get("date", ""))[:4] for r in rows[:: max(1, len(rows) // 5000)]})
    return {"rows": len(rows), "years_sampled": years, "columns": sorted(rows[0])}


def fetch_raw(dest_dir: Path, *, search: Sequence[str] = UPLOAD_DIRS, log: Callable[[str], None] = print, download: Optional[Callable[..., str]] = None) -> Dict[str, Any]:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    up = find_uploaded(search)
    if up is not None:
        path, source = up, f"uploaded file {up}"
    else:
        if download is None:
            from huggingface_hub import hf_hub_download
            download = hf_hub_download
        log(f"[data] no uploaded file found; downloading {HF_REPO}/{HF_FILE} from Hugging Face (87 MB)")
        try:
            path = Path(download(repo_id=HF_REPO, filename=HF_FILE, repo_type="dataset", local_dir=str(dest_dir)))
        except Exception as exc:        # not a silent catch: it is re-raised with the way out
            raise RuntimeError(f"could not download {HF_REPO}/{HF_FILE} ({type(exc).__name__}: {exc}). Download News_Category_Dataset_v3.json from Kaggle "
                               f"(rmisra/news-category-dataset) on your own computer, drop it into the Files panel (/content) and run this cell again.") from exc
        source = f"Hugging Face {HF_REPO}/{HF_FILE}"
    info = check_raw(path)
    out = {"path": str(path), "source": source, "bytes": path.stat().st_size, "sha256": sha256_of(path), **info}
    (dest_dir / "raw_source.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"[data] using {source}: {out['rows']} rows, {out['bytes'] / 1e6:.0f} MB, sha256 {out['sha256'][:16]}...")
    return out
