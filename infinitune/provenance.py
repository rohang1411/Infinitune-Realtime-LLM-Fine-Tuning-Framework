"""Provenance and real-or-fail result records (plan principles 1 and 2).

A number that was not measured must never be written. Every result is one of:

* ``ok``       a value that was measured, carrying provenance
* ``error``    something was attempted and failed; the reason is recorded
* ``not_run``  nothing was attempted; the reason is recorded

``Result`` has no place to put a value unless the status is ``ok``, so a failed
or skipped measurement cannot be mistaken for a measured one.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

STATUS_OK = "ok"
STATUS_ERROR = "error"
STATUS_NOT_RUN = "not_run"
STATUSES = (STATUS_OK, STATUS_ERROR, STATUS_NOT_RUN)

ROOT = Path(__file__).resolve().parents[1]

PROVENANCE_FIELDS = (
    "run_id", "code_sha", "config_hash", "dataset_sha", "eval_set_sha",
    "model_revision", "adapter_sha", "hardware", "n", "seed", "metric_version",
)


class FabricationError(RuntimeError):
    """Raised when code tries to record a value without measuring it."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: os.PathLike) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_hash(obj: Any) -> str:
    """Hash any JSON-serialisable object independent of key order."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)
    return sha256_bytes(blob.encode("utf-8"))


def git_sha(cwd: Optional[Path] = None) -> str:
    """Current commit, ``unknown`` if git is unavailable, ``+dirty`` if edited."""
    try:
        base = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd or ROOT, capture_output=True,
                              text=True, timeout=10)
        if base.returncode != 0:
            return "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd or ROOT,
                               capture_output=True, text=True, timeout=10)
        suffix = "+dirty" if dirty.stdout.strip() else ""
        return base.stdout.strip() + suffix
    except Exception:
        return "unknown"


def hardware_summary() -> Dict[str, Any]:
    """Cheap, dependency-free description of the machine. Never raises."""
    info: Dict[str, Any] = {
        "os": platform.system(), "os_release": platform.release(),
        "machine": platform.machine(), "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }
    try:
        import psutil  # type: ignore
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception as exc:
        info["ram_error"] = type(exc).__name__
    try:
        import torch  # type: ignore
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
        mps = getattr(torch.backends, "mps", None)
        info["mps"] = bool(mps and mps.is_available())
    except Exception as exc:
        info["torch_error"] = type(exc).__name__
    return info


@dataclass
class Provenance:
    run_id: Optional[str] = None
    code_sha: Optional[str] = None
    config_hash: Optional[str] = None
    dataset_sha: Optional[str] = None
    eval_set_sha: Optional[str] = None
    model_revision: Optional[str] = None
    adapter_sha: Optional[str] = None
    hardware: Optional[Dict[str, Any]] = None
    n: Optional[int] = None
    seed: Optional[int] = None
    metric_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def missing(self, required: Iterable[str]) -> list:
        return [k for k in required if getattr(self, k, None) in (None, "", {})]

    @classmethod
    def capture(cls, **overrides: Any) -> "Provenance":
        p = cls(code_sha=git_sha(), hardware=hardware_summary())
        for key, value in overrides.items():
            if key not in PROVENANCE_FIELDS:
                raise KeyError(f"unknown provenance field: {key}")
            setattr(p, key, value)
        return p


@dataclass
class Result:
    """One measurement. ``value`` exists only when ``status == 'ok'``."""

    status: str
    value: Any = None
    reason: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)
    detail: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.status != STATUS_OK and self.value is not None:
            raise FabricationError("a non-ok result may not carry a value")
        if self.status != STATUS_OK and not self.reason:
            raise FabricationError("a non-ok result must say why")

    @classmethod
    def ok(cls, value: Any, provenance: Optional[Provenance] = None, **detail: Any) -> "Result":
        if value is None:
            raise FabricationError("an ok result needs a measured value")
        return cls(STATUS_OK, value=value, provenance=(provenance.to_dict() if provenance else {}),
                   detail=detail)

    @classmethod
    def error(cls, reason: str, **detail: Any) -> "Result":
        return cls(STATUS_ERROR, reason=str(reason), detail=detail)

    @classmethod
    def not_run(cls, reason: str, **detail: Any) -> "Result":
        return cls(STATUS_NOT_RUN, reason=str(reason), detail=detail)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"status": self.status}
        if self.status == STATUS_OK:
            out["value"] = self.value
            out["provenance"] = self.provenance
        else:
            out["reason"] = self.reason
        if self.detail:
            out["detail"] = self.detail
        return out


def require_provenance(summary: Dict[str, Any], required: Iterable[str] = ("code_sha", "n", "metric_version")) -> bool:
    """True only for an ``ok`` summary that carries the required provenance."""
    if not isinstance(summary, dict) or summary.get("status") != STATUS_OK:
        return False
    prov = summary.get("provenance")
    if not isinstance(prov, dict):
        return False
    return all(prov.get(k) not in (None, "", {}) for k in required)


def write_summary(path: os.PathLike, summary: Dict[str, Any], *, max_bytes: int = 20_000) -> Path:
    """Write a run summary atomically and keep it small enough to commit."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(summary, indent=2, sort_keys=True, default=str)
    if len(blob.encode("utf-8")) > max_bytes:
        raise ValueError(f"summary exceeds {max_bytes} bytes; move bulk data to a separate artifact")
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(blob, encoding="utf-8")
    os.replace(tmp, p)
    return p
