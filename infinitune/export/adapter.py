"""Adapter bundles: the LoRA weights plus a manifest that says exactly what they were trained against."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from infinitune.store.events import scrub

FORMAT_VERSION = 1
WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
REQUIRED = ("adapter_config.json",)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class AdapterBundle:
    path: Path
    manifest: Dict[str, Any]


def export_adapter(adapter_dir: str | Path, out_dir: str | Path, *, base_model: str, base_revision: Optional[str] = None, template_hash: Optional[str] = None,
                   config: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None, provenance: Optional[Dict[str, Any]] = None,
                   licenses: Optional[Dict[str, Any]] = None) -> AdapterBundle:
    """Copy the adapter files and write ``manifest.json`` with a SHA-256 per file. Refuses pickle (.bin) weights unless nothing else exists."""
    src, dst = Path(adapter_dir), Path(out_dir)
    for r in REQUIRED:
        if not (src / r).is_file():
            raise FileNotFoundError(f"{src} has no {r}: not a PEFT adapter directory")
    weights = [w for w in WEIGHT_FILES if (src / w).is_file()]
    if not weights:
        raise FileNotFoundError(f"{src} has no adapter weights ({' or '.join(WEIGHT_FILES)})")
    weight = weights[0]
    dst.mkdir(parents=True, exist_ok=True)
    files = [weight, "adapter_config.json"] + [n for n in ("README.md", "tokenizer_config.json") if (src / n).is_file()]
    for name in files:
        shutil.copy2(src / name, dst / name)
    acfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    manifest = {"format_version": FORMAT_VERSION, "created": time.time(), "base_model": base_model, "base_revision": base_revision, "template_hash": template_hash,
                "rank": acfg.get("r"), "alpha": acfg.get("lora_alpha"), "target_modules": sorted(acfg.get("target_modules") or []), "weights_format": "safetensors" if weight.endswith(".safetensors") else "pickle",
                "files": {n: {"sha256": _sha256(dst / n), "bytes": (dst / n).stat().st_size} for n in files},
                "config": scrub(config) if config else None, "metrics": metrics, "provenance": provenance, "licenses": licenses}
    if manifest["weights_format"] == "pickle":
        manifest["warnings"] = ["weights are a pickle (.bin): load only from sources you trust; re-save as safetensors when possible"]
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return AdapterBundle(dst, manifest)


def verify_adapter(bundle_dir: str | Path) -> List[str]:
    """Return a list of problems (empty = intact): missing files, wrong digests, unknown format version."""
    d = Path(bundle_dir)
    mpath = d / "manifest.json"
    if not mpath.is_file():
        return ["manifest.json is missing"]
    try:
        m = json.loads(mpath.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"manifest.json is not valid JSON: {exc}"]
    problems: List[str] = []
    if m.get("format_version") != FORMAT_VERSION:
        problems.append(f"unsupported manifest format_version {m.get('format_version')!r}")
    for name, meta in (m.get("files") or {}).items():
        p = d / name
        if not p.is_file():
            problems.append(f"{name} is missing")
        elif _sha256(p) != meta.get("sha256"):
            problems.append(f"{name} does not match its recorded SHA-256 (corrupted or modified)")
    return problems


def ollama_modelfile(*, base: str, adapter: Optional[str] = None, system: Optional[str] = None, template: Optional[str] = None, parameters: Optional[Dict[str, Any]] = None) -> str:
    """Text of an Ollama Modelfile. ``base`` and ``adapter`` are paths or names Ollama can resolve (a GGUF adapter converted with llama.cpp)."""
    lines = [f"FROM {base}"]
    if adapter:
        lines.append(f"ADAPTER {adapter}")
    for k, v in (parameters or {}).items():
        lines.append(f"PARAMETER {k} {v}")
    if template:
        lines.append(f'TEMPLATE """{template}"""')
    if system:
        lines.append(f'SYSTEM """{system}"""')
    return "\n".join(lines) + "\n"


def push_to_hub(bundle_dir: str | Path, repo_id: str, *, private: bool = True, confirm: bool = False, dry_run: bool = True, token: Optional[str] = None) -> Dict[str, Any]:
    """Upload a bundle. Private by default and dry-run by default: publishing is outward-facing, so it needs ``confirm=True`` AND
    ``dry_run=False``. Never exercised by the test suite or the build that shipped it (NOT RUN)."""
    problems = verify_adapter(bundle_dir)
    if problems:
        raise ValueError("refusing to upload a bundle that fails verification: " + "; ".join(problems))
    m = json.loads((Path(bundle_dir) / "manifest.json").read_text(encoding="utf-8"))
    from infinitune.export.card import screen_licenses
    screened = screen_licenses(m.get("licenses") or {})
    plan = {"repo_id": repo_id, "private": private, "files": sorted(m["files"]) + ["manifest.json"], "license_findings": screened}
    if dry_run or not confirm:
        return {**plan, "uploaded": False, "reason": "dry run: pass dry_run=False and confirm=True to upload"}
    if not private and screened:
        raise ValueError("refusing to make a public upload while license findings are open: " + "; ".join(f["message"] for f in screened))
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(bundle_dir), repo_id=repo_id)
    return {**plan, "uploaded": True}
