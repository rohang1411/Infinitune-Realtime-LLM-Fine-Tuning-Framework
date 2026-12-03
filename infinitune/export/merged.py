"""Merged-weight export and GGUF conversion planning.

``export_merged`` folds a verified LoRA adapter into its base model and saves a plain Transformers checkpoint (safetensors).
It is the input for every runtime that cannot load adapters (llama.cpp, Ollama without ADAPTER, MLX). The merge is checked,
not assumed: the caller can ask for a logit comparison against the adapter model on a probe prompt, and the manifest records the
digest of every written file.

GGUF is produced by llama.cpp's own converter, which this package does not bundle. ``gguf_plan`` finds it (``LLAMA_CPP_DIR`` or
an explicit path) and returns the exact commands, or a ``not_run`` result that says what is missing. Nothing here fabricates a
GGUF file or runs a converter that is not present.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from infinitune.export.adapter import verify_adapter
from infinitune.provenance import Result


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def export_merged(bundle_dir: str | Path, out_dir: str | Path, *, base_model: Optional[str] = None, dtype: str = "float32", verify_prompt: Optional[str] = "The movie was",
                  max_logit_diff: float = 1e-3, overwrite: bool = False) -> Dict[str, Any]:
    """Merge the adapter in ``bundle_dir`` (an exported bundle with manifest.json) into its base model and write a Transformers checkpoint to ``out_dir``."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    bundle, out = Path(bundle_dir), Path(out_dir)
    problems = verify_adapter(bundle)
    if problems:
        raise ValueError("adapter bundle failed verification, nothing was merged: " + "; ".join(problems))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    base = base_model or manifest["base_model"]
    if base_model and base_model != manifest["base_model"]:
        raise ValueError(f"adapter was trained on {manifest['base_model']!r}, not {base_model!r}; merging would produce a model the adapter was never validated on")
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} is not empty; pass overwrite=True to replace it")
    dt = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(base, revision=manifest.get("base_revision"))
    model = AutoModelForCausalLM.from_pretrained(base, revision=manifest.get("base_revision"), torch_dtype=dt)
    peft_model = PeftModel.from_pretrained(model, str(bundle), is_trainable=False).eval()
    diff = None
    if verify_prompt:
        ids = tok(verify_prompt, return_tensors="pt")
        with torch.no_grad():
            before = peft_model(**ids).logits
    merged = peft_model.merge_and_unload().eval()
    if verify_prompt:
        with torch.no_grad():
            after = merged(**ids).logits
        diff = float((before - after).abs().max())
        if diff > max_logit_diff:
            raise RuntimeError(f"merged model disagrees with the adapter model (max logit difference {diff:.2e} > {max_logit_diff:.0e}); not writing it")
    if out.exists() and overwrite:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    files = {p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()}
    info = {"format": "transformers-merged", "created": time.time(), "base_model": base, "base_revision": manifest.get("base_revision"), "dtype": dtype,
            "adapter_files": manifest.get("files"), "template_hash": manifest.get("template_hash"), "max_logit_diff_vs_adapter": diff,
            "verify_prompt": verify_prompt, "files": files}
    (out / "merge_manifest.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return info


def find_llama_cpp(path: Optional[str | Path] = None) -> Optional[Path]:
    for cand in (path, os.environ.get("LLAMA_CPP_DIR")):
        if cand and (Path(cand) / "convert_hf_to_gguf.py").is_file():
            return Path(cand)
    return None


def gguf_plan(merged_dir: str | Path, out_file: str | Path, *, outtype: str = "q8_0", llama_cpp: Optional[str | Path] = None) -> Result:
    """The commands that turn a merged checkpoint into a GGUF file, or ``not_run`` naming what is missing."""
    d = find_llama_cpp(llama_cpp)
    if d is None:
        return Result.not_run("llama.cpp was not found: set LLAMA_CPP_DIR to a checkout that contains convert_hf_to_gguf.py (https://github.com/ggml-org/llama.cpp), "
                              "then run this again. No GGUF file was produced.")
    if not (Path(merged_dir) / "config.json").is_file():
        return Result.not_run(f"{merged_dir} is not a merged Transformers checkpoint (run `infinitune export --merged` first)")
    cmd = [sys.executable, str(d / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(out_file), "--outtype", outtype]
    return Result.ok({"command": cmd, "llama_cpp": str(d), "out_file": str(out_file)}, None, note="run the command to convert; this function only plans it")


def run_gguf(plan: Result, *, timeout: float = 3600.0) -> Dict[str, Any]:
    """Run a planned conversion. ``ok`` requires exit code 0 AND a non-empty output file; anything else is an error with the converter's stderr tail."""
    if plan.status != "ok":
        return {"status": plan.status, "reason": plan.reason}
    cp = subprocess.run(plan.value["command"], capture_output=True, text=True, timeout=timeout)
    out = Path(plan.value["out_file"])
    wrote = out.is_file() and out.stat().st_size > 0
    if cp.returncode == 0 and wrote:
        return {"status": "ok", "out_file": str(out), "bytes": out.stat().st_size, "sha256": _sha256(out), "command": plan.value["command"]}
    reason = f"converter exited {cp.returncode}" if cp.returncode else "converter exited 0 but wrote no file"
    return {"status": "error", "reason": reason, "stderr_tail": cp.stderr[-600:], "command": plan.value["command"]}
