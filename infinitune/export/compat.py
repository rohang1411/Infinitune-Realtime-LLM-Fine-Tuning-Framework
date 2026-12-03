"""Adapter compatibility checks before serving (WP-4.11): refuse a mismatch with a message that says what to change."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class CompatIssue:
    code: str
    message: str
    fatal: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {"code": code_of(self), "message": self.message, "fatal": self.fatal}


def code_of(i: CompatIssue) -> str:
    return i.code


def check_adapter_compat(manifest: Dict[str, Any], serving: Dict[str, Any]) -> List[CompatIssue]:
    """``serving``: {base_model, base_revision?, max_lora_rank?, supported_targets?, template_hash?, adapter_format?}. Empty list = compatible."""
    out: List[CompatIssue] = []
    if manifest.get("base_model") != serving.get("base_model"):
        out.append(CompatIssue("base_mismatch", f"adapter was trained on {manifest.get('base_model')!r} but the server runs {serving.get('base_model')!r}: weights from one base are meaningless on another"))
    rev_a, rev_s = manifest.get("base_revision"), serving.get("base_revision")
    if rev_a and rev_s and rev_a != rev_s:
        out.append(CompatIssue("revision_mismatch", f"base revision differs (adapter {rev_a[:10]}, server {rev_s[:10]}): outputs may change; pin the same revision", fatal=False))
    elif not rev_a:
        out.append(CompatIssue("revision_unknown", "the adapter does not record a base revision, so an identical base cannot be proven", fatal=False))
    mr = serving.get("max_lora_rank")
    if mr is not None and manifest.get("rank") and manifest["rank"] > mr:
        out.append(CompatIssue("rank_too_high", f"adapter rank {manifest['rank']} exceeds the engine limit {mr}: raise the engine's max LoRA rank or retrain with rank <= {mr}"))
    sup = serving.get("supported_targets")
    if sup is not None:
        bad = sorted(set(manifest.get("target_modules") or []) - set(sup))
        if bad:
            out.append(CompatIssue("unsupported_targets", f"adapter targets modules the engine cannot apply: {', '.join(bad)}"))
    th_a, th_s = manifest.get("template_hash"), serving.get("template_hash")
    if th_a and th_s and th_a != th_s:
        out.append(CompatIssue("template_mismatch", "the chat template differs from the one used in training: prompts would be formatted differently than the model learned (see template_hash)"))
    if serving.get("adapter_format") and manifest.get("weights_format") == "pickle" and serving["adapter_format"] == "safetensors":
        out.append(CompatIssue("pickle_weights", "the engine only loads safetensors but this adapter is a pickle: re-export as safetensors"))
    return out
