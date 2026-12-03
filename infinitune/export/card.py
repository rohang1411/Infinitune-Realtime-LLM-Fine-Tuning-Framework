"""Model card rendering from provenance-backed values only, plus license screening before any publish."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

NONCOMMERCIAL_MARKERS = ("-nc", "non-commercial", "noncommercial", "research-only", "research only", "cc-by-nc", "academic")
RESTRICTED_MARKERS = ("llama", "gemma", "openrail", "custom", "other")          # permissive-with-conditions: show the terms, do not auto-clear


class LicenseProblem(ValueError):
    pass


def screen_licenses(licenses: Dict[str, Any]) -> List[Dict[str, str]]:
    """``licenses``: {'base_model': 'apache-2.0', 'datasets': {'name': 'license'}}. Returns findings; an empty list is NOT a legal clearance,
    it only means no known-restrictive marker matched."""
    findings: List[Dict[str, str]] = []
    items = [("base model", licenses.get("base_model"))] + [(f"dataset {k}", v) for k, v in (licenses.get("datasets") or {}).items()]
    for what, lic in items:
        if not lic:
            findings.append({"severity": "warn", "what": what, "message": f"{what}: license unknown: check it before publishing"})
            continue
        low = str(lic).lower()
        if any(m in low for m in NONCOMMERCIAL_MARKERS):
            findings.append({"severity": "block", "what": what, "message": f"{what} is licensed {lic} (non-commercial): a public or commercial release may not be allowed"})
        elif any(m in low for m in RESTRICTED_MARKERS):
            findings.append({"severity": "warn", "what": what, "message": f"{what} uses {lic}, which carries use conditions: read them before sharing"})
    return findings


def _fmt(v: Any) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def render_model_card(*, name: str, base_model: str, manifest: Dict[str, Any], metrics: Optional[Dict[str, Any]] = None, baselines: Optional[Dict[str, Any]] = None,
                      intended_use: str = "", limitations: Optional[List[str]] = None) -> str:
    """Markdown card. Every metric needs ``value`` and ``provenance`` (run id or file); one without provenance is listed as unverified,
    not dropped silently and not presented as fact. ``intended_use`` is left as a visible TODO for the owner when empty."""
    lines = [f"# {name}", "", f"LoRA adapter for `{base_model}`" + (f" at revision `{manifest['base_revision']}`" if manifest.get("base_revision") else " (base revision not recorded)") + ".", ""]
    lines += ["## Training", "", f"- rank {manifest.get('rank')}, alpha {manifest.get('alpha')}, target modules: {', '.join(manifest.get('target_modules') or []) or 'unknown'}",
              f"- weights format: {manifest.get('weights_format')}"]
    prov = manifest.get("provenance") or {}
    for k in ("run_id", "code_sha", "config_hash", "dataset_sha", "eval_set_sha", "seed"):
        if prov.get(k):
            lines.append(f"- {k}: `{prov[k]}`")
    lines += ["", "## Evaluation", ""]
    if not metrics:
        lines.append("_No evaluation results are attached to this adapter._")
    else:
        lines += ["| metric | value | n | 95% CI | baseline | provenance |", "|---|---|---|---|---|---|"]
        for k, m in metrics.items():
            ci = f"{_fmt(m['ci'][0])} to {_fmt(m['ci'][1])}" if m.get("ci") else "not computed"
            base = _fmt((baselines or {}).get(k)) if baselines and k in baselines else "none recorded"
            src = m.get("provenance") or "UNVERIFIED (no provenance)"
            lines.append(f"| {k} | {_fmt(m['value'])} | {m.get('n', 'unknown')} | {ci} | {base} | {src} |")
    lines += ["", "## Intended use", "", intended_use.strip() or "TODO (owner): describe who should use this adapter and for what.", "", "## Known limitations", ""]
    lines += [f"- {x}" for x in (limitations or [])] or ["- None recorded: the owner should list failure modes seen in the evaluation."]
    findings = screen_licenses(manifest.get("licenses") or {})
    lines += ["", "## Licenses", ""]
    lines += [f"- {f['severity'].upper()}: {f['message']}" for f in findings] or ["- No restrictive license marker matched. This is not legal advice."]
    return "\n".join(lines) + "\n"
