"""``check``: config + data profile + machine -> fit verdict. The one entry point shared by CLI, API and UI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from infinitune.catalog import load_catalog
from infinitune.config import resolve
from infinitune.fit.advisor import advise, render_text, settings_from_config
from infinitune.fit.doctor import Machine, cpu_machine, doctor, machine_from_catalog
from infinitune.fit.estimator import Arch, UnsupportedModel, arch_from_catalog, arch_from_hf_config


class UnknownModel(LookupError):
    pass


def resolve_arch(name: str, *, allow_network: bool = True) -> Tuple[Arch, str, Dict[str, Any]]:
    """Architecture for ``name``: a local folder's config.json, else the catalog, else the Hub's config.json (a few KB, no weights).
    Returns (arch, where_it_came_from, catalog_meta)."""
    meta: Dict[str, Any] = dict(load_catalog("model_catalog")["models"].get(name, {}))
    p = Path(name)
    if p.is_dir() and (p / "config.json").is_file():
        return arch_from_hf_config(json.loads((p / "config.json").read_text(encoding="utf-8")), p.name), "local config.json", meta
    if allow_network:
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(name, "config.json")
            return arch_from_hf_config(json.loads(Path(path).read_text(encoding="utf-8")), name, params=meta.get("params")), "Hub config.json", meta
        except UnsupportedModel:
            raise
        except Exception as exc:                                # noqa: BLE001 - offline, gated, or unknown: fall through to the catalog
            hub_error = f"{type(exc).__name__}"
        else:
            hub_error = ""
    else:
        hub_error = "network disabled"
    if name in load_catalog("model_catalog")["models"]:
        return arch_from_catalog(name), f"catalog (Hub config.json not read: {hub_error})", meta
    raise UnknownModel(f"cannot find an architecture for {name!r}: not a local folder, not in the catalog, and the Hub config.json was not reachable ({hub_error}). "
                       "Download the model's config.json next to the model or check the name.")


def resolve_machine(spec: Optional[Dict[str, Any] | str], *, local: Optional[Machine] = None) -> Machine:
    """``None``/'local' -> measured local machine; a catalog id (+ ram_gb) -> what-if machine; {'cpu_ram_gb': n} -> planned CPU box."""
    if spec in (None, "local"):
        return local or doctor(probe=True)
    if isinstance(spec, str):
        return machine_from_catalog(spec)
    if "cpu_ram_gb" in spec:
        return cpu_machine(float(spec["cpu_ram_gb"]))
    return machine_from_catalog(spec["id"], ram_gb=spec.get("ram_gb"))


def run_check(raw_config: Dict[str, Any], *, profile: Optional[Dict[str, Any]] = None, machine: Optional[Machine] = None,
              allow_network: bool = True, budget_hours: Optional[float] = None, calibration_log: Optional[Path] = None, **advise_kw: Any) -> Dict[str, Any]:
    res = resolve(raw=raw_config)
    cfg = res.data
    arch, arch_source, meta = resolve_arch(cfg["model"]["name"], allow_network=allow_network)
    settings = settings_from_config(cfg, profile)
    machine = machine or doctor(probe=True)
    cal_note = None
    if "calibration" not in advise_kw:
        from infinitune.fit.probe import default_log, load_calibration, machine_key
        cal = load_calibration(calibration_log or default_log(), machine_key(machine))
        if cal.n:
            advise_kw["calibration"] = cal
            cal_note = f"estimate calibrated from {cal.n} measured run(s) on this machine (scale {cal.scale:.2f}, median error {cal.median_abs_error:.0%}); this is a fit to a few runs, not a guarantee"
    adv = advise(arch, settings, machine, data=profile, budget_hours=budget_hours or cfg["fit"]["budget_hours"], model_meta=meta, **advise_kw)
    if not meta:
        adv.notes.append(f"model not in the catalog: architecture read from {arch_source}; parameter count is derived from shapes")
    adv.notes.append(f"architecture: {arch_source}")
    if cal_note:
        adv.notes.append(cal_note)
    if profile and profile.get("tokens_source", "").startswith("estimated"):
        adv.notes.append(f"data lengths are {profile['tokens_source']}: run with a tokenizer for measured values")
    line = ""
    if profile:
        n_rows = profile.get("n_rows")
        line = (f"{n_rows:,} rows" if isinstance(n_rows, int) else "unknown row count") + (f" · p99 {profile['p99_tokens']} tokens ({profile.get('tokens_source', '')})" if profile.get("p99_tokens") else "")
        if profile.get("response_tokens_max"):
            line += f" · responses up to {profile['response_tokens_max']} tokens"
    return {"config_hash": res.config_hash, "config_warnings": res.warnings, "advice": adv.to_dict(), "text": render_text(adv, line),
            "machine": machine.to_dict(), "fit_mode": cfg["fit"]["mode"]}
