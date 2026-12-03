"""Fit advisor (WP-3.4): verdict, biggest consumer, system vs config bottlenecks, ranked fixes with one-click diffs.

Inputs are plain data (an ``Arch``, ``Settings``, a ``Machine``, an optional data profile), so the same code serves the
CLI, the UI and tests against hand-built machines. Thresholds and rule text live in ``catalogs/advisor_rules.yaml``;
this module only evaluates them and simulates fixes cumulatively so every listed number is the peak AFTER that fix and
all before it.

Honesty rules:
  * every result says where it came from (``source``: static_estimate | probe | calibrated);
  * a fix never changes quality silently: each carries ``quality`` ("none" or a stated cost);
  * the ETA is only shown when a throughput number exists, and says whether it was measured, from the catalog or assumed.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

from infinitune.catalog import load_catalog
from infinitune.eval.planner import eval_condition
from infinitune.fit.doctor import GB, Machine, machine_from_catalog
from infinitune.fit.estimator import (Arch, Calibration, arch_from_catalog, disk_estimate, eta_seconds, train_memory, verdict)

LABELS = {"RUNS": "RUNS", "TIGHT": "TIGHT", "WONT_RUN": "WON'T RUN"}
MFU = {"cuda": 0.35, "mps": 0.25, "xpu": 0.25, "cpu": 0.40}             # planning assumptions; the probe replaces them


@dataclass
class Settings:
    model: str = ""
    base: str = "bf16"                      # fp32 | bf16 | fp16 | nf4 | mlx4
    r: int = 16
    targets: Any = "all-linear"
    seq: int = 512
    mb: int = 1
    grad_accum: int = 1
    grad_ckpt: bool = False
    response_only: bool = False
    response_tokens: Optional[int] = None   # longest response in tokens (needed for response-only logits)
    lora_dropout: float = 0.05
    steps: int = 1000
    padded_seq: Optional[int] = None        # batches pad to their longest row, so peak memory follows the data's length, not max_seq_length

    @property
    def mem_seq(self) -> int:
        return min(self.padded_seq, self.seq) if self.padded_seq else self.seq

    @property
    def logit_tokens(self) -> int:
        return self.response_tokens if (self.response_only and self.response_tokens) else self.mem_seq


def settings_from_config(cfg: Dict[str, Any], data: Optional[Dict[str, Any]] = None) -> Settings:
    """Map a resolved ConfigV2 dict (plus optional data profile) to ``Settings``; mirrors the trainer's own response-only rule."""
    m, t, lo, ob = cfg.get("model", {}), cfg.get("training", {}), cfg.get("lora", {}), cfg.get("objective", {})
    data = data or {}
    seq = int(m.get("max_seq_length", 512))
    rtok = data.get("response_tokens_max")
    mode = ob.get("response_only_logits", "auto")
    frac = (rtok / seq) if rtok else 1.0
    ro = mode == "on" or (mode == "auto" and rtok is not None and frac < 0.33)
    prec = m.get("precision", "fp32")
    padded = None
    p99 = data.get("p99_tokens")
    if p99 and data.get("tokens_source") == "measured" and not data.get("share_truncated"):
        # the trainer pads each batch to its longest row; the longest of many batches sits a little above the p99, so keep 15% headroom
        padded = min(seq, int(math.ceil(p99 * 1.15 / 8.0) * 8))
    return Settings(padded_seq=padded, model=m.get("name", ""), base="fp32" if prec in ("auto", "int8") else prec, r=int(lo.get("r", 16)), targets=lo.get("target_modules", "all-linear"),
                    seq=seq, mb=int(t.get("batch_size", 4)), grad_accum=int(t.get("gradient_accumulation_steps", 1)),
                    grad_ckpt=bool(t.get("gradient_checkpointing", False)), response_only=bool(ro and rtok), response_tokens=rtok,
                    lora_dropout=float(lo.get("dropout", 0.05)), steps=int(t.get("max_steps", 1000)))


# ------------------------------------------------------------------ fixes: id -> (applicable, apply)

def _round64(n: float) -> int:
    return int(math.ceil(n / 64.0) * 64)


class _Ctx:
    def __init__(self, arch: Arch, machine: Machine, data: Dict[str, Any], rules: Dict[str, Any]):
        self.arch, self.machine, self.data, self.rules = arch, machine, data, rules


def _fix_response_only(s: Settings, c: _Ctx):
    if s.response_only or not s.response_tokens or s.response_tokens >= s.seq:
        return None
    return replace(s, response_only=True), {"objective": {"response_only_logits": "on"}}, "none", "", "identical loss: the LM head is only skipped at unlabeled positions"


def _fix_ckpt(s: Settings, c: _Ctx):
    if s.grad_ckpt:
        return None
    return replace(s, grad_ckpt=True), {"training": {"gradient_checkpointing": True}}, "none", "about 20-35% slower", "activations are recomputed instead of stored"


def _fix_dropout(s: Settings, c: _Ctx):
    if s.lora_dropout <= 0:
        return None
    return replace(s, lora_dropout=0.0), {"lora": {"dropout": 0.0}}, "small: LoRA dropout regularization is lost", "", ""


def _fix_seq(s: Settings, c: _Ctx):
    p99 = c.data.get("p99_tokens")
    if not p99:
        return None
    new = max(_round64(p99), 64)
    if new >= s.seq:
        return None
    share = c.data.get("share_truncated_at_p99", 0.01)
    return replace(s, seq=new, padded_seq=min(s.padded_seq, new) if s.padded_seq else None), {"model": {"max_seq_length": new}}, "none if p99 covers the data (about %.0f%% of examples are cut)" % (share * 100), "", ""


def _fix_mb1(s: Settings, c: _Ctx):
    if s.mb <= 1:
        return None
    return replace(s, mb=1, grad_accum=s.grad_accum * s.mb), {"training": {"batch_size": 1, "gradient_accumulation_steps": s.grad_accum * s.mb}}, "none", "lower throughput", "effective batch is kept by gradient accumulation"


def _fix_4bit(s: Settings, c: _Ctx):
    if s.base in ("nf4", "mlx4"):
        return None
    kind = c.machine.device.kind
    if kind == "cuda":
        if c.machine.backends.get("bitsandbytes") is False:
            return None
        return replace(s, base="nf4"), {"model": {"precision": "nf4"}}, "small (QLoRA); some families are not recommended for 4-bit, see model catalog notes", "", ""
    if kind == "mps":
        return replace(s, base="mlx4"), {"model": {"precision": "nf4"}, "backend": "mlx"}, "small; needs the MLX backend (no bitsandbytes on Mac)", "", ""
    return None                      # CPU/XPU: no 4-bit training backend, so no fix is offered rather than a fake one


FIXES = {"response_only": _fix_response_only, "grad_ckpt": _fix_ckpt, "dropout_zero": _fix_dropout, "seq_to_p99": _fix_seq,
         "micro_batch_1": _fix_mb1, "quantize_4bit": _fix_4bit}


# ------------------------------------------------------------------ results

@dataclass
class FixStep:
    id: str
    text: str
    peak_bytes: float
    utilization: float
    verdict: str
    quality: str
    speed: str
    note: str
    config_diff: Dict[str, Any]
    cumulative_diff: Dict[str, Any]


@dataclass
class Advice:
    verdict: str
    label: str
    headline: str
    source: str
    peak_bytes: float
    usable_bytes: float
    utilization: float
    parts: Dict[str, float]
    biggest: List[Tuple[str, float]]
    fixes: List[FixStep]
    verdict_after_free_fixes: Optional[str]
    verdict_after_all_fixes: Optional[str]
    system_bottlenecks: List[Dict[str, Any]]
    config_bottlenecks: List[Dict[str, Any]]
    eta: Optional[Dict[str, Any]]
    disk: Dict[str, float]
    effective: Dict[str, Any]
    machine: str
    model: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _estimate(arch: Arch, s: Settings, machine: Machine, calibration: Optional[Calibration]) -> Dict[str, float]:
    base = s.base
    return train_memory(arch, base=base, r=s.r, targets=s.targets, seq=s.mem_seq, mb=s.mb, grad_ckpt=s.grad_ckpt, logit_tokens=s.logit_tokens,
                        lora_dropout=s.lora_dropout, device="cuda" if machine.device.kind == "cuda" else "cpu", calibration=calibration)


def _peak(est: Dict[str, float]) -> float:
    return est.get("total_calibrated", est["total"])


def _headline(v: str, peak: float, usable: float, free_after: Optional[Tuple[str, float]], any_fix: bool, blockers: List[str]) -> str:
    g = lambda b: f"{b / GB:.1f} GB"                                                            # noqa: E731
    if blockers:
        return blockers[0]
    if v == "RUNS":
        return f"This should run on this machine: it needs about {g(peak)} of the {g(usable)} available."
    if v == "TIGHT":
        return f"This will probably run, but with little room to spare ({g(peak)} of {g(usable)}). Close other programs or apply the fixes below."
    if free_after and free_after[0] in ("RUNS", "TIGHT"):
        return f"Too big for this machine's memory as configured ({g(peak)} needed, {g(usable)} usable). The free fixes below bring it to about {g(free_after[1])}."
    if any_fix:
        return f"Too big for this machine as configured ({g(peak)} needed, {g(usable)} usable). It only fits with a quality trade-off listed below."
    return f"This will not run on this machine ({g(peak)} needed, {g(usable)} usable) and no fix on this machine closes the gap. Use a bigger machine or a smaller model."


def _smaller_model(arch: Arch, s: Settings, machine: Machine, calibration, usable: float) -> Optional[Dict[str, Any]]:
    cands = []
    for name in load_catalog("model_catalog")["models"]:
        a = arch_from_catalog(name)
        if a.params < arch.params * 0.9:
            cands.append((a.params, name, a))
    for _, name, a in sorted(cands, reverse=True):
        peak = _peak(_estimate(a, s, machine, calibration))
        if peak / usable <= 0.75:
            return {"model": name, "peak_bytes": peak, "params": a.params}
    return None


def _bigger_machine(arch: Arch, s: Settings, calibration) -> Optional[Dict[str, Any]]:
    hw = load_catalog("hardware_catalog")
    colab = hw.get("colab", {})
    avail = {"free": set(colab.get("free", [])), "paid": set(colab.get("paid", [])), "pro_plus": set(colab.get("pro_plus_only", []))}
    best = None
    for g in sorted(hw["nvidia"], key=lambda g: g["mem_gb"]):
        m = machine_from_catalog(g["id"])
        base = s.base
        if base == "bf16" and not g.get("bf16"):
            base = "fp16"
        peak = _peak(train_memory(arch, base=base, r=s.r, targets=s.targets, seq=s.mem_seq, mb=s.mb, grad_ckpt=s.grad_ckpt, logit_tokens=s.logit_tokens,
                                  lora_dropout=s.lora_dropout, device="cuda", calibration=calibration))
        if peak / m.device.usable_bytes <= 0.75:
            tier = next((t for t, ids in avail.items() if g["id"] in ids), "not on Colab")
            best = {"gpu": g["name"], "id": g["id"], "mem_gb": g["mem_gb"], "peak_bytes": peak, "colab_tier": tier}
            break
    return best


def advise(arch: Arch, settings: Settings, machine: Machine, *, data: Optional[Dict[str, Any]] = None, budget_hours: float = 8.0,
           calibration: Optional[Calibration] = None, source: str = "static_estimate", model_meta: Optional[Dict[str, Any]] = None,
           retain_checkpoints: int = 3, processes_holding_base: int = 1, planned_eval_seconds: Optional[float] = None,
           hf_token_valid: Optional[bool] = None, thresholds: Tuple[float, float] = (0.75, 0.95)) -> Advice:
    data = data or {}
    model_meta = model_meta or {}
    rules = load_catalog("advisor_rules")
    dev = machine.device
    s = copy.deepcopy(settings)
    notes: List[str] = []
    blockers: List[str] = []
    system: List[Dict[str, Any]] = []
    config: List[Dict[str, Any]] = []

    # ---- dtype / backend blockers first: they change what is being estimated
    requested = s.base
    if s.base == "bf16" and not dev.bf16:
        s = replace(s, base="fp32" if dev.kind == "cpu" else "fp16")
        system.append({"id": "dtype_unsupported", "kind": "system", "message": f"This device has no working bf16 ({dev.name}); using {s.base}" + (" with loss scaling" if s.base == "fp16" else "") + ".",
                       "fixes": [f["fix"] for f in _rule(rules, "dtype_unsupported").get("fixes_in_order", [])]})
    elif (s.base == "bf16" and dev.kind == "cpu" and dev.tflops_bf16 and dev.tflops_fp32 and dev.tflops_bf16 < 0.5 * dev.tflops_fp32):
        s = replace(s, base="fp32")
        system.append({"id": "bf16_slow", "kind": "system", "message": f"bf16 is {dev.tflops_fp32 / dev.tflops_bf16:.0f}x slower than fp32 on this CPU (measured); estimating fp32.", "fixes": ["train in fp32"]})
    if s.base == "nf4" and dev.kind in ("mps",):
        s = replace(s, base="mlx4")
        notes.append("nf4 needs bitsandbytes (CUDA only); estimating with the MLX 4-bit backend instead.")
    elif s.base == "nf4" and dev.kind in ("cpu", "xpu"):
        blockers.append(f"4-bit (nf4) training is not available on {dev.kind.upper()}: use bf16/fp32 LoRA with a smaller model.")
        system.append({"id": "backend_unsupported", "kind": "system", "message": blockers[0], "fixes": [f["fix"] for f in _rule(rules, "backend_unsupported").get("fixes_in_order", [])]})
    effective = asdict(s)

    est = _estimate(arch, s, machine, calibration)
    peak = _peak(est)
    usable = dev.usable_bytes
    util = peak / usable if usable > 0 else float("inf")
    v, util = verdict(peak, usable, thresholds)
    if blockers:
        v = "WONT_RUN"                                      # an unsupported backend has no memory-based answer
    parts = {k: est[k] for k in ("weights", "activations", "logits", "lora_state", "overhead")}
    biggest = sorted(((k, parts[k]) for k in ("weights", "activations", "logits", "lora_state")), key=lambda kv: -kv[1])[:3]

    # ---- ETA (only with a throughput number; says where it came from)
    eta = None
    tf = dev.peak_tflops(s.base)
    if tf and tf > 0:
        tokens_step = max(s.mb * s.grad_accum * (data.get("mean_tokens") or s.seq), 1)
        resp_frac = (s.response_tokens / s.seq) if s.response_only and s.response_tokens else None
        e = eta_seconds(arch, steps=s.steps, tokens_per_step=int(tokens_step), seq=s.seq, grad_ckpt=s.grad_ckpt, matmul_tflops=tf, mfu=MFU.get(dev.kind, 0.3), response_fraction=resp_frac)
        eta = {**{k: round(x, 1) for k, x in e.items()}, "hours_mid": round(e["mid"] / 3600, 2), "budget_hours": budget_hours,
               "throughput_source": dev.source, "assumption": f"MFU {MFU.get(dev.kind, 0.3)} of the {dev.source} matmul rate; replaced by the probe's measured step time",
               "tokens_basis": "mean tokens per example" if data.get("mean_tokens") else "max_seq_length (upper bound)"}
        if e["mid"] / 3600 > budget_hours:
            system.append({"id": "eta_over_budget", "kind": "system", "message": f"Estimated {e['mid'] / 3600:.1f} h exceeds the {budget_hours:g} h budget (range {e['low'] / 3600:.1f} to {e['high'] / 3600:.1f} h).",
                           "fixes": ["smaller model", "shorter max_seq_length", "fewer steps (check the loss curve plateau)", "a faster machine"]})
            if v == "RUNS":
                v = "TIGHT"
    else:
        notes.append("ETA is shown after the probe: no throughput number for this device yet.")

    # ---- ranked fixes, simulated cumulatively
    fixes: List[FixStep] = []
    free_after: Optional[Tuple[str, float]] = None
    final_v = v
    if v != "RUNS" or blockers:
        ctx = _Ctx(arch, machine, data, rules)
        cur, cur_peak, diff_total = s, peak, {}
        free_done = False
        mem_rule = _rule(rules, "mem_over")
        for fx in mem_rule.get("fixes_in_order", []):
            fid = fx.get("id")
            fn = FIXES.get(fid)
            if fn is None:
                continue
            out = fn(cur, ctx)
            if out is None:
                continue
            new, diff, quality, speed, note = out
            est2 = _estimate(arch, new, machine, calibration)
            p2 = _peak(est2)
            if p2 > cur_peak * 0.95:
                continue                                    # under 5% saved: not worth a setting change or a quality cost
            v2, u2 = verdict(p2, usable, thresholds)
            if quality.startswith("small") and not free_done:
                free_done = True
                free_after = (verdict(cur_peak, usable, thresholds)[0], cur_peak)
            diff_total = _merge(diff_total, diff)
            fixes.append(FixStep(fid, fx.get("fix", fid), p2, u2, v2, quality, speed, note, diff, copy.deepcopy(diff_total)))
            cur, cur_peak = new, p2
            if v2 == "RUNS":
                break
        if not free_done:
            free_after = (verdict(cur_peak, usable, thresholds)[0], cur_peak)
        final_v = verdict(cur_peak, usable, thresholds)[0]
        if final_v != "RUNS":
            alt = _smaller_model(arch, s, machine, calibration, usable)
            if alt:
                fixes.append(FixStep("smaller_model", f"switch to {alt['model']}", alt["peak_bytes"], alt["peak_bytes"] / usable, "RUNS", "task-dependent: smaller models are less capable", "", "", {"model": {"name": alt["model"]}}, {"model": {"name": alt["model"]}}))
            big = _bigger_machine(arch, s, calibration)
            if big:
                system.append({"id": "bigger_machine", "kind": "system", "message": f"{big['gpu']} ({big['mem_gb']} GB) would run this at about {big['peak_bytes'] / GB:.1f} GB" + ("" if big["colab_tier"] == "not on Colab" else f" (available on Colab: {big['colab_tier']} tier)") + ".", "fixes": []})
    all_v = final_v if fixes else None

    # ---- static rules from the catalog, evaluated (not hard-coded thresholds)
    disk = disk_estimate(arch, base=s.base, r=s.r, targets=s.targets, retain=retain_checkpoints)
    sig = {"est_peak": peak, "usable_memory": usable, "precision": requested, "device_bf16": dev.bf16, "quantization": "nf4" if s.base in ("nf4", "mlx4") else "none",
           "device": dev.kind, "max_seq_length": settings.seq, "data_p99_tokens": data.get("p99_tokens"), "share_truncated": data.get("share_truncated"),
           "multi_token_labels": bool(data.get("multi_token_labels")), "output_kind": data.get("output_kind"), "n_classes": data.get("n_classes"),
           "free_disk_gb": (machine.disk_free_bytes / GB) if machine.disk_free_bytes is not None else None, "download_gb": disk["download_bytes"] / GB,
           "checkpoints_gb": disk["checkpoints_total"] / GB, "license_gate": bool(model_meta.get("license_gate")), "hf_token_valid": bool(hf_token_valid) if hf_token_valid is not None else machine.hf_token_present,
           "needs_remote_code": bool(model_meta.get("needs_remote_code")), "on_battery": bool(machine.on_battery), "thermal_throttling": False,
           "co_resident_peak": (peak + (processes_holding_base - 1) * est["weights"]) if processes_holding_base > 1 else None, "planned_eval_time": planned_eval_seconds,
           "planned_train_time": (eta or {}).get("mid"), "checkpoint_io_time": None, "step_time": None, "save_every": None}
    skip = {"mem_over", "dtype_unsupported", "backend_unsupported"}
    for r in rules.get("static_checks", []):
        if r["id"] in skip:
            continue
        try:
            fired = eval_condition(r["when"], {k: v_ for k, v_ in sig.items() if v_ is not None})
        except (TypeError, ValueError, KeyError):
            continue                                        # inputs for this rule are not available yet
        if not fired or (r["id"] == "disk_low" and sig["free_disk_gb"] is None):
            continue
        msg = r.get("message")
        if msg:
            try:
                msg = msg.format_map({"share_pct": f"{(sig['share_truncated'] or 0) * 100:.1f}%"})
            except (KeyError, IndexError, ValueError):
                pass
        item = {"id": r["id"], "kind": r.get("kind", "config"), "message": msg or _default_msg(r["id"], sig, data), "fixes": [f.get("fix", "") for f in r.get("fixes_in_order", [])]}
        (system if item["kind"] == "system" else config).append(item)
    if machine.on_battery and not any(x["id"] == "laptop_power" for x in system):
        system.append({"id": "laptop_power", "kind": "system", "message": _rule(rules, "laptop_power")["message"], "fixes": []})
    # response-only needs the labelled length: tell the user what is missing instead of silently skipping the fix
    if not settings.response_only and not settings.response_tokens and v != "RUNS":
        notes.append("Response-only logits is skipped because the response length is unknown: run `data inspect` so the longest response is measured.")

    label = LABELS[v]
    if v == "WONT_RUN":
        if blockers:
            label = "WON'T RUN"
        elif free_after and free_after[0] in ("RUNS", "TIGHT"):
            label = "WON'T FIT AS CONFIGURED"
        elif fixes:
            label = "WON'T FIT AS CONFIGURED (needs a quality trade-off)"
    head = _headline(v, peak, usable, free_after, bool(fixes), blockers)
    return Advice(verdict=v, label=label, headline=head, source=source if not (calibration and calibration.n) else "calibrated", peak_bytes=peak, usable_bytes=usable, utilization=util,
                  parts=parts, biggest=biggest, fixes=fixes, verdict_after_free_fixes=free_after[0] if free_after else None, verdict_after_all_fixes=all_v,
                  system_bottlenecks=system, config_bottlenecks=config, eta=eta, disk=disk, effective=effective, machine=machine.describe(), model=settings.model or arch.name, notes=notes)


def _rule(rules: Dict[str, Any], rid: str) -> Dict[str, Any]:
    for r in rules.get("static_checks", []):
        if r["id"] == rid:
            return r
    return {}


def _default_msg(rid: str, sig: Dict[str, Any], data: Dict[str, Any]) -> str:
    if rid == "seq_waste":
        return f"max_seq_length is {sig['max_seq_length']} but the p99 example is {sig['data_p99_tokens']} tokens: padding and memory are wasted."
    if rid == "truncation_loss":
        return f"{(sig['share_truncated'] or 0) * 100:.1f}% of examples are cut. Prompts are cut from the left, responses are kept."
    if rid == "disk_low":
        return f"Free disk {sig['free_disk_gb']:.1f} GB is below download {sig['download_gb']:.1f} GB + checkpoints {sig['checkpoints_gb']:.2f} GB + 2 GB."
    if rid == "multi_token_labels":
        return "Some labels are more than one token or share a first token: first-token scoring would be wrong."
    if rid == "many_labels":
        return f"{sig['n_classes']} classes: generating the label as text is slow and error-prone."
    if rid == "co_resident_copies":
        return "Trainer, evaluator and server would each load the base model; together they exceed usable memory."
    return rid


# ------------------------------------------------------------------ text rendering (same JSON feeds the UI)

def render_text(a: Advice, data_line: str = "") -> str:
    g = lambda b: f"{b / GB:.1f} GB"                                                           # noqa: E731
    lines = [f"Machine   {a.machine}", f"Model     {a.model}"]
    if data_line:
        lines.append(f"Data      {data_line}")
    lines.append(f"Verdict   {a.label}   {a.source.replace('_', ' ')} {g(a.peak_bytes)} of {g(a.usable_bytes)} usable")
    lines.append(f"          {a.headline}")
    lines.append("Biggest   " + " · ".join(f"{k} {g(b)}" for k, b in a.biggest))
    if a.fixes:
        for i, f in enumerate(a.fixes, 1):
            lines.append(f"{'Fixes' if i == 1 else '':9s} {i}. {'+ ' if i > 1 else ''}{f.text}{(' (' + f.speed + ')') if f.speed else ''}  → {g(f.peak_bytes)}  {LABELS[f.verdict]}" + (f"  [quality: {f.quality}]" if f.quality not in ("none", "") else ""))
    sysb = [x for x in a.system_bottlenecks]
    lines.append("System    " + ("; ".join(x["message"].rstrip(".") for x in sysb) if sysb else "nothing limiting beyond memory" + ("" if a.eta else "; ETA shown after the probe")))
    cfg = a.config_bottlenecks
    lines.append("Config    " + ("; ".join(x["message"].rstrip(".") for x in cfg) if cfg else "no wasteful settings found"))
    if a.eta:
        lines.append(f"ETA       about {a.eta['hours_mid']:.1f} h (range {a.eta['low'] / 3600:.1f} to {a.eta['high'] / 3600:.1f} h; {a.eta['throughput_source']} throughput, {a.eta['tokens_basis']})")
    for n in a.notes:
        lines.append(f"Note      {n}")
    lines.append(f"Source    {a.source.replace('_', ' ')}" + (" (not yet probed on this machine)" if a.source == "static_estimate" else ""))
    return "\n".join(lines)
