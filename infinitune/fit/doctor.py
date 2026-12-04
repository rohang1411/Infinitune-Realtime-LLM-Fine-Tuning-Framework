"""Machine doctor (WP-3.3): what this machine can really do, measured where possible.

Every number carries a ``source``: ``measured`` (a probe ran on this machine), ``catalog`` (vendor datasheet from the
hardware catalog, used for what-if planning) or ``assumed``. Probes are small, time-bounded and independent: one that
fails reports ``status: error`` with the reason and never stops the others. Nothing here downloads anything.

``Machine`` is a plain dataclass so the advisor can be tested against hand-built machines and used for "what if I ran
this on a T4" planning without owning one.
"""

from __future__ import annotations

import os
import platform
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from infinitune.catalog import load_catalog

GB = 1e9


@dataclass
class Device:
    kind: str = "cpu"                      # cuda | mps | xpu | cpu
    name: str = "cpu"
    total_bytes: float = 0.0
    usable_bytes: float = 0.0
    bf16: bool = False
    fp16: bool = True
    tflops_fp32: Optional[float] = None
    tflops_bf16: Optional[float] = None
    tflops_fp16: Optional[float] = None
    bw_gbs: Optional[float] = None
    source: str = "assumed"

    def peak_tflops(self, precision: str) -> Optional[float]:
        order = {"bf16": (self.tflops_bf16, self.tflops_fp16, self.tflops_fp32),
                 "fp16": (self.tflops_fp16, self.tflops_bf16, self.tflops_fp32),
                 "nf4": (self.tflops_bf16, self.tflops_fp16, self.tflops_fp32),
                 "fp32": (self.tflops_fp32,)}.get(precision, (self.tflops_fp32,))
        return next((v for v in order if v), None)


@dataclass
class Machine:
    os: str = ""
    cpu: str = ""
    cores: int = 0
    ram_total: float = 0.0
    ram_available: float = 0.0
    device: Device = field(default_factory=Device)
    disk_free_bytes: Optional[float] = None
    on_battery: Optional[bool] = None
    backends: Dict[str, Any] = field(default_factory=dict)
    hf_token_present: bool = False
    probes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def describe(self) -> str:
        d = self.device
        gpu = f"{d.name} {d.total_bytes / GB:.0f} GB" if d.kind != "cpu" else "no GPU"
        return (f"{self.os} · {self.cpu or 'unknown CPU'} · {self.ram_total / GB:.0f} GB RAM "
                f"({d.usable_bytes / GB:.1f} GB usable for training) · {gpu}")


def _probe(machine: Machine, name: str, fn) -> Any:
    t0 = time.time()
    try:
        out = fn()
        machine.probes[name] = {"status": "ok", "seconds": round(time.time() - t0, 3)}
        return out
    except Exception as exc:                                 # noqa: BLE001 - a probe failing must never stop the doctor
        machine.probes[name] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300], "seconds": round(time.time() - t0, 3)}
        return None


def _dtype_works(torch, device: str, dtype) -> bool:
    """A real op, not a capability flag: matmul + softmax + backward in that dtype on that device."""
    try:
        a = torch.randn(64, 64, device=device, dtype=dtype, requires_grad=True)
        b = torch.randn(64, 64, device=device, dtype=dtype)
        loss = torch.softmax(a @ b, dim=-1).float().sum()
        loss.backward()
        return bool(torch.isfinite(a.grad.float()).all())
    except Exception:                                        # noqa: BLE001
        return False


def _matmul_tflops(torch, device: str, dtype, seconds: float = 0.6, n: int = 1024, hard_cap: float = 2.0) -> Optional[float]:
    """Sustained matmul rate. Time-bounded even when the dtype is emulated and one multiply takes seconds (bf16 on a CPU without
    native support): a single timed multiply that already exceeds the budget is the answer."""
    try:
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        t0 = time.perf_counter()
        _ = a @ b
        _sync(torch, device)
        first = time.perf_counter() - t0
        if first > seconds or first > hard_cap:
            return 2.0 * n ** 3 / first / 1e12
        iters, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            _ = a @ b
            iters += 1
        _sync(torch, device)
        dt = time.perf_counter() - t0
        return 2.0 * n ** 3 * iters / dt / 1e12 if iters else None
    except Exception:                                        # noqa: BLE001
        return None


def _sync(torch, device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _bandwidth_gbs(torch, device: str, seconds: float = 0.4) -> Optional[float]:
    try:
        x = torch.empty(32 * 1024 * 1024 // 4, device=device, dtype=torch.float32)
        y = torch.empty_like(x)
        y.copy_(x)
        _sync(torch, device)
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            y.copy_(x)
            n += 1
        _sync(torch, device)
        return 2.0 * x.numel() * 4 * n / (time.perf_counter() - t0) / 1e9      # read + write
    except Exception:                                        # noqa: BLE001
        return None


def _catalog_gpu(name: str) -> Optional[Dict[str, Any]]:
    low = name.lower().replace("nvidia", "").replace("geforce", "").strip()
    for g in load_catalog("hardware_catalog").get("nvidia", []):
        key = str(g["name"]).lower().replace("tesla", "").strip()
        if key and (key in low or low in key or g["id"] in low.replace(" ", "")):
            return g
    return None


def doctor(cache_dir: Optional[str] = None, probe: bool = True, env: Optional[Dict[str, str]] = None) -> Machine:
    env = os.environ if env is None else env
    cat = load_catalog("hardware_catalog")
    reserve = float(cat.get("overheads", {}).get("os_reserve_cpu_gb", 3.0)) * GB
    m = Machine(os=f"{platform.system()} {platform.release()}", cpu=platform.processor() or platform.machine(), cores=os.cpu_count() or 0)
    m.hf_token_present = bool(env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN"))

    try:
        import psutil
        vm = psutil.virtual_memory()
        m.ram_total, m.ram_available = float(vm.total), float(vm.available)
        bat = psutil.sensors_battery()
        m.on_battery = (not bat.power_plugged) if bat is not None and bat.power_plugged is not None else None
        m.probes["psutil"] = {"status": "ok"}
    except Exception as exc:                                 # noqa: BLE001
        m.probes["psutil"] = {"status": "error", "error": str(exc)[:200]}
        m.notes.append("psutil unavailable: memory figures are unknown, so the verdict cannot be trusted")

    target = Path(cache_dir) if cache_dir else Path.home()
    probe_dir = target
    while not probe_dir.exists() and probe_dir != probe_dir.parent:
        probe_dir = probe_dir.parent
    try:
        m.disk_free_bytes = float(shutil.disk_usage(probe_dir).free)
    except OSError as exc:
        m.probes["disk"] = {"status": "error", "error": str(exc)[:200]}

    dev = Device(total_bytes=m.ram_total, usable_bytes=max(min(m.ram_total - reserve, m.ram_available or m.ram_total), 0.0) if m.ram_total else 0.0)
    m.backends = _backends()
    try:
        import torch
    except Exception as exc:                                 # noqa: BLE001
        m.probes["torch"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
        m.notes.append("PyTorch is not importable: install it before training (dtype and speed probes skipped)")
        m.device = dev
        return m
    m.backends["torch"] = torch.__version__

    kind = "cpu"
    if torch.cuda.is_available():
        kind = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        kind = "mps"
    elif hasattr(torch, "xpu") and getattr(torch.xpu, "is_available", lambda: False)():
        kind = "xpu"
    dev.kind = kind
    if kind == "cuda":
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        dev.name, dev.total_bytes, dev.usable_bytes = props.name, float(total), float(free)
        works = bool(torch.cuda.is_bf16_supported()) if probe is False else _dtype_works(torch, "cuda", torch.bfloat16)
        dev.bf16 = bool(works and props.major >= 8)          # a T4 (7.5) can emulate bf16 slowly; treat only Ampere and newer as bf16-capable
        entry = _catalog_gpu(props.name)
        if entry:
            dev.tflops_bf16, dev.tflops_fp16, dev.bw_gbs, dev.source = entry.get("tflops_bf16"), entry.get("tflops_fp16"), entry.get("bw_gbs"), "catalog"
    elif kind == "mps":
        dev.name = "Apple GPU (MPS)"
        rec = getattr(getattr(torch, "mps", None), "recommended_max_memory", None)
        frac = float(cat.get("apple", {}).get("usable_fraction_default", 0.67))
        try:
            dev.usable_bytes = float(rec()) if rec else m.ram_total * frac
            dev.source = "measured" if rec else "assumed"
        except Exception:                                    # noqa: BLE001
            dev.usable_bytes = m.ram_total * frac
        dev.bf16 = _dtype_works(torch, "mps", torch.bfloat16) if probe else False
    elif kind == "xpu":
        dev.name = "Intel XPU"
        dev.bf16 = _dtype_works(torch, "xpu", torch.bfloat16) if probe else False
    else:
        dev.name = m.cpu or "cpu"
        dev.bf16 = _probe(m, "bf16_op", lambda: _dtype_works(torch, "cpu", torch.bfloat16)) if probe else False
    dev.fp16 = True if kind == "cuda" else (_dtype_works(torch, kind, torch.float16) if probe and kind != "cpu" else kind == "cpu" and False)

    if probe:
        d = "cpu" if kind in ("cpu",) else kind
        dev.tflops_fp32 = _probe(m, "matmul_fp32", lambda: _matmul_tflops(torch, d, torch.float32))
        bf = _probe(m, "matmul_bf16", lambda: _matmul_tflops(torch, d, torch.bfloat16)) if dev.bf16 else None
        dev.tflops_bf16 = bf if bf else dev.tflops_bf16
        measured_bw = _probe(m, "bandwidth", lambda: _bandwidth_gbs(torch, d))
        dev.bw_gbs = measured_bw or dev.bw_gbs
        if dev.tflops_fp32 or measured_bw:
            dev.source = "measured" if kind == "cpu" or dev.source != "catalog" else "catalog+measured"
    else:
        m.probes["speed"] = {"status": "not_run", "reason": "probe=False"}
    m.device = dev
    if dev.kind == "cpu" and dev.bf16 and dev.tflops_bf16 and dev.tflops_fp32 and dev.tflops_bf16 < 0.5 * dev.tflops_fp32:
        m.notes.append(f"bf16 runs but is {dev.tflops_fp32 / dev.tflops_bf16:.0f}x slower than fp32 on this CPU (no native bf16 matmul): train in fp32.")
    if m.ram_total and m.ram_available and m.ram_available < m.ram_total - reserve - 1 * GB and kind == "cpu":
        m.notes.append(f"Only {m.ram_available / GB:.1f} GB of RAM is free right now (of {m.ram_total / GB:.0f} GB): close other programs before judging a fit.")
    if m.on_battery:
        m.notes.append("On battery: laptop CPUs throttle under sustained load. Plug in before a long run.")
    return m


def _backends() -> Dict[str, Any]:
    import importlib.util as iu
    out: Dict[str, Any] = {}
    for name in ("bitsandbytes", "mlx", "peft", "trl", "flash_attn", "transformers", "kafka", "fastapi"):
        out[name] = iu.find_spec(name) is not None
    return out


# ------------------------------------------------------------------ what-if machines (catalog, not measured)

def machine_from_catalog(hw_id: str, ram_gb: Optional[float] = None) -> Machine:
    """A planning stand-in built from the hardware catalog: ``source`` says ``catalog`` so no verdict pretends it was measured."""
    cat = load_catalog("hardware_catalog")
    for g in cat.get("nvidia", []):
        if g["id"] == hw_id:
            dev = Device("cuda", g["name"], g["mem_gb"] * GB, g["mem_gb"] * GB * 0.97, bool(g.get("bf16")), True, None,
                         g.get("tflops_bf16"), g.get("tflops_fp16"), g.get("bw_gbs"), "catalog")
            return Machine(os="(planned)", cpu="", ram_total=(ram_gb or 32) * GB, ram_available=(ram_gb or 32) * GB, device=dev, notes=["what-if machine from the hardware catalog"])
    for c in cat.get("apple", {}).get("chips", []):
        if c["id"] == hw_id:
            if not ram_gb:
                raise ValueError(f"{hw_id}: pass ram_gb (unified memory size)")
            frac = float(cat["apple"].get("usable_fraction_default", 0.67))
            bw = c["bw_gbs"][0] if isinstance(c["bw_gbs"], list) else c["bw_gbs"]
            dev = Device("mps", f"Apple {hw_id.upper()}", ram_gb * GB, ram_gb * GB * frac, True, True, None, None, None, float(bw), "catalog")
            return Machine(os="macOS (planned)", cpu=f"Apple {hw_id}", ram_total=ram_gb * GB, ram_available=ram_gb * GB, device=dev,
                           notes=[f"usable fraction {frac} is an assumption until torch.mps.recommended_max_memory() is read on the machine"])
    raise KeyError(f"unknown hardware id {hw_id!r}")


def cpu_machine(ram_gb: float, name: str = "CPU laptop") -> Machine:
    reserve = float(load_catalog("hardware_catalog")["overheads"]["os_reserve_cpu_gb"])
    dev = Device("cpu", name, ram_gb * GB, max(ram_gb - reserve, 0) * GB, False, False, None, None, None, None, "assumed")
    return Machine(os="(planned)", cpu=name, ram_total=ram_gb * GB, ram_available=ram_gb * GB, device=dev)


def fix_suggestions(m: Machine, *, installed=None) -> List[Dict[str, str]]:
    """What would make this machine more capable, as exact commands. NOTHING is installed or changed: the commands are for the person to run.
    ``installed`` (a callable name -> bool) exists so tests do not depend on the host's packages."""
    import importlib.util
    have = installed or (lambda n: importlib.util.find_spec(n) is not None)
    out: List[Dict[str, str]] = []
    if not have("psutil"):
        out.append({"issue": "psutil missing: peak memory, swap watch and the probe cannot measure", "command": "python -m pip install psutil"})
    if m.device.kind == "cuda":
        if not have("bitsandbytes"):
            out.append({"issue": "bitsandbytes missing: 4-bit (nf4) loading is unavailable on this GPU", "command": "python -m pip install bitsandbytes"})
        if not m.device.bf16:
            out.append({"issue": "this GPU has no bf16: use fp16 with loss scaling or fp32", "command": "set model.precision: fp16"})
    elif m.device.kind == "mps":
        if not have("mlx"):
            out.append({"issue": "MLX missing: the fast Apple-silicon path is unavailable (PyTorch MPS still works)", "command": "python -m pip install mlx mlx-lm"})
    elif m.device.kind == "cpu":
        out.append({"issue": "no GPU found: training works but is slow; use the Colab recipe or a smaller model", "command": "see docs: colab notebook"})
    if m.disk_free_bytes is not None and m.disk_free_bytes < 10 * GB:
        out.append({"issue": f"only {m.disk_free_bytes / GB:.1f} GB free disk: model downloads and checkpoints may not fit", "command": "free disk space or set HF_HOME to a larger drive"})
    if m.on_battery:
        out.append({"issue": "running on battery: sustained training will throttle and drain it", "command": "plug in before a long run"})
    if not m.hf_token_present:
        out.append({"issue": "no Hugging Face token: gated models (e.g. Llama) cannot be downloaded", "command": "huggingface-cli login   (only if you need a gated model)"})
    return out
