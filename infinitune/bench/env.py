"""Everything about the machine and software that could change a result, captured once per run and saved with it. Never raises."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import os
import platform
import subprocess
import sys
from typing import Optional, Any, Dict

_PACKAGES = ("torch", "transformers", "peft", "datasets", "accelerate", "huggingface_hub", "tokenizers", "safetensors", "numpy", "sacrebleu", "bitsandbytes",
             "vllm", "pydantic", "typer", "scipy", "pandas")


def _nvidia_smi() -> Dict[str, Any]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            name, drv, mem, clk, pw = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
            return {"name": name, "driver": drv, "memory_total_mib": mem, "max_sm_clock_mhz": clk, "power_limit_w": pw}
    except Exception:                                               # noqa: BLE001 - no GPU, or no nvidia-smi
        pass
    return {}


def capture_environment(include_freeze: bool = True) -> Dict[str, Any]:
    env: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
                           "colab": bool(os.environ.get("COLAB_GPU") is not None or "google.colab" in sys.modules), "colab_gpu_env": os.environ.get("COLAB_GPU")}
    try:
        import psutil
        env["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:                                               # noqa: BLE001
        pass
    pk = {}
    for name in _PACKAGES:
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    env["packages"] = pk
    try:
        import torch
        g: Dict[str, Any] = {"cuda_available": bool(torch.cuda.is_available()), "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
        if torch.cuda.is_available():
            pr = torch.cuda.get_device_properties(0)
            g.update({"name": pr.name, "compute_capability": f"{pr.major}.{pr.minor}", "total_memory_gb": round(pr.total_memory / 1e9, 2), "multi_processor_count": pr.multi_processor_count,
                      "device_count": torch.cuda.device_count(), "native_bf16": bool(pr.major >= 8), **{"smi_" + k: v for k, v in _nvidia_smi().items()}})
        env["gpu"] = g
        env["torch_flags"] = {"tf32_matmul": bool(getattr(torch.backends.cuda.matmul, "allow_tf32", False)), "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled())}
    except Exception as exc:                                        # noqa: BLE001
        env["gpu"] = {"error": f"{type(exc).__name__}: {exc}"}
    if include_freeze:
        try:
            freeze = sorted(f"{d.metadata['Name']}=={d.version}" for d in md.distributions() if d.metadata and d.metadata.get("Name"))
            env["pip_freeze_sha256"] = hashlib.sha256("\n".join(freeze).encode()).hexdigest()
            env["pip_freeze"] = freeze
        except Exception:                                           # noqa: BLE001
            pass
    return env


def gpu_name(env: Optional[Dict[str, Any]]) -> Optional[str]:
    """The GPU's name from a captured environment, or None on a CPU-only machine."""
    return ((env or {}).get("gpu") or {}).get("name")


def short_environment(env: Dict[str, Any]) -> Dict[str, Any]:
    """The few fields worth a column in the ledger."""
    g, p = env.get("gpu") or {}, env.get("packages") or {}
    return {"colab": env.get("colab"), "gpu": g.get("name"), "compute_capability": g.get("compute_capability"), "driver": g.get("smi_driver"), "cuda": g.get("torch_cuda"),
            "torch": p.get("torch"), "transformers": p.get("transformers"), "peft": p.get("peft"), "datasets": p.get("datasets"), "python": env.get("python"),
            "ram_gb": env.get("ram_gb"), "pip_freeze_sha256": (env.get("pip_freeze_sha256") or "")[:16]}
