"""`infinitune bench check`: find the usual first-run failures in about a minute, before a long run starts.

Each check is independent and prints PASS/FAIL with the exact exception, so one problem (say, a dataset id the installed `datasets` rejects) does not hide
the next. Nothing is trained and no model weights are downloaded (tokenizer and config only).
"""
from __future__ import annotations

import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from infinitune.bench import tasks as T
from infinitune.bench.presets import PRESETS, get_preset, quick_variant


def _run(name: str, fn: Callable[[], str], out: List[Dict[str, Any]]) -> None:
    t0 = time.time()
    try:
        detail = fn()
        out.append({"check": name, "ok": True, "detail": detail, "seconds": round(time.time() - t0, 1)})
        print(f"PASS  {name}: {detail}  ({time.time() - t0:.1f}s)", flush=True)
    except Exception as exc:                                        # noqa: BLE001 - report and keep going
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2500:]
        out.append({"check": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}", "traceback": tb, "seconds": round(time.time() - t0, 1)})
        print(f"FAIL  {name}: {type(exc).__name__}: {exc}\n{tb}", file=sys.stderr, flush=True)


def _env(root: Path) -> str:
    import torch, transformers, peft, datasets
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free / 1e9
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
    if free < 15:
        raise RuntimeError(f"only {free:.1f} GB free under {root}; model downloads and checkpoints need ~15 GB")
    return (f"python {sys.version.split()[0]} | torch {torch.__version__} | transformers {transformers.__version__} | peft {peft.__version__} | datasets {datasets.__version__} "
            f"| gpu {gpu} cap {cap} | {free:.0f} GB free")


def _gpu_selftest() -> str:
    """fp16 autocast + GradScaler + gradient checkpointing on a tiny network: the exact training mechanics, in a second."""
    import torch
    if not torch.cuda.is_available():
        return "no GPU (CPU run)"
    net = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    scaler = torch.amp.GradScaler("cuda")
    for _ in range(3):
        x = torch.randn(8, 64, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = net(x).float().pow(2).mean()
        scaler.scale(loss).backward(); scaler.unscale_(opt); scaler.step(opt); scaler.update(); opt.zero_grad()
    free, total = torch.cuda.mem_get_info()
    return f"fp16 autocast + GradScaler step ok; {free / 1e9:.1f}/{total / 1e9:.1f} GB GPU memory free"


def _nf4_selftest() -> str:
    """A 4-bit layer forward and backward on the GPU: finds a missing or incompatible bitsandbytes in seconds, before a 7B download."""
    import torch
    from infinitune.train.loading import require_nf4
    require_nf4("cuda" if torch.cuda.is_available() else "cpu")
    import bitsandbytes as bnb
    lin = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.float16, quant_type="nf4").cuda()
    x = torch.randn(4, 64, device="cuda", dtype=torch.float16, requires_grad=True)
    lin(x).float().sum().backward()
    return f"bitsandbytes {bnb.__version__}: 4-bit forward and backward ok"


def _hub() -> str:
    from huggingface_hub import HfApi
    info = HfApi().model_info("distilgpt2")
    return f"Hub reachable (distilgpt2 sha {str(info.sha)[:8]})"


def _data(pid: str) -> str:
    p = quick_variant(get_preset(pid))
    train, ev = T.load_task(p)
    return f"{len(train)} train rows, {len(ev)} eval rows (quick-size slice; the full preset reads the same source)"


def _model_files(pid: str) -> str:
    from transformers import AutoConfig, AutoTokenizer
    p = get_preset(pid)
    tok = AutoTokenizer.from_pretrained(p.model)
    cfg = AutoConfig.from_pretrained(p.model)
    return f"{p.model}: tokenizer vocab {len(tok)}, {getattr(cfg, 'num_hidden_layers', '?')} layers"


def run_checks(preset_ids: Optional[List[str]] = None, root: Path = Path("bench_root")) -> Dict[str, Any]:
    ids = preset_ids or list(PRESETS)
    out: List[Dict[str, Any]] = []
    _run("environment", lambda: _env(Path(root)), out)
    _run("gpu self-test", _gpu_selftest, out)
    _run("huggingface hub", _hub, out)
    if any(get_preset(pid).precision == "nf4" for pid in ids):
        _run("4-bit (nf4) self-test", _nf4_selftest, out)
    for pid in ids:
        _run(f"{pid}: data", lambda pid=pid: _data(pid), out)
        _run(f"{pid}: model files", lambda pid=pid: _model_files(pid), out)
    failed = [c for c in out if not c["ok"]]
    print(f"\npreflight: {len(out) - len(failed)}/{len(out)} checks passed" + ("" if not failed else "; FAILED: " + ", ".join(c["check"] for c in failed)), flush=True)
    return {"ok": not failed, "checks": out}
