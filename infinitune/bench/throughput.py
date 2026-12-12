"""Training speed and memory: InfiniTune's executor against a plain Hugging Face ``Trainer`` + PEFT LoRA, on the same model, rows and settings.

What is held the same: the model weights, the tokenised rows (the exact ``Encoded`` examples the executor trains on), the LoRA adapter (built by the
executor's own ``_peft_model``), micro-batch size, gradient accumulation, learning rate, warm-up, clip norm 1.0, no weight decay, precision and the number of
optimiser steps. What is different on purpose is the training loop: the executor has its own loop, response-only logits (the output layer is computed only on
the positions that carry a label) and per-step run-store logging; the baseline is ``Trainer`` with the model's standard loss.

How to read it: tokens/s counts real (non-padding) tokens in both, over the training loop only (model loading excluded). Peak GPU memory is
``torch.cuda.max_memory_allocated`` since the model was loaded. Each system runs ``rounds`` times, alternating, and the median is reported. This is a
comparison of two training loops on one GPU type for one model size; it says nothing about other models, larger batches or multi-GPU runs. The loss at
the end is shown only to check both systems learn about the same amount; the two use different loss reductions and schedulers' last-step values, so
they are not expected to match exactly.
"""
from __future__ import annotations

import gc
import hashlib
import json
import statistics
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from infinitune.bench import tasks as T
from infinitune.bench.env import gpu_name
from infinitune.bench.presets import build_config, get_preset
from infinitune.provenance import Provenance

THROUGHPUT_RESULT_VERSION = 2                # 2: a third system, the executor with autocast on
# "infinitune" = executor with autocast off; "infinitune_autocast" = autocast on, which is the executor's default since 2026-12-12. Names kept so results compare across runs.
SYSTEMS = ("infinitune", "infinitune_autocast", "hf_trainer")
DEFAULT_PRESETS = ("e2e-gpt2-medium", "gsm8k-qwen0.5b")
STEPS = 60


def _say(msg: str) -> None:
    print(f"[throughput {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cleanup() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                               # noqa: BLE001 - cleanup only
        pass


def run_infinitune(cfg: Dict[str, Any], records: List[Dict[str, Any]], root: Path, tokenizer=None, model=None, autocast: bool = False) -> Dict[str, Any]:
    """Train with the executor and return its own measurements."""
    from infinitune.store import RunStore
    from infinitune.train.executor import execute_run
    store = RunStore(root)
    try:
        rid = store.create_run(cfg, name="throughput")
        for st in ("validating", "fit_check", "queued"):
            store.transition(rid, st)
        s = execute_run(store, rid, records=records, tokenizer=tokenizer, model=model, max_dev_gen=0, autocast=autocast)
        if s.get("status") != "ok":
            raise RuntimeError(f"executor run failed: {s.get('reason')}")
        return {"system": "infinitune_autocast" if autocast else "infinitune", "autocast": s.get("autocast"), "steps": s["steps"], "train_seconds": s["train_seconds"], "tokens_per_second": s["tokens_per_second"], "peak_gpu_gb": s.get("peak_gpu_gb"),
                "first_loss": s.get("first_loss"), "last_loss": s.get("mean_last10_loss"), "step_seconds_median": s.get("step_seconds_median"),
                "tokens": round(s["tokens_per_second"] * s["train_seconds"]), "loss_path": s.get("loss_path")}
    finally:
        store.close()


def run_hf_trainer(cfg: Dict[str, Any], records: List[Dict[str, Any]], tokenizer=None, model=None) -> Dict[str, Any]:
    """Train the same encoded rows with ``transformers.Trainer`` on the same adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from infinitune.data.templates import TemplateEngine
    from infinitune.train.executor import _device, _dtype, _peft_model, make_run_splits, canonical_of
    from infinitune.train.objectives import get_objective

    tr, obj_cfg, mdl = cfg["training"], cfg["objective"], cfg["model"]
    device = _device(mdl.get("device"))
    dtype, precision = _dtype(mdl["precision"], device)
    torch.manual_seed(cfg["splits"]["seed"])
    tok = tokenizer or AutoTokenizer.from_pretrained(mdl["name"], revision=mdl.get("revision"))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    canonical = canonical_of(records)
    _, sp = make_run_splits(cfg, records, canonical)
    obj = get_objective(obj_cfg["type"], response_only=obj_cfg["response_only_logits"])
    obj.pad_id = tok.pad_token_id
    if obj_cfg["type"] == "classification":
        obj.prompt_template, obj.response_template = cfg["preprocessing"]["prompt_template"], cfg["preprocessing"]["response_template"]
    engine = TemplateEngine(tok, max_seq_length=mdl["max_seq_length"], label_masking=obj_cfg["label_masking"], truncation_side=obj_cfg["truncation_side"])
    enc = [obj.encode(engine, records[i]) for i in sp.indices("train")]
    base = (model if model is not None else AutoModelForCausalLM.from_pretrained(mdl["name"], revision=mdl.get("revision"), torch_dtype=dtype)).to(device)
    if tr.get("gradient_checkpointing"):
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    net = _peft_model(base, cfg)
    if dtype != torch.float32:
        for p in net.parameters():
            if p.requires_grad:
                p.data = p.data.float()                             # adapter in fp32, as the executor does
    tokens = [0]

    def collate(items):
        b = obj.collate(items)
        tokens[0] += int(b["attention_mask"].sum())
        return b
    sch = tr["lr_scheduler"]
    args = TrainingArguments(output_dir=str(Path(cfg.get("_scratch", ".")) / "hf_trainer_out"), per_device_train_batch_size=tr["batch_size"],
                             gradient_accumulation_steps=tr["gradient_accumulation_steps"], max_steps=tr["max_steps"], learning_rate=tr["learning_rate"],
                             warmup_steps=sch["warmup_steps"], lr_scheduler_type="linear" if sch["type"] == "linear" else "cosine", weight_decay=0.0, max_grad_norm=1.0,
                             logging_steps=max(1, tr["max_steps"] // 10), save_strategy="no", report_to="none", remove_unused_columns=False, dataloader_num_workers=0,
                             fp16=(device == "cuda" and precision == "fp16"), bf16=(device == "cuda" and precision == "bf16"), use_cpu=(device == "cpu"),
                             seed=cfg["splits"]["seed"], disable_tqdm=True)
    trainer = Trainer(model=net, args=args, train_dataset=enc, data_collator=collate)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    trainer.train()
    if device == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    out = {"system": "hf_trainer", "steps": trainer.state.global_step, "train_seconds": secs, "tokens": tokens[0], "tokens_per_second": tokens[0] / max(secs, 1e-9),
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device == "cuda" else None, "first_loss": losses[0] if losses else None,
           "last_loss": statistics.mean(losses[-3:]) if losses else None, "step_seconds_median": None}
    del trainer, net, base
    return out


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Median over rounds per system, and the ratio of the executor to the baseline. Nothing here is filled in when a system has no rows."""
    by: Dict[str, Dict[str, Any]] = {}
    for sysname in SYSTEMS:
        rs = [r for r in rows if r["system"] == sysname]
        if not rs:
            continue
        med = lambda k: (statistics.median([r[k] for r in rs if r.get(k) is not None]) if any(r.get(k) is not None for r in rs) else None)       # noqa: E731
        by[sysname] = {"rounds": len(rs), "tokens_per_second": med("tokens_per_second"), "train_seconds": med("train_seconds"), "peak_gpu_gb": med("peak_gpu_gb"),
                       "first_loss": med("first_loss"), "last_loss": med("last_loss"),
                       "tokens_per_second_range": [min(r["tokens_per_second"] for r in rs), max(r["tokens_per_second"] for r in rs)]}
    out: Dict[str, Any] = {"systems": by}
    a, b = by.get("infinitune"), by.get("hf_trainer")
    if a and b:
        out["speed_ratio_infinitune_over_hf"] = a["tokens_per_second"] / b["tokens_per_second"] if b["tokens_per_second"] else None
        out["peak_gpu_ratio_infinitune_over_hf"] = (a["peak_gpu_gb"] / b["peak_gpu_gb"]) if a.get("peak_gpu_gb") and b.get("peak_gpu_gb") else None
    c = by.get("infinitune_autocast")
    if c and b:
        out["speed_ratio_autocast_over_hf"] = c["tokens_per_second"] / b["tokens_per_second"] if b["tokens_per_second"] else None
        out["peak_gpu_ratio_autocast_over_hf"] = (c["peak_gpu_gb"] / b["peak_gpu_gb"]) if c.get("peak_gpu_gb") and b.get("peak_gpu_gb") else None
    return out


def run_throughput(root: Path, *, presets=DEFAULT_PRESETS, steps: int = STEPS, rounds: int = 2, seed: int = T.SEED, device: Optional[str] = None, precision: Optional[str] = None,
                   quick: bool = False, loaders: Optional[Dict[str, Callable]] = None, tokenizer=None, model_factory: Optional[Callable[[], Any]] = None, name: Optional[str] = None) -> Dict[str, Any]:
    from infinitune.bench.env import capture_environment
    from infinitune.config import resolve
    from infinitune.train.executor import _device
    if quick:
        steps, rounds = min(steps, 8), 1
    dev = _device(device)
    name = name or "throughput" + ("_quick" if quick else "")
    out_dir = Path(root) / "bench" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res: Dict[str, Any] = {"status": "error", "kind": "throughput", "throughput_result_version": THROUGHPUT_RESULT_VERSION, "name": name, "quick": quick, "seed": seed, "device": dev,
                           "environment": capture_environment(), "config": {"steps": steps, "rounds": rounds, "presets": list(presets)}, "cases": []}
    res["provenance"] = Provenance.capture(seed=seed, config_hash=hashlib.sha256(json.dumps(res["config"], sort_keys=True).encode()).hexdigest()).to_dict()
    ok = True
    for pid in presets:
        case: Dict[str, Any] = {"preset": pid, "rounds": []}
        res["cases"].append(case)
        try:
            p = replace(get_preset(pid), max_steps=steps, few_shot_k=0, train_rows=None)
            records, _ = T.load_task(p, seed, loaders)
            raw = build_config(p, device=dev if device else None, precision=precision, seed=seed, save_every=10 ** 9)
            raw["training"]["save_checkpoints"] = {"enabled": False, "save_every_steps": 10 ** 9, "save_final": False}
            raw["evaluation"] = {"eval_interval": 10 ** 9}
            cfg = resolve(raw=raw).data
            case.update({"model": p.model, "rows": len(records), "batch_size": p.batch_size, "grad_accum": p.grad_accum, "max_seq_length": p.max_seq_length, "precision": cfg["model"]["precision"],
                         "gradient_checkpointing": p.gradient_checkpointing, "train_rows_sha": T.rows_fingerprint(records), "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()})
            for rnd in range(rounds):
                for system in (SYSTEMS if rnd % 2 == 0 else SYSTEMS[::-1]):             # reverse the order every other round, so no system always runs first/warm
                    _say(f"{pid} round {rnd + 1}/{rounds}: {system} ({steps} steps on {dev})")
                    scratch = out_dir / "scratch" / f"{pid}_{system}_{rnd}"
                    scratch.mkdir(parents=True, exist_ok=True)
                    mdl = model_factory() if model_factory else None
                    c = dict(cfg, _scratch=str(scratch))
                    r = run_hf_trainer(c, records, tokenizer=tokenizer, model=mdl) if system == "hf_trainer" else run_infinitune(cfg, records, scratch, tokenizer=tokenizer, model=mdl, autocast=system == "infinitune_autocast")
                    r["round"] = rnd + 1
                    case["rounds"].append(r)
                    _cleanup()
                    _say(f"{system}: {r['tokens_per_second']:.0f} tok/s, peak GPU {r.get('peak_gpu_gb')} GB, loss {r.get('first_loss')} -> {r.get('last_loss')}")
            case["summary"] = summarise(case["rounds"])
        except Exception as exc:                                    # noqa: BLE001 - one preset failing is recorded; the others still run
            import traceback
            ok = False
            case["error"] = f"{type(exc).__name__}: {exc}"
            case["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
            print(case["traceback"], file=sys.stderr, flush=True)
            _cleanup()
    import shutil
    shutil.rmtree(out_dir / "scratch", ignore_errors=True)
    res["status"] = "ok" if ok else "error"
    res["wall_seconds"] = round(time.time() - t0, 1)
    (out_dir / "throughput_result.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(res), encoding="utf-8")
    return res


def render_report(res: Dict[str, Any]) -> str:
    env = res.get("environment") or {}
    L = [f"# Training speed and memory: InfiniTune executor vs plain HF Trainer + PEFT ({res['status']})", "",
         f"{res['config']['steps']} optimiser steps, {res['config']['rounds']} alternating round(s), median reported. Hardware: {gpu_name(env) or 'CPU'}. "
         "Same weights, same tokenised rows, same LoRA adapter, same batch size, accumulation, learning rate and precision; only the training loop differs.", "",
         "| preset | model | batch x accum | system | tokens/s (median, range) | peak GPU GB | loss first -> last |", "|---|---|---|---|---|---|---|"]
    f = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"          # noqa: E731
    for c in res["cases"]:
        if c.get("error"):
            L.append(f"| {c['preset']} | | | FAILED | {c['error'][:80]} | | |")
            continue
        for sysname, s in (c.get("summary") or {}).get("systems", {}).items():
            rg = s["tokens_per_second_range"]
            L.append(f"| {c['preset']} | {c['model']} | {c['batch_size']} x {c['grad_accum']} | {sysname} | {f(s['tokens_per_second'], 0)} ({f(rg[0], 0)}-{f(rg[1], 0)}) | {f(s['peak_gpu_gb'], 2)} | {f(s['first_loss'], 3)} -> {f(s['last_loss'], 3)} |")
        sm = c.get("summary") or {}
        if sm.get("speed_ratio_infinitune_over_hf") is not None:
            L.append(f"| {c['preset']} | | | **ratio** | {f(sm['speed_ratio_infinitune_over_hf'], 2)}x speed | {f(sm.get('peak_gpu_ratio_infinitune_over_hf'), 2)}x memory | |")
        if sm.get("speed_ratio_autocast_over_hf") is not None:
            L.append(f"| {c['preset']} | | | **ratio, autocast** | {f(sm['speed_ratio_autocast_over_hf'], 2)}x speed | {f(sm.get('peak_gpu_ratio_autocast_over_hf'), 2)}x memory | |")
    L += ["", "A ratio above 1 on speed means the executor processed more tokens per second; below 1 on memory means it used less. Values within the round-to-round range are not a difference. `infinitune` is the executor with autocast off; `infinitune_autocast` is autocast on, the default since 2026-12-12. The loss columns are not the same statistic across systems (the executor reports its first step and last 10; the Trainer reports averages over logging windows).", ""]
    return "\n".join(L)
