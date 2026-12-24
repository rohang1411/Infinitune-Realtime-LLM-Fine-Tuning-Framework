"""Run executor: takes a registered run (config in the run directory) and trains it for real.

Pipeline: read rows -> detect -> normalize (DLQ stops above the bad-row rate) -> hash-ranked splits -> tokenizer/model ->
LoRA -> shared template engine -> objective -> AdamW loop with accumulation, auto micro-batch on OOM, checkpoints, dev loss,
stop requests, swap watch -> summary with provenance. Every number written comes from this process: step times, losses and
peak resident memory are measured, never estimated.

Supported here: objectives sft, cpt, classification, dpo, orpo, kto; precision fp32/bf16/fp16 on cpu/cuda/mps; resume from a
checkpoint (adapter + optimizer + scheduler + RNG + data order). NOT supported (the run fails with a message, it is never
silently downgraded): nf4/int8 training, multi-process or multi-GPU.
"""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from infinitune.provenance import Provenance, STATUS_ERROR, STATUS_OK
from infinitune.store.runs import RunStore

SUPPORTED_OBJECTIVES = ("sft", "cpt", "classification", "dpo", "orpo", "kto")
PAIR_OBJECTIVES = ("dpo", "orpo")
SUPPORTED_PRECISION = ("fp32", "bf16", "fp16", "auto")


class RunFailed(RuntimeError):
    """A run cannot proceed; the message says why and what to change."""


# Largest adapter weight a run may end with. Measured on a tiny GPT-2 classification run (tests/test_divergence.py): healthy runs ended at
# 0.19 (lr 3e-3) and 0.51 (lr 3e-2); diverged runs whose loss stayed finite and flat ended at 66 (lr 3) and 6,800 (lr 300). 1e3 leaves a
# wide margin above healthy runs and catches the run that motivated it; it will not catch every mildly diverged run (lr 3 above).
ADAPTER_WEIGHT_LIMIT = 1e3


def _device(pref: Optional[str]) -> str:
    import torch
    if pref and pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _dtype(precision: str, device: str):
    import torch
    if precision == "auto":
        # torch reports bf16 as "supported" on a T4 because it can emulate it (slowly); native bf16 needs compute capability 8.0+ (Ampere and newer)
        native_bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
        precision = "bf16" if native_bf16 else ("fp16" if device in ("cuda", "mps") else "fp32")
    if precision == "int8":
        raise RunFailed("precision 'int8' is not supported by this executor; use fp32, bf16, fp16 or nf4 (4-bit QLoRA, CUDA only)")
    if precision == "nf4":                                          # the weights are 4-bit; this is the dtype everything else computes in
        native_bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
        return (torch.bfloat16 if native_bf16 else torch.float16), "nf4"
    return {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision], precision


def _rss_gb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e9
    except Exception:                                               # noqa: BLE001 - psutil is optional; the metric is then absent, not zero
        return float("nan")


def load_records(cfg: Dict[str, Any]):
    """Rows -> canonical records, with the DLQ stop rule. Returns (records, detection, label_map, report)."""
    from infinitune.data.detect import detect_format
    from infinitune.data.dlq import DeadLetterQueue
    from infinitune.data.normalize import LabelMap, Normalizer, normalize_rows
    from infinitune.data.sources import read_rows
    ds, rate = cfg["dataset"], cfg["splits"]["max_bad_row_rate"]
    dlq_read, dlq_norm = DeadLetterQueue(), DeadLetterQueue()
    rows = list(read_rows(ds["name"], dlq=dlq_read, hf_config=ds.get("config_name"), hf_split=ds.get("split")))
    dlq_read.check(rate)
    det = detect_format(rows, expect=None)
    if det.status not in ("ok", "confirmed"):
        raise RunFailed(f"data format is {det.status!r}; resolve it in the data inspector first ({det.to_dict().get('questions') or det.to_dict().get('reason') or 'no detail'})")
    lm = None
    if det.canonical == "classification":
        col = det.columns.get("label")
        raw = [r.get(col) for r in rows if isinstance(r, dict)]
        lm = LabelMap.from_user(ds["label_map"]) if ds.get("label_map") else LabelMap.from_values(raw)
    records = list(normalize_rows(rows, Normalizer(det, label_map=lm), dlq_norm))
    dlq_norm.check(rate)
    if not records:
        raise RunFailed("no row survived normalization")
    return records, det, lm, {"read": dlq_read.report(), "normalize": dlq_norm.report()}


def canonical_of(records) -> str:
    """Canonical data kind of already-normalized records (the same rule load_records applies through the detector)."""
    r0 = records[0]
    return ("preference" if "chosen" in r0 else "unpaired_preference" if ("label" in r0 and "prompt" in r0) else "classification" if "label" in r0
            else "conversational" if "messages" in r0 else "prompt_completion" if "prompt" in r0 else "language_modeling")


def make_run_splits(cfg: Dict[str, Any], records, canonical: str):
    """The split a run trains on. One definition so that scoring a finished run reproduces exactly the dev rows the run saw."""
    from infinitune.data.sources import content_hash
    from infinitune.data.splits import make_splits
    hashes = [content_hash(r) for r in records]
    labels = [r.get("label") for r in records] if canonical == "classification" else None
    sp = make_splits(hashes, seed=cfg["splits"]["seed"], labels=labels, dev_frac=cfg["splits"]["dev_frac"], test_frac=cfg["splits"]["test_frac"],
                     min_eval=min(cfg["splits"]["min_eval"], max(1, len(records) // 10)), max_eval=cfg["splits"]["max_eval"])
    return hashes, sp


def _lr_lambda(step: int, total: int, warmup: int, min_ratio: float, kind: str) -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    if kind == "constant":
        return 1.0
    p = (step - warmup) / max(1, total - warmup)
    if kind == "linear":
        return max(min_ratio, 1.0 - p * (1.0 - min_ratio))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def _peft_model(model, cfg: Dict[str, Any]):
    from peft import LoraConfig, get_peft_model
    lo = cfg["lora"]
    targets = lo["target_modules"]
    kw: Dict[str, Any] = {}
    if getattr(model.config, "model_type", "") in ("gpt2",):
        kw["fan_in_fan_out"] = True                                               # GPT-2 uses Conv1D (weights stored transposed), which "all-linear" skips
        if targets == "all-linear":
            targets = ["c_attn", "c_proj", "c_fc"]
    lc = LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], bias=lo["bias"], target_modules=targets, task_type="CAUSAL_LM", **kw)
    return get_peft_model(model, lc)


def execute_run(store: RunStore, run_id: str, *, tokenizer=None, model=None, records=None, max_dev_gen: int = 200, resume: bool = False,
                stop_at_step: Optional[int] = None, autocast: Optional[bool] = None) -> Dict[str, Any]:
    """Run to completion. Transitions the run queued -> running -> finishing -> completed, or -> failed/stopped. Returns the summary.

    ``resume`` continues from the newest checkpoint that has trainer state. ``stop_at_step`` stops (and checkpoints) after that optimizer step."""
    import torch
    t_start = time.time()
    d = store.path(run_id)
    cfg = yaml.safe_load((d / "config.resolved.yaml").read_text(encoding="utf-8"))
    try:
        if store.get(run_id)["state"] != "queued":
            raise RunFailed(f"run is {store.get(run_id)['state']!r}, not queued")
        store.transition(run_id, "running")
        summary = _train(store, run_id, cfg, d, tokenizer, model, records, max_dev_gen, t_start, resume, stop_at_step, autocast)
        return summary
    except _Stopped:
        store.transition(run_id, "stopped", "stop requested")
        return {"status": "not_run", "reason": "stopped by request"}
    except BaseException as exc:                                    # noqa: BLE001 - the run is marked failed with the reason, then the error is reported
        reason = f"{type(exc).__name__}: {exc}"[:500]
        try:
            store.write_run_summary(run_id, {"status": STATUS_ERROR, "reason": reason})
            if store.get(run_id)["state"] in ("queued", "running", "finishing"):
                store.transition(run_id, "failed", reason)
        except Exception:                                           # noqa: BLE001 - never mask the original error
            pass
        if isinstance(exc, (RunFailed, KeyboardInterrupt)):
            return {"status": STATUS_ERROR, "reason": reason}
        raise


class _Stopped(Exception):
    pass


def _latest_checkpoint(d: Path) -> Optional[Path]:
    cands = sorted(p for p in (d / "checkpoints").glob("step_*") if (p / "trainer_state.pt").is_file())
    return cands[-1] if cands else None


def _load_checkpoint(d: Path) -> Optional[tuple]:
    """(folder, adapter weights, trainer state) of the newest checkpoint that can actually be read. A checkpoint cut off by a kill or a full disk is set aside, not fatal."""
    import torch
    from safetensors.torch import load_file
    while True:
        ck = _latest_checkpoint(d)
        if ck is None:
            return None
        try:
            return ck, load_file(str(ck / "adapter_model.safetensors")), torch.load(str(ck / "trainer_state.pt"), map_location="cpu", weights_only=False)
        except Exception as exc:                                    # noqa: BLE001 - any unreadable file means: use the one before it
            print(f"[train] checkpoint {ck.name} cannot be read ({type(exc).__name__}); using the one before it", flush=True)
            bad = ck.with_name("damaged_" + ck.name)
            shutil.rmtree(bad, ignore_errors=True)
            ck.rename(bad)


def _checkpoint_every_s() -> Optional[float]:
    """INFINITUNE_CHECKPOINT_EVERY_S: also checkpoint after this many seconds without one. An environment variable and not a config field, because it changes how much
    a killed run loses and nothing about the result."""
    try:
        v = float(os.environ.get("INFINITUNE_CHECKPOINT_EVERY_S", "0"))
    except ValueError:
        return None
    return v if v > 0 else None


def _train(store, run_id, cfg, d: Path, tokenizer, model, records, max_dev_gen, t_start, resume=False, stop_at_step=None, autocast=None) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infinitune.data.sources import content_hash
    from infinitune.data.splits import make_splits
    from infinitune.data.templates import TemplateEngine, _render_jinja
    from infinitune.train.objectives import get_objective
    from infinitune.train.runtime import SwapWatch, SleepInhibitor, is_oom, OutOfMemoryAtMinimum

    tr, obj_cfg, mdl = cfg["training"], cfg["objective"], cfg["model"]
    if obj_cfg["type"] not in SUPPORTED_OBJECTIVES:
        raise RunFailed(f"objective {obj_cfg['type']!r} is not supported by this executor (supported: {', '.join(SUPPORTED_OBJECTIVES)})")
    device = _device(mdl.get("device"))
    dtype, precision = _dtype(mdl["precision"], device)
    torch.manual_seed(cfg["splits"]["seed"])

    det = lm = report = None
    if records is None:
        records, det, lm, report = load_records(cfg)
        canonical = det.canonical
    else:
        canonical = canonical_of(records)
    obj = get_objective(obj_cfg["type"], response_only=obj_cfg["response_only_logits"])
    if canonical not in obj.canonical:
        raise RunFailed(f"objective {obj_cfg['type']!r} needs {'/'.join(obj.canonical)} data but the data is {canonical!r}")
    store.emit(run_id, "data", {"canonical": canonical, "rows": len(records), "dlq": report})

    hashes, sp = make_run_splits(cfg, records, canonical)
    train_idx, dev_idx = sp.indices("train"), sp.indices("dev")
    if not train_idx:
        raise RunFailed(f"no training rows after splitting: {len(set(hashes))} distinct rows out of {len(records)} (identical rows always share a split); add more varied data")
    store.emit(run_id, "splits", sp.to_dict())

    tok = tokenizer or AutoTokenizer.from_pretrained(mdl["name"], revision=mdl.get("revision"))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    obj.pad_id = tok.pad_token_id
    engine = TemplateEngine(tok, max_seq_length=mdl["max_seq_length"], label_masking=obj_cfg["label_masking"], truncation_side=obj_cfg["truncation_side"])
    if obj_cfg["type"] == "classification":
        obj.prompt_template, obj.response_template = cfg["preprocessing"]["prompt_template"], cfg["preprocessing"]["response_template"]
    if precision == "nf4":
        from infinitune.train.loading import require_nf4
        require_nf4(device)                                         # fail with a clear reason before touching any weights, also when a model object was passed in
    if model is not None:
        base = model.to(device)
    else:
        from infinitune.train.loading import load_base
        base = load_base(mdl["name"], mdl.get("revision"), dtype, precision, device)         # nf4: quantised while loading, already on the GPU
    if precision == "nf4":
        from peft import prepare_model_for_kbit_training
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=bool(tr.get("gradient_checkpointing")),
                                               gradient_checkpointing_kwargs={"use_reentrant": False})   # fp32 norms, input grads, checkpointing: the QLoRA recipe
    elif tr.get("gradient_checkpointing"):
        base.config.use_cache = False                               # incompatible with checkpointing, and useless in training
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()                           # the frozen embedding output must carry grad for LoRA layers to train
    net = _peft_model(base, cfg)
    net.train()
    trainable = [p for p in net.parameters() if p.requires_grad]
    n_train_params = sum(p.numel() for p in trainable)
    if dtype != torch.float32:
        for p in trainable:
            p.data = p.data.float()                                 # adapter weights in fp32 even when the base is bf16/fp16

    pairs = obj_cfg["type"] in PAIR_OBJECTIVES
    encode = obj.encode_pair if pairs else obj.encode
    collate = obj.collate_pairs if pairs else obj.collate
    enc_train = [encode(engine, records[i]) for i in train_idx]
    enc_dev = [encode(engine, records[i]) for i in dev_idx]

    def to_dev(b):
        return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
    store.emit(run_id, "model", {"trainable_params": n_train_params, "device": device, "precision": precision, "base_params": sum(p.numel() for p in base.parameters())})

    opt = torch.optim.AdamW(trainable, lr=tr["learning_rate"], weight_decay=0.0)
    sch = tr["lr_scheduler"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_lambda(s, tr["max_steps"], sch["warmup_steps"], sch["min_lr_ratio"], sch["type"]))
    mb, ga = tr["batch_size"], tr["gradient_accumulation_steps"]
    gen = torch.Generator().manual_seed(cfg["splits"]["seed"])
    order: List[int] = []
    swap = SwapWatch()
    dev_loss_start: Optional[float] = None
    peak_rss, step_times, losses, tokens_seen = _rss_gb(), [], [], 0
    first_loss: List[Optional[float]] = [None]
    step = 0
    save_every, ckpt_on = tr["save_checkpoints"]["save_every_steps"], tr["save_checkpoints"]["enabled"]
    eval_every = cfg["evaluation"]["eval_interval"]

    def dev_loss() -> Optional[float]:
        if not enc_dev:
            return None
        net.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(enc_dev), max(1, mb)):
                b = to_dev(collate(enc_dev[i:i + mb]))
                tot += float(obj.loss(net, b)) * len(enc_dev[i:i + mb]); n += len(enc_dev[i:i + mb])
        net.train()
        return tot / n

    every_s, last_save, timed = _checkpoint_every_s(), [time.time()], []
    prior_train_s, t_train = 0.0, time.perf_counter()               # training time of the earlier segments of a resumed run

    def save(name: str) -> None:
        out = d / "checkpoints" / name
        part = d / "checkpoints" / f".{name}.part"                  # written under another name and renamed: a killed save never looks like a checkpoint
        shutil.rmtree(part, ignore_errors=True)
        net.save_pretrained(str(part))
        torch.save({"step": step, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "rng": torch.get_rng_state(), "gen": gen.get_state(),
                    "order": list(order), "losses": losses[-200:], "first_loss": first_loss[0], "tokens_seen": tokens_seen,
                    "scaler": scaler.state_dict() if scaler is not None else None, "micro_batch": mb, "grad_accum": ga,
                    "train_seconds": prior_train_s + time.perf_counter() - t_train, "step_times": step_times[-2000:], "dev_loss_start": dev_loss_start,
                    "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None}, part / "trainer_state.pt")
        shutil.rmtree(out, ignore_errors=True)
        os.replace(part, out)
        last_save[0] = time.time()
        store.emit(run_id, "checkpoint", {"name": name, "step": step})

    # fp16 needs loss scaling or small gradients underflow to zero (bf16 and fp32 do not). Adapter weights are fp32, so unscale_ is legal.
    scaler = torch.amp.GradScaler("cuda") if (device == "cuda" and (precision == "fp16" or (precision == "nf4" and dtype == torch.float16))) else None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Run the forward pass under torch autocast, as the Hugging Face Trainer does; without it the fp32 LoRA branch runs in fp32 next to an fp16 base
    # (measured on a T4: 15% slower and 12% more memory on Qwen2.5-0.5B, slightly the other way round on GPT-2 medium; reports/STUDIES.md).
    # ``training.autocast`` in the config; the argument overrides it. A run resolved before the setting existed keeps the old behaviour on resume.
    use_amp = bool(tr.get("autocast", False)) if autocast is None else autocast
    amp_dtype = None
    if use_amp and device == "cuda":
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16 if dtype == torch.float16 else None

    def micro_step(cur_mb: int, cur_ga: int) -> float:
        nonlocal order, tokens_seen
        batch_enc = []
        while len(batch_enc) < cur_mb * cur_ga:
            if not order:
                order = torch.randperm(len(enc_train), generator=gen).tolist()
            batch_enc.append(enc_train[order.pop()])
        total = 0.0
        opt.zero_grad(set_to_none=True)
        for j in range(0, len(batch_enc), cur_mb):
            chunk = batch_enc[j:j + cur_mb]
            b = to_dev(collate(chunk))
            with (torch.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else contextlib.nullcontext()):
                loss = obj.loss(net, b) / cur_ga
            (scaler.scale(loss) if scaler is not None else loss).backward()
            total += float(loss.detach())
            tokens_seen += int(b["attention_mask"].sum())
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        if scaler is not None:
            scaler.step(opt)                                        # skips the update when the scaled gradients overflowed
            scaler.update()
        else:
            opt.step()
        return total

    if resume:
        loaded = _load_checkpoint(d)
        if loaded is None:
            raise RunFailed("cannot resume: no checkpoint with trainer state exists for this run")
        from peft import set_peft_model_state_dict
        ck, weights, st = loaded
        set_peft_model_state_dict(net, weights)
        if scaler is not None and st.get("scaler"):                 # without it the loss scale restarts at its maximum and the first steps after a resume are skipped
            scaler.load_state_dict(st["scaler"])
        mb, ga = st.get("micro_batch", mb), st.get("grad_accum", ga)
        prior_train_s, step_times, dev_loss_start = st.get("train_seconds", 0.0), list(st.get("step_times", [])), st.get("dev_loss_start")
        opt.load_state_dict(st["optimizer"]); sched.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["rng"]); gen.set_state(st["gen"])
        if st.get("cuda_rng") is not None and device == "cuda":
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        step, order, losses, tokens_seen, first_loss[0] = st["step"], list(st["order"]), list(st["losses"]), st["tokens_seen"], st["first_loss"]
        store.emit(run_id, "resumed", {"from": ck.name, "step": step})

    diverge_nats = math.log(max(2, len(tok)))                     # ln(vocabulary): the loss of a uniform guess
    if not resume:
        dev_loss_start = dev_loss()                                 # to tell a run that made the model worse than it started
    with SleepInhibitor():
        t_train = time.perf_counter()
        while step < tr["max_steps"]:
            if stop_at_step is not None and step >= stop_at_step:
                if ckpt_on:
                    save(f"step_{step:06d}")
                raise _Stopped()
            if store.stop_requested(run_id):
                if ckpt_on:
                    save(f"step_{step:06d}")
                raise _Stopped()
            t0 = time.perf_counter()
            try:
                loss = micro_step(mb, ga)
            except BaseException as exc:                            # noqa: BLE001 - halve the micro-batch once on OOM, else re-raise
                if is_oom(exc) and mb > 1:
                    ga, mb = ga * 2, max(1, mb // 2)
                    store.emit(run_id, "oom_backoff", {"micro_batch": mb, "grad_accum": ga})
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    continue
                if is_oom(exc):
                    raise OutOfMemoryAtMinimum("out of memory at micro-batch 1; see the fit advisor for a memory fix") from exc
                raise
            if not math.isfinite(loss):
                raise RunFailed(f"loss became {loss} at step {step}; lower the learning rate or check the data")
            if first_loss[0] is not None and step >= 3 and loss > first_loss[0] + diverge_nats:
                # finite but exploded: worse than the first step by more than a uniform guess over the vocabulary costs. A healthy run never
                # does this; seen on macOS with a huge learning rate, where the loss stayed finite instead of becoming NaN
                raise RunFailed(f"loss diverged at step {step}: {loss:.3g} against {first_loss[0]:.3g} at the first step; lower the learning rate or check the data")
            sched.step()
            step += 1
            dt = time.perf_counter() - t0
            step_times.append(dt); losses.append(loss)
            if first_loss[0] is None:
                first_loss[0] = loss
            peak_rss = max(peak_rss, _rss_gb()) if not math.isnan(peak_rss) else peak_rss
            store.heartbeat(run_id)
            warn = swap.check(dt)
            if warn:
                store.emit(run_id, "swap_warning", warn)
            if step % tr["logging_steps"] == 0:
                store.log_metrics(run_id, step, {"loss": loss, "lr": sched.get_last_lr()[0], "step_s": dt, "rss_gb": peak_rss, "path": obj.last_path})
            if ckpt_on and step % save_every == 0:
                save(f"step_{step:06d}")
            elif ckpt_on and every_s and time.time() - last_save[0] >= every_s and step < tr["max_steps"]:
                save(f"step_{step:06d}")
                for old in timed:                                   # only the newest timed checkpoint is kept
                    shutil.rmtree(d / "checkpoints" / old, ignore_errors=True)
                timed = [f"step_{step:06d}"]
            if step % eval_every == 0:
                dl = dev_loss()
                if dl is not None:
                    store.log_metrics(run_id, step, {"dev_loss": dl})
        train_seconds = prior_train_s + time.perf_counter() - t_train

    with torch.no_grad():                                          # weights that are NaN/inf can come with a finite logged loss on some devices
        bad = sum(int((~torch.isfinite(p)).any().item()) for p in trainable)
        biggest = max((float(p.detach().abs().max()) for p in trainable if p.numel()), default=0.0)
    if bad:
        raise RunFailed(f"{bad} trained tensors hold NaN or inf values after training; lower the learning rate or check the data")
    if biggest > ADAPTER_WEIGHT_LIMIT:
        # exploded but finite: GPT-2-style LayerNorm rescales huge activations, so a wrecked model can still show a flat, finite loss
        # (seen on macOS CI with learning rate 1e9: loss steady at 8.4 for 60 steps while the weights blew up)
        raise RunFailed(f"adapter weights reached magnitude {biggest:.3g} (limit {ADAPTER_WEIGHT_LIMIT:g}); training diverged, lower the learning rate")
    dl = dev_loss()
    if dl is not None and not math.isfinite(dl):
        raise RunFailed(f"the dev loss is {dl} after training; lower the learning rate or check the data")
    if dl is not None and dev_loss_start is not None and math.isfinite(dev_loss_start) and dl > dev_loss_start + diverge_nats:
        raise RunFailed(f"training made the dev loss worse by more than a uniform guess costs ({dev_loss_start:.3g} -> {dl:.3g}); lower the learning rate or check the data")
    store.transition(run_id, "finishing")
    dev_acc = None
    if canonical == "classification" and dev_idx and max_dev_gen > 0:
        dev_acc = _dev_accuracy(net, tok, engine, [records[i] for i in dev_idx[:max_dev_gen]], cfg, device, lm)
    if tr["save_checkpoints"]["save_final"]:
        save("final")
    order_s = sorted(step_times)
    summary = {
        "status": STATUS_OK, "suite": "run", "run_id": run_id, "objective": obj_cfg["type"], "loss_path": obj.last_path,
        "steps": step, "train_rows": len(train_idx), "dev_rows": len(dev_idx), "trainable_params": n_train_params,
        "first_loss": first_loss[0], "last_loss": losses[-1], "mean_last10_loss": sum(losses[-10:]) / len(losses[-10:]),
        "dev_loss": dl, "dev_accuracy": dev_acc["accuracy"] if dev_acc else None, "dev_accuracy_rows": dev_acc["n"] if dev_acc else None,
        "dev_other_rate": dev_acc["other_rate"] if dev_acc else None,
        "step_seconds_median": order_s[len(order_s) // 2] if order_s else None, "train_seconds": train_seconds,
        "tokens_per_second": tokens_seen / max(train_seconds, 1e-9), "peak_rss_gb": None if math.isnan(peak_rss) else round(peak_rss, 3),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if device == "cuda" else None,
        "gradient_checkpointing": bool(tr.get("gradient_checkpointing")), "autocast": str(amp_dtype).replace("torch.", "") if amp_dtype is not None else None,
        "device": device, "precision": precision, "wall_seconds": time.time() - t_start, "template_hash": engine.template_hash,
        "provenance": Provenance.capture(run_id=run_id, config_hash=store.get(run_id)["config_hash"], seed=cfg["splits"]["seed"],
                                        model_revision=mdl.get("revision"), dataset_sha=sp.frozen_sha, n=len(records)).to_dict(),
    }
    store.write_run_summary(run_id, summary)
    store.transition(run_id, "completed")
    return summary


def dev_predictions(net, tok, engine, recs, cfg, device) -> List[Optional[str]]:
    """Greedy generation per row; the label word the output starts with, or None when it is not one of the label words."""
    import torch
    from infinitune.data.templates import _render_jinja
    pt = cfg["preprocessing"]["prompt_template"]
    words = sorted({r["label"] for r in recs})
    longest = max(len(tok.encode(" " + w, add_special_tokens=False)) for w in words) + 1
    was_training = net.training
    net.eval()
    out_preds: List[Optional[str]] = []
    for r in recs:
        prompt = _render_jinja(pt, input=r["input"], label="", target="")
        ids = torch.tensor([engine.generation_prompt_ids(prompt)], device=device)
        with torch.no_grad():
            out = net.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=longest, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip().lower()
        out_preds.append(next((w for w in words if text.startswith(str(w).lower())), None))
    if was_training:
        net.train()
    return out_preds


def _dev_accuracy(net, tok, engine, recs, cfg, device, lm) -> Dict[str, Any]:
    """Accuracy on dev rows; a prediction that is not one of the label words counts as an error (and as 'other')."""
    preds = dev_predictions(net, tok, engine, recs, cfg, device)
    n = len(recs)
    return {"accuracy": sum(p == r["label"] for p, r in zip(preds, recs)) / n, "other_rate": sum(p is None for p in preds) / n, "n": n}


_ACTIVE: Dict[str, threading.Thread] = {}
_LOCK = threading.Lock()


def start_exclusive(name: str, fn) -> bool:
    """Run ``fn()`` in a daemon thread unless something heavy (a run, a probe, a cycle) is already running in this process."""
    with _LOCK:
        if any(t.is_alive() for t in _ACTIVE.values()):
            return False
        t = threading.Thread(target=fn, name=name, daemon=True)
        _ACTIVE[name] = t
        t.start()
        return True


def start_in_thread(store: RunStore, run_id: str) -> bool:
    """Run in a background thread. One run at a time per process (a second request returns False)."""
    return start_exclusive(f"run-{run_id}", lambda: execute_run(store, run_id))
