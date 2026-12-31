"""Test B of docs/ImplementationPlan/PREREG-laptop-overnight.md: the LoRA arms retrained on this machine (continual, and continual with replay).

    python -m infinitune.credibility.local_arms probe  --workdir W --recorded R --out OUT --device xpu --precision fp16
    python -m infinitune.credibility.local_arms train  --workdir W --recorded R --out OUT --device xpu --precision fp16 --seed 51 --arm continual
    python -m infinitune.credibility.local_arms held   --workdir W --recorded R --out OUT --device xpu --precision fp16 --seed 51
    python -m infinitune.credibility.local_arms analyze --workdir W --recorded R --out OUT --race RACE_OUT

The recipe is the trainer's own (its tokenization, padding, learning-rate schedule and optimizer step) driven by a small loop, because the trainer has no Intel GPU path.
``train`` scores the newest adapter on every check's test rows and the old-news rows, and keeps the class log-probabilities. ``held`` scores the adapters that the frozen and
yearly-push arms would still be serving. The label-shift arms need no model run: they are computed from the stored log-probabilities.
Everything is written as it goes; a stopped run continues from its last checkpoint. Before the model is loaded, and again as it runs, the program waits while the machine is short of memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from infinitune.credibility.baseline_race import FREEZE_STEP, RECORDS_PER_STEP, Seed

YEARLY_EVERY = 500
MICRO_BATCH = 8
CHECKPOINT_EVERY = 100
ARMS = ("continual", "replay")


def _say(msg: str) -> None:
    print(f"[local {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_memory(need_gb: float, *, poll_s: float = 60.0, give_up_s: float = 3 * 3600, available=None, sleep=time.sleep) -> float:
    """Block while less than ``need_gb`` of RAM is available (other programs may be using the machine). Returns the seconds waited."""
    if available is None:
        import psutil

        def available() -> float:
            return psutil.virtual_memory().available / 2 ** 30
    waited = 0.0
    while (free := available()) < need_gb:
        if waited >= give_up_s:
            raise MemoryError(f"only {free:.1f} GB of RAM available after waiting {waited / 60:.0f} minutes ({need_gb} GB needed)")
        if waited == 0:
            _say(f"waiting for memory: {free:.1f} GB available, {need_gb} GB needed")
        sleep(poll_s)
        waited += poll_s
    return waited


def pause_for_memory(model: Any, need_gb: float, **kw: Any) -> None:
    """Between steps: give back cached GPU memory, then wait a while for other programs. The run holds several GB itself, so it never waits for good."""
    model.release()
    try:
        wait_for_memory(need_gb, **{"give_up_s": 600, **kw})
    except MemoryError as exc:
        _say(f"{exc}; carrying on")


def _out_of_memory(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "out_of_resources" in text or "out_of_device_memory" in text or "out_of_host_memory" in text


def yearly_step(check_step: int) -> int:
    """The adapter a once-a-year push would be serving at ``check_step`` (the same schedule as the recorded ``Y_yearly`` arm)."""
    return FREEZE_STEP + YEARLY_EVERY * ((check_step - FREEZE_STEP) // YEARLY_EVERY)


def step_rows(stream: Sequence[Dict[str, Any]], step: int, seed: int, replay: bool) -> List[List[Dict[str, Any]]]:
    """The micro-batches of optimizer step ``step`` (1-based): the next 16 stream records, then for replay 16 drawn from the records before them (seeded per step)."""
    start = (step - 1) * RECORDS_PER_STEP
    rows = list(stream[start:start + RECORDS_PER_STEP])
    if replay and start >= RECORDS_PER_STEP:
        picks = np.random.default_rng([seed, step]).choice(start, RECORDS_PER_STEP, replace=False)
        rows += [stream[i] for i in picks]
    return [rows[i:i + MICRO_BATCH] for i in range(0, len(rows), MICRO_BATCH)]


# Rows scored at once. Each row is repeated once per label (11 here), so large batches need several GB; the batch size does not change the scores.
SCORE_BATCH = 8


class Model:
    def __init__(self, settings: Any, device: str, precision: str, labels: Sequence[str], seed: int, checkpointing: bool) -> None:
        import random

        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from infinitune.streaming import scoring as S
        self.torch, self.device, self.precision, self.s = torch, device, precision, settings
        self.tok = AutoTokenizer.from_pretrained(settings.model)
        self.tok.pad_token = self.tok.eos_token
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        base = AutoModelForCausalLM.from_pretrained(settings.model, torch_dtype=dtype)
        random.seed(seed)                                                  # seeded where the trainer seeds: after the base weights, before the LoRA weights
        np.random.seed(seed)
        torch.manual_seed(seed)
        cfg = LoraConfig(r=settings.lora_r, lora_alpha=settings.lora_alpha, target_modules=list(settings.target_modules), lora_dropout=settings.lora_dropout, task_type="CAUSAL_LM")
        self.model = get_peft_model(base, cfg).to(device)
        if checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
        self.model.config.use_cache = False
        self.model.train()
        self.spec = S.ScorerSpec(labels=list(labels), prompt_template=settings.prompt_template, response_template=settings.response_template, max_seq_length=settings.max_seq_length)

    def autocast(self):
        import contextlib
        if self.precision == "fp32":
            return contextlib.nullcontext()
        return self.torch.autocast(self.device, dtype=self.torch.float16 if self.precision == "fp16" else self.torch.bfloat16)

    def encode(self, rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        import trainer
        samples = [trainer.tokenize_with_label_masking(self.tok, self.spec.render_prompt(r["input"]), self.spec.render_label(r["target"]), self.s.max_seq_length) for r in rows]
        return trainer.pad_batch(samples, self.tok.pad_token_id, self.device)

    def logp(self, rows: Sequence[Dict[str, Any]], batch_size: int) -> np.ndarray:
        from infinitune.streaming import scoring as S
        was = self.model.training
        self.model.eval()
        while True:
            try:
                with self.torch.inference_mode(), self.autocast():
                    res = S.score_rows(self.model, self.tok, rows, self.spec, self.torch.device(self.device), batch_size=batch_size)
                break
            except RuntimeError as exc:                                    # the GPU shares the machine's memory with every other program
                if not _out_of_memory(exc) or batch_size <= 4:
                    raise
                batch_size //= 2
                _say(f"out of memory while scoring; retrying with batches of {batch_size}")
                pause_for_memory(self, 1.5)
        self.release()
        if was:
            self.model.train()
        return res.logp.astype(np.float32)

    def release(self) -> None:
        if self.device == "xpu":
            self.torch.xpu.empty_cache()

    def adapter(self) -> Dict[str, Any]:
        from peft import get_peft_model_state_dict
        return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model).items()}

    def load_adapter(self, state: Dict[str, Any]) -> None:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.model, state)


def _save(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


def _save_scores(path: Path, **arrays: np.ndarray) -> None:
    def write(tmp: Path) -> None:
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
    _save(path, write)


def score_point(model: Model, seed: Seed, point: Dict[str, Any], path: Path, batch_size: int) -> None:
    if not path.is_file():
        _save_scores(path, monitor=model.logp(point["rows"], batch_size), anchor=model.logp(seed.anchor, batch_size))


def train(model: Model, seed: Seed, out: Path, arm: str, *, last_step: int, stop_at: Optional[float] = None, batch_size: int = SCORE_BATCH, min_free_gb: float = 0.8,
          optimizer_lr: Optional[float] = None) -> Dict[str, Any]:
    import torch

    import trainer
    s = model.s
    folder = out / f"seed_{seed.seed}" / arm
    points = {p["step"]: p for p in seed.points}
    params = [p for p in model.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=optimizer_lr or s.lr)
    scheduler = trainer.build_lr_scheduler(optimizer, {"training": {"lr_scheduler": {"type": "constant_with_warmup", "warmup_steps": s.warmup_steps}}})
    scaler = torch.amp.GradScaler(model.device) if model.precision == "fp16" else None
    manager = type("Precision", (), {"scaler": scaler})()
    start, train_s, losses = 0, 0.0, []
    ckpt = folder / "checkpoint.pt"
    if ckpt.is_file():
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_adapter(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(state["scaler"])
        start, train_s = state["step"], state["train_s"]
        _say(f"seed {seed.seed} {arm}: resuming after step {start}")
    skipped = 0
    for step in range(start + 1, last_step + 1):
        t0 = time.time()
        batches = step_rows(seed.stream, step, seed.seed, arm == "replay")
        torch.manual_seed(seed.seed * 100_000 + step)                     # dropout is the same whether or not the run was resumed
        for rows in batches:
            with model.autocast():
                loss = model.model(**model.encode(rows)).loss
            losses.append(float(loss))
            scaled = loss / len(batches)
            (scaler.scale(scaled) if scaler is not None else scaled).backward()
        did, _ = trainer.finish_optimizer_step(model.model, optimizer, scheduler, manager, max_grad_norm=1.0)
        skipped += not did
        train_s += time.time() - t0
        if step in points:
            pause_for_memory(model, min_free_gb)
            t1 = time.time()
            score_point(model, seed, points[step], folder / f"scores_{step:05d}.npz", batch_size)
            _say(f"seed {seed.seed} {arm} step {step}: scored {len(points[step]['rows'])} rows in {time.time() - t1:.0f} s")
        if arm == "continual" and step >= FREEZE_STEP and (step - FREEZE_STEP) % YEARLY_EVERY == 0:
            _save(folder / f"adapter_{step:05d}.pt", lambda tmp: torch.save(model.adapter(), tmp))
        if step % CHECKPOINT_EVERY == 0 or step == last_step:
            _save(ckpt, lambda tmp: torch.save({"step": step, "adapter": model.adapter(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                                                "scaler": scaler.state_dict() if scaler is not None else {}, "train_s": train_s}, tmp))
            _say(f"seed {seed.seed} {arm} step {step}/{last_step}: loss {np.mean(losses[-200:]):.3f}, {train_s / step:.2f} s/step, skipped updates {skipped}")
            pause_for_memory(model, min_free_gb)
            if stop_at and time.time() > stop_at and step < last_step:
                _say("time budget reached; stopping at a checkpoint")
                return {"status": "partial", "step": step, "train_s": train_s}
    info = {"status": "done", "step": last_step, "train_s": train_s, "device": model.device, "precision": model.precision, "skipped_updates_this_process": skipped}
    _save(folder / "done.json", lambda tmp: tmp.write_text(json.dumps(info), encoding="utf-8"))
    return info


def held(model: Model, seed: Seed, out: Path, *, batch_size: int = SCORE_BATCH, min_free_gb: float = 0.8) -> None:
    """Score what the frozen and the yearly-push arms would still be serving at every check."""
    import torch
    base = out / f"seed_{seed.seed}"
    loaded: Optional[int] = None
    for arm, pick in (("frozen", lambda c: FREEZE_STEP), ("yearly", yearly_step)):
        for p in seed.points:
            step = pick(p["step"])
            path = base / arm / f"scores_{p['step']:05d}.npz"
            if path.is_file():
                continue
            if step == p["step"]:                                          # the arm serves the newest adapter at this check: the same scores as continual
                z = np.load(base / "continual" / path.name)
                _save_scores(path, monitor=z["monitor"], anchor=z["anchor"])
                continue
            if loaded != step:
                model.load_adapter(torch.load(base / "continual" / f"adapter_{step:05d}.pt", map_location="cpu", weights_only=True))
                loaded = step
            pause_for_memory(model, min_free_gb)
            score_point(model, seed, p, path, batch_size)
            _say(f"seed {seed.seed} {arm} check {p['step']} scored with the step-{step} adapter")


def probe(model: Model, seed: Seed, *, steps: int = 24, warm: int = 4, batch_size: int = SCORE_BATCH) -> Dict[str, Any]:
    """Seconds per training step and per scored row on this machine, after a few warm-up steps."""
    import torch

    import trainer
    params = [p for p in model.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=model.s.lr)
    scaler = torch.amp.GradScaler(model.device) if model.precision == "fp16" else None
    manager = type("Precision", (), {"scaler": scaler})()
    times, losses = [], []
    for step in range(1, warm + steps + 1):
        t0 = time.time()
        batches = step_rows(seed.stream, step, seed.seed, False)
        for rows in batches:
            with model.autocast():
                loss = model.model(**model.encode(rows)).loss
            losses.append(float(loss))
            scaled = loss / len(batches)
            (scaler.scale(scaled) if scaler is not None else scaled).backward()
        trainer.finish_optimizer_step(model.model, optimizer, None, manager, max_grad_norm=1.0)
        if step > warm:
            times.append(time.time() - t0)
    rows = seed.points[0]["rows"][:128]
    model.logp(rows[:32], batch_size)
    t1 = time.time()
    model.logp(rows, batch_size)
    return {"device": model.device, "precision": model.precision, "s_per_step": round(float(np.median(times)), 3), "s_per_scored_row": round((time.time() - t1) / len(rows), 4),
            "loss_first": round(float(np.mean(losses[:8])), 3), "loss_last": round(float(np.mean(losses[-8:])), 3), "finite": bool(np.isfinite(losses).all())}


# ------------------------------------------------------------------------------------------------ analysis (rules B0 to B4, D1 to D3)
KIND, FILENAME = "local_arms", "local_arms_result.json"
CONFIRM_SEEDS = (52, 53)                          # D1 to D3 were written after seed 51's replay result, so seed 51 does not count towards them
PRIOR_WINDOW, TRAIN_PRIOR_RECORDS = 5000, FREEZE_STEP * RECORDS_PER_STEP
ARM_LABELS = {"local_continual": "continual", "local_continual_balanced": "continual, prior divided out", "local_replay": "continual with replay",
              "local_frozen": "frozen", "local_frozen_prior": "frozen + label-shift correction", "local_yearly": "pushed yearly"}


def log_prior(seed: Seed, records: Sequence[Dict[str, Any]]) -> np.ndarray:
    counts = np.bincount(seed.y(records), minlength=len(seed.labels)) + 1.0
    return np.log(counts / counts.sum())


def arm_predictions(seed: Seed, folder: Path) -> Dict[str, Dict[str, List[np.ndarray]]]:
    """Predictions of every local arm that finished, from the stored log-probabilities. An arm with a missing check is left out."""
    def load(arm: str) -> Optional[List[Any]]:
        paths = [folder / arm / f"scores_{p['step']:05d}.npz" for p in seed.points]
        return [np.load(x) for x in paths] if all(x.is_file() for x in paths) else None

    def pred(logp: np.ndarray) -> np.ndarray:
        return logp.argmax(axis=1).astype(np.int16)
    out: Dict[str, Dict[str, List[np.ndarray]]] = {}
    base = log_prior(seed, seed.stream[:TRAIN_PRIOR_RECORDS])
    recent = [log_prior(seed, seed.stream[max(0, p["n_records"] - PRIOR_WINDOW):p["n_records"]]) for p in seed.points]
    shifts = {"local_continual": [0.0] * len(recent), "local_continual_balanced": [-r for r in recent], "local_frozen_prior": [r - base for r in recent]}
    for arm, source in (("local_continual", "continual"), ("local_continual_balanced", "continual"), ("local_replay", "replay"), ("local_frozen", "frozen"),
                        ("local_frozen_prior", "frozen"), ("local_yearly", "yearly")):
        z = load(source)
        if z is None:
            continue
        shift = shifts.get(arm, [0.0] * len(z))
        out[arm] = {part: [pred(x[part] + shift[i]) for i, x in enumerate(z)] for part in ("monitor", "anchor")}
    return out


def judge(per_seed: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """B0 to B4 and D1 to D3 of the pre-registration. A rule is judged only on seeds that have every arm it needs; with none it is ``None`` (not judged). Pure function of the numbers."""
    def rule(text: str, need: Sequence[str], diff, ok, seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        rows = [{"seed": s, "diff": diff(r)} for s, r in sorted(per_seed.items()) if (seeds is None or s in seeds) and all(n in r["arms"] for n in need)]
        return {"rule": text, "holds": all(ok(x["diff"]) for x in rows) if rows else None, "per_seed": rows}

    def alternatives(r: Dict[str, Any]) -> float:
        others = [r["methods"][m]["equal"] for m in r["methods"]] + [r["arms"][a]["equal"] for a in ("local_frozen", "local_frozen_prior", "local_yearly")]
        return max(others)
    return {
        "B0": rule("local continual is within 2 points of plain accuracy of the recorded continual run", ["local_continual"],
                   lambda r: r["arms"]["local_continual"]["plain"] - r["recorded_plain"], lambda d: abs(d) <= 0.02),
        "B1": rule("local continual beats frozen + label-shift correction by >= 2 equal-category points", ["local_continual", "local_frozen_prior"],
                   lambda r: r["arms"]["local_continual"]["equal"] - r["arms"]["local_frozen_prior"]["equal"], lambda d: d >= 0.02),
        "B2": rule("replay adds >= 1 equal-category point to continual", ["local_continual", "local_replay"],
                   lambda r: r["arms"]["local_replay"]["equal"] - r["arms"]["local_continual"]["equal"], lambda d: d >= 0.01),
        "B3": rule("local continual beats the best alternative by >= 2 equal-category points", ["local_continual", "local_frozen", "local_frozen_prior", "local_yearly"],
                   lambda r: r["arms"]["local_continual"]["equal"] - alternatives(r), lambda d: d >= 0.02),
        "B4": rule("local continual with the prior divided out beats embed_knn by >= 2 equal-category points (added after test A)", ["local_continual_balanced"],
                   lambda r: r["arms"]["local_continual_balanced"]["equal"] - r["methods"]["embed_knn"]["equal"], lambda d: d >= 0.02),
        "D1": rule("local replay beats every cheap method of test A by >= 2 equal-category points (seeds 52 and 53)", ["local_replay"],
                   lambda r: r["arms"]["local_replay"]["equal"] - max(m["equal"] for m in r["methods"].values()), lambda d: d >= 0.02, CONFIRM_SEEDS),
        "D2": rule("local replay loses at most 1 point of plain accuracy against the recorded continual run (seeds 52 and 53)", ["local_replay"],
                   lambda r: r["arms"]["local_replay"]["plain"] - r["recorded_plain"], lambda d: d >= -0.01, CONFIRM_SEEDS),
        "D3": rule("local replay keeps at least 5 more points on old news than the recorded continual run (seeds 52 and 53)", ["local_replay"],
                   lambda r: r["arms"]["local_replay"]["old_news"] - r["recorded_old_news"], lambda d: d >= 0.05, CONFIRM_SEEDS),
    }


def analyze(work: Path, recorded: Path, out: Path, race: Path, seeds: Sequence[int] = (51, 52, 53)) -> Dict[str, Any]:
    from infinitune.credibility import baseline_race as B
    from infinitune.credibility import common as K
    t0 = time.time()
    others = json.loads((race / B.FILENAME).read_text(encoding="utf-8"))["per_seed"]
    per_seed: Dict[int, Dict[str, Any]] = {}
    for s in seeds:
        folder = out / f"seed_{s}"
        if not folder.is_dir():
            continue
        seed = Seed(work / "data", recorded, s)
        arms = {a: B.score(seed, p["monitor"], p["anchor"]) for a, p in arm_predictions(seed, folder).items()}
        if not arms:
            continue
        done = {a: json.loads((folder / a / "done.json").read_text(encoding="utf-8")) for a in ARMS if (folder / a / "done.json").is_file()}
        methods = {m: {metric: v[metric][metric] for metric in B.METRICS} for m, v in others[str(s)]["methods"].items()}
        per_seed[s] = {"arms": arms, "methods": methods, "runs": done, "recorded_plain": others[str(s)]["recorded"][B.CONTINUAL]["plain"],
                       "recorded_equal": others[str(s)]["recorded"][B.CONTINUAL]["equal"], "recorded_old_news": others[str(s)]["recorded"][B.CONTINUAL]["old_news"]}
    res = K.new_result(KIND, "local_arms_huffpost", config={"seeds": list(per_seed), "seeds_planned": list(seeds), "prereg_doc": B.PREREG_DOC, "prior_window": PRIOR_WINDOW}, seed=None)
    res["per_seed"] = per_seed
    res["hypotheses"] = judge(per_seed)
    res["verdict"] = "; ".join(f"{k} {'NOT JUDGED' if h['holds'] is None else 'HOLDS' if h['holds'] else 'DOES NOT HOLD'}" for k, h in res["hypotheses"].items())
    ran = sorted(per_seed)
    rows = []
    for arm, label in ARM_LABELS.items():
        got = [per_seed[s]["arms"][arm] for s in ran if arm in per_seed[s]["arms"]]
        if got:
            rows.append([label, str(len(got)), " / ".join(f"{100 * g['equal']:.1f}" for g in got), " / ".join(f"{100 * g['plain']:.1f}" for g in got),
                         " / ".join(f"{100 * g['old_news']:.1f}" for g in got)])
    res["summary_table"] = {"columns": ["arm (retrained on this machine)", "seeds", "equal-category per seed", "plain per seed", "old news per seed"], "rows": rows}
    lines = ["# Local model arms (HuffPost 2014-2017, same test rows)", "", f"Seeds run: {ran} of {list(seeds)}. Rules: {B.PREREG_DOC}.", ""]
    for k, h in res["hypotheses"].items():
        state = "NOT JUDGED" if h["holds"] is None else "HOLDS" if h["holds"] else "DOES NOT HOLD"
        lines.append(f"- **{k}** {state}: {h['rule']}. " + "; ".join(f"{x['seed']}: {100 * x['diff']:+.1f}" for x in h["per_seed"]))
    lines += ["", K.md_table(res["summary_table"]["columns"], rows)]
    K.write_result(out, FILENAME, res, "\n".join(lines), status=K.STATUS_OK if ran == sorted(seeds) else "partial", t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("probe", "train", "held", "analyze"))
    ap.add_argument("--race", help="output folder of the baseline race (for analyze)")
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--recorded", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--arm", choices=ARMS, default="continual")
    ap.add_argument("--device", default="cpu", choices=("cpu", "xpu", "cuda"))
    ap.add_argument("--precision", default="fp32", choices=("fp32", "fp16", "bf16"))
    ap.add_argument("--checkpointing", action="store_true", help="gradient checkpointing (less memory, slower; the gradients are the same)")
    ap.add_argument("--hours", type=float, help="stop at the first checkpoint after this many hours")
    ap.add_argument("--score-batch", type=int, default=SCORE_BATCH, help="rows scored at once; lower needs less memory")
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="RAM that must be available before the model is loaded")
    a = ap.parse_args(argv)
    from infinitune.streaming import experiment as E
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.command == "analyze":
        print((analyze(Path(a.workdir), Path(a.recorded), out, Path(a.race)) and (out / "report.md")).read_text(encoding="utf-8"))
        return 0
    seed = Seed(Path(a.workdir) / "data", Path(a.recorded), a.seed)
    wait_for_memory(a.min_free_gb)
    model = Model(E.Settings(design="clean"), a.device, a.precision, seed.labels, a.seed, a.checkpointing)
    if a.command == "probe":
        res = probe(model, seed, batch_size=a.score_batch)
        (out / f"probe_{a.device}_{a.precision}{'_ckpt' if a.checkpointing else ''}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        _say(json.dumps(res))
    elif a.command == "train":
        res = train(model, seed, out, a.arm, last_step=seed.points[-1]["step"], stop_at=time.time() + 3600 * a.hours if a.hours else None, batch_size=a.score_batch)
        _say(json.dumps(res))
    else:
        held(model, seed, out, batch_size=a.score_batch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
