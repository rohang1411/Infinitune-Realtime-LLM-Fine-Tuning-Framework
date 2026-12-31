"""Runner for the promotion-gate-in-the-stream experiment (HuffPost News Category, arms A / B / C).

    python -m infinitune.streaming.experiment all --workdir /content/gate_stream --raw /content/data.json

Stages (each writes ``stages/<name>.done`` and is skipped when it exists, so ``all`` can be re-run after a disconnect):
    prepare    raw file -> pools, per-seed streams, injections, hashed manifest
    probe      drift probe; the stop rule is applied (exit code 3 = stopped, numbers reported)
    calibrate  record-only run on 2012-2013; margins by the pre-declared rule; checks the injections really hurt; measures R
    freeze     writes the pre-registration (margins, R, seeds, thresholds, hash of the static document); nothing after this may change
    main       one training run per seed; arms A/B/C (and the D ablation) are policies over the SAME candidates
    analyze    tables, figure, RESULTS.md

Training itself is the real ``trainer.train_model`` loop (replay source, gate at step boundaries). Every number written here comes from files that run produced.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import platform
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from infinitune.streaming import analysis as A
from infinitune.streaming import injections as J
from infinitune.streaming import pools as P
from infinitune.streaming import prep as R
from infinitune.streaming import probe as PR
from infinitune.streaming import speed as SP
from infinitune.fsio import atomic_write_text, read_json

EXPERIMENT_ID = "gate-stream-huffpost-v1"
STATIC_PREREG = "docs/ImplementationPlan/PREREG-gate-stream.md"
EXPERIMENT_ID_V2 = "gate-stream-huffpost-v2"
STATIC_PREREG_V2 = "docs/ImplementationPlan/PREREG-gate-stream-v2.md"
EXPERIMENT_ID_CLEAN = "gate-stream-huffpost-clean-v1"
STATIC_PREREG_CLEAN = "docs/ImplementationPlan/PREREG-clean-stream.md"
CLEAN_SEEDS = (51, 52, 53)
V1_SEEDS = (42, 43, 44)
V2_OVERHEAD_H = 0.25                  # setup, model download, preflight and speed probe, as a share of the budget guard's prediction
STOPPED = 3
STOPPED_BUDGET = 6
FAILED_PREFLIGHT = 7
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class Settings:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    precision: str = "fp16"
    max_seq_length: int = 128
    batch_size: int = 8
    accum: int = 2
    lr: float = 2e-4
    warmup_steps: int = 20
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = field(default_factory=lambda: list(ALL_LINEAR))
    gradient_checkpointing: bool = True
    every_k_steps: int = 100
    seeds: Sequence[int] = (42, 43, 44)
    n_fresh: int = 500
    n_fresh_max: int = 800
    n_anchor: int = 500
    alpha: float = 0.05
    draws: int = 4000
    multiplicity: str = "holm"
    gate_batch_size: int = 32
    max_staleness_steps: int = 600
    ablation_d: bool = True
    probe_max_rows: int = 5760
    probe_eval_rows: int = 600
    device: Optional[str] = None
    eof_empty_polls: int = 2
    prompt_template: str = "Headline: {{ input }}\nCategory:"
    response_template: str = " {{ target }}"
    min_anchor_rows: int = 600
    min_fresh_rows: int = 600
    max_gpu_hours: float = 4.0         # the approved ceiling: if the measured speed predicts more, the run stops and asks instead of spending it
    cleanup_every_steps: int = 1       # SPEED setting: garbage collection and GPU cache emptying every N steps (1 = the pre-registered runs' behaviour)
    speed: str = "off"                 # "auto": measure the speed settings on this machine first and adopt the same-maths ones that are clearly faster; "off": use the settings as written
    exploratory_arms: bool = False     # Kafka run only: two extra SHADOW arms with looser anchor margins (post-hoc, exploratory; they never publish)
    design: str = "v1"                 # "v1": the first pre-registration (fixed anchor); "v2": the confirmation run with a moving "recent past" anchor (PREREG-gate-stream-v2.md); "clean": no injected damage, frozen / yearly / continual / gated (PREREG-clean-stream.md)
    inherit_prereg: str = "reports/studies/gate-stream-huffpost-v1/main_run/prereg.json"      # v2: the frozen first pre-registration whose margins, R and drift probe are reused
    wide_anchor_margin: float = 0.20   # v2: anchor margin of the exploratory arm G (fixed anchor, wide margin); chosen after the first experiment, reported descriptively
    lagged_width_days: int = 365       # v2: width of the moving recent-past window used by arm F

    @property
    def records_per_step(self) -> int:
        return self.batch_size * self.accum


# ------------------------------------------------------------------------------------------------ helpers
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def git_commit() -> str:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root(), capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root(), capture_output=True, text=True, timeout=10).stdout.strip()
            return out.stdout.strip() + ("+dirty" if dirty else "")
    return os.environ.get("GIT_COMMIT", "unknown (not a git checkout)")


def environment() -> Dict[str, Any]:
    import torch
    env: Dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    for mod in ("transformers", "peft", "datasets", "kafka"):
        try:
            env[mod] = __import__(mod).__version__
        except (ImportError, AttributeError) as exc:
            env[mod] = f"unavailable ({type(exc).__name__})"
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    return env


def trainer_config(s: Settings, work: Path, stream: Path, *, run_dir: Path, seed: int, gate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "project": {"name": "gate_stream", "output_dir": str(run_dir / "trainer_out")},
        "model": {"name": s.model, "precision": s.precision, "max_seq_length": s.max_seq_length, **({"device": s.device} if s.device else {})},
        "lora": {"r": s.lora_r, "alpha": s.lora_alpha, "target_modules": list(s.target_modules), "dropout": s.lora_dropout},
        "training": {"batch_size": s.batch_size, "gradient_accumulation_steps": s.accum, "learning_rate": s.lr, "max_steps": 10 ** 9, "logging_steps": 25,
                     "test_mode": True, "weight_push_interval": 10 ** 9, "eof_empty_polls": s.eof_empty_polls, "save_checkpoints": {"enabled": False},
                     "lr_scheduler": {"type": "constant_with_warmup", "warmup_steps": s.warmup_steps}, "gradient_checkpointing": s.gradient_checkpointing, "cleanup_every_steps": s.cleanup_every_steps,
                     "stream_source": "replay", "replay_path": str(stream), "seed": seed},
        "kafka": {"bootstrap_servers": "unused:9092", "training_topic": "unused", "lora_updates_topic": "unused", "enable_lora_streaming": True, "integrity": "sha256"},
        "preprocessing": {"prompt_template": s.prompt_template, "response_template": s.response_template},
        "dataset": {}, "evaluation": {},
    }
    if gate is not None:
        cfg["gate"] = gate
    return cfg


class AssemblingSink:
    """In-process stand-in for the broker: every frame the trainer would publish goes through the real receiver-side verification."""

    def __init__(self, require_gate: bool = True) -> None:
        from utils.stream_protocol import SnapshotAssembler
        self.asm = SnapshotAssembler(require_gate=require_gate)
        self.commits: List[str] = []
        self.frames = 0

    def send(self, topic=None, value=None, key=None, partition=None, headers=None):
        self.frames += 1
        k = key.decode("utf-8") if isinstance(key, bytes) else key
        if k == "__done__":
            return
        res = self.asm.add(k, value)
        if res is not None:
            self.commits.append(res[0])

    def flush(self, *a, **k):
        return None

    def close(self, *a, **k):
        return None


def _write_meta(path: Path, meta: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _stage_done(work: Path, name: str) -> bool:
    return (work / "stages" / f"{name}.done").is_file()


def _mark(work: Path, name: str, info: Optional[Dict[str, Any]] = None) -> None:
    (work / "stages").mkdir(parents=True, exist_ok=True)
    (work / "stages" / f"{name}.done").write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {})}), encoding="utf-8")


def _prep(work: Path) -> Dict[str, Any]:
    return json.loads((work / "data" / "prep_manifest.json").read_text(encoding="utf-8"))


def _data_fingerprint(work: Path, stream_name: Optional[str] = None) -> Dict[str, Any]:
    man = _prep(work)
    fp = {"prep_manifest_sha256": P.file_sha256(work / "data" / "prep_manifest.json"), "raw_sha256": man["raw_sha256"]}
    if stream_name:
        fp["stream"] = stream_name
        if stream_name.startswith("clean_seed"):
            fp["stream_sha256"] = _clean_manifest(work)["files"][f"clean_streams/{stream_name}.jsonl"]["sha256"]
            fp["clean_manifest_sha256"] = P.file_sha256(work / "data" / "clean_manifest.json")
        else:
            fp["stream_sha256"] = man["files"][f"streams/{stream_name}.jsonl"]["sha256"]
    return fp


# ------------------------------------------------------------------------------------------------ clean design (no injected damage)
def _clean_manifest(work: Path) -> Dict[str, Any]:
    return json.loads((work / "data" / "clean_manifest.json").read_text(encoding="utf-8"))


def stream_name(s: Settings, seed: int) -> str:
    return f"clean_seed{seed}" if s.design == "clean" else f"main_seed{seed}"


def stream_path(work: Path, s: Settings, seed: int) -> Path:
    return work / "data" / ("clean_streams" if s.design == "clean" else "streams") / f"{stream_name(s, seed)}.jsonl"


def sidecar_path(work: Path, s: Settings, seed: int) -> Path:
    return stream_path(work, s, seed).with_suffix(".injections.json")


def stage_clean_streams(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    """Streams WITHOUT injected damage: the clean training rows of the prepared data in date order, order inside a day shuffled by the seed. The sidecar says 'no damaged windows'.
    The files are hashed in their own manifest (the prepared data's manifest is left untouched)."""
    train = [json.loads(ln) for ln in (work / "data" / "streams" / "train_clean.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = work / "data" / "clean_streams"
    out.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Any] = {}
    for seed in s.seeds:
        rows = J.shuffle_within_day(train, seed)
        sha = P.write_jsonl(out / f"clean_seed{seed}.jsonl", rows)
        side = {"windows": [], "changed": [], "note": "clean stream: no injected damage"}
        (out / f"clean_seed{seed}.injections.json").write_text(json.dumps(side, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
        files[f"clean_streams/clean_seed{seed}.jsonl"] = {"sha256": sha, "rows": len(rows), "seed": seed}
    man = {"kind": "gate_stream_clean_streams_v1", "source": "streams/train_clean.jsonl", "source_sha256": _prep(work)["files"]["streams/train_clean.jsonl"]["sha256"], "seeds": list(s.seeds), "files": files}
    (work / "data" / "clean_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    log(f"[clean] wrote {len(files)} clean streams under {out}")
    return man


def verify_clean_streams(work: Path) -> None:
    man = _clean_manifest(work)
    for name, meta in man["files"].items():
        p = work / "data" / name
        if not p.is_file() or P.file_sha256(p) != meta["sha256"]:
            raise ValueError(f"clean stream {name} is missing or changed after it was written")


# ------------------------------------------------------------------------------------------------ stages
def stage_prepare(work: Path, raw: Path, s: Settings, log=print) -> None:
    R.prepare(raw, work / "data", seeds=s.seeds, every_k_steps=s.every_k_steps, records_per_step=s.records_per_step,
              min_anchor_rows=s.min_anchor_rows, min_fresh_rows=s.min_fresh_rows, log=log)
    R.verify(work / "data")


def _train(cfg: Dict[str, Any], producer) -> float:
    import trainer
    t0 = time.time()
    trainer.train_model(cfg, config_path="gate_stream", cli_device=cfg["model"].get("device"), lora_producer=producer)
    return time.time() - t0


def _eval_helper(s: Settings, labels: Sequence[str]):
    """One evaluation model for the probe (a separate instance, as in the gate)."""
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infinitune.streaming import scoring as S
    tok = AutoTokenizer.from_pretrained(s.model)
    tok.pad_token = tok.eos_token
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(s.precision, torch.float32)
    base = AutoModelForCausalLM.from_pretrained(s.model, torch_dtype=dtype, device_map="auto")
    spec = S.ScorerSpec(labels=list(labels), prompt_template=s.prompt_template, response_template=s.response_template, max_seq_length=s.max_seq_length)
    cfg = LoraConfig(r=s.lora_r, lora_alpha=s.lora_alpha, target_modules=list(s.target_modules), lora_dropout=s.lora_dropout, task_type="CAUSAL_LM")
    dev = torch.device(s.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    return S.EvalModel(base, cfg, tok, spec, dev)


def stage_preflight(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    """A few minutes on the real model, before any long run: do the labels tokenize cleanly, does the real trainer take real steps (fp16 on a T4 included),
    does the evaluation model load the adapter it is given, and do the fast and the naive scorer agree on this hardware? A failure here costs minutes, not hours."""
    from infinitune.streaming import scoring as S
    t0 = time.time()
    man = _prep(work)
    labels = man["labels"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(s.model)
    tok.pad_token = tok.eos_token
    spec = S.ScorerSpec(labels=list(labels), prompt_template=s.prompt_template, response_template=s.response_template, max_seq_length=s.max_seq_length)
    checks: List[Dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        log(f"[preflight] {'ok  ' if ok else 'FAIL'} {name}: {detail}")

    ids = S.label_token_ids(tok, spec)
    add("labels tokenize", len({tuple(t) for t in ids}) == len(labels), f"{len(labels)} labels, {min(map(len, ids))} to {max(map(len, ids))} tokens each (EOS included)")
    import trainer as _trainer
    sample_text = P.read_jsonl(work / "data" / "eval_sets" / "monitor.jsonl")[0]["input"]
    mismatched = []
    for lab, want in zip(labels, ids):
        tr = _trainer.tokenize_with_label_masking(tok, spec.render_prompt(sample_text), spec.render_label(lab), s.max_seq_length)
        got = [t for t in tr["labels"] if t != -100]
        if got != want:
            mismatched.append(lab)
    add("scorer scores exactly what training teaches", not mismatched, "the label tokens (end-of-sequence included) the trainer learns equal the ones the scorer compares" if not mismatched
        else f"MISMATCH for {mismatched[:5]}: the metric would not measure what is trained")
    train = P.read_jsonl(work / "data" / "streams" / "train_clean.jsonl")
    sample = train[:: max(1, len(train) // 2000)][:2000]
    room = s.max_seq_length - max(map(len, ids))
    over = sum(1 for r in sample if len(tok.encode(spec.render_prompt(r["input"]), add_special_tokens=True)) > room)
    add("prompts fit", over / max(len(sample), 1) < 0.02, f"{over} of {len(sample)} sampled headlines exceed the {room}-token prompt room (left-truncated if so)")
    import torch
    cuda = torch.cuda.is_available()
    add("device", True, f"cuda={cuda}" + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f} GB)" if cuda else " (CPU: very slow for the real model)"))
    # the real trainer, 6 optimizer steps, no gate
    n_rows = 6 * s.records_per_step
    run = work / "preflight" / "train"
    stream = run / "stream.jsonl"
    P.write_jsonl(stream, train[:n_rows])
    cap = PR.CaptureProducer()
    t_train = _train(trainer_config(s, work, stream, run_dir=run, seed=42), cap)
    add("trainer takes real steps", cap.last is not None and len(cap.last) > 0, f"6 optimizer steps in {t_train:.0f} s ({t_train / 6:.1f} s/step including model load), {len(cap.last or {})} adapter tensors captured, "
        f"peak GPU {_peak_gpu_gb()} GB")
    ev = _eval_helper(s, labels)
    digest = ev.load_adapter(cap.last)
    add("evaluation model holds the adapter", digest == S.adapter_digest(cap.last), f"digest {digest[:12]}")
    rows = P.read_jsonl(work / "data" / "eval_sets" / "monitor.jsonl")[:48]
    t1 = time.time()
    fast = ev.score(rows, batch_size=s.gate_batch_size)
    t_fast = time.time() - t1
    naive = S.score_rows_naive(ev.model, ev.tokenizer, rows, spec, ev.device)
    agree = float((fast.pred == naive.pred).mean())
    add("fast and naive scorer agree", agree >= 0.9, f"{agree:.0%} of {len(rows)} predictions identical (accuracy fast {fast.accuracy:.3f}, naive {naive.accuracy:.3f}); {t_fast:.1f} s for {len(rows)} rows")
    res = {"ok": all(c["ok"] for c in checks), "checks": checks, "wall_s": time.time() - t0, "model": s.model}
    (work / "preflight").mkdir(parents=True, exist_ok=True)
    (work / "preflight" / "preflight.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    if res["ok"]:
        _mark(work, "preflight", {"wall_s": res["wall_s"]})
    return res


SPEED_PROBE_STEPS = 36          # optimizer steps per variant; the first six are warm-up and are not timed
SPEED_GATE_ROWS = 192           # monitor rows scored at each gate batch size


def _hardware() -> Dict[str, Any]:
    import torch
    hw: Dict[str, Any] = {"cuda": bool(torch.cuda.is_available())}
    if hw["cuda"]:
        prop = torch.cuda.get_device_properties(0)
        hw.update({"gpu": torch.cuda.get_device_name(0), "gpu_memory_gb": round(prop.total_memory / 2 ** 30, 1), "compute_capability": f"{prop.major}.{prop.minor}"})
    return hw


def _release_gpu() -> None:
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _read_step_times(run: Path) -> List[float]:
    import csv
    out: List[float] = []
    for f in sorted((run / "trainer_out").rglob("metrics.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                v = row.get("step_time_s")
                if v not in (None, ""):
                    out.append(float(v))
    return out


def _data_ms_per_record(s: Settings, rows: Sequence[Dict[str, Any]], n: int = 300) -> Optional[float]:
    """Time spent turning records into training tensors' inputs (template rendering + tokenization), per record, on this machine's CPU."""
    import trainer as _trainer
    from jinja2 import Template
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(s.model)
    tok.pad_token = tok.eos_token
    pt, rt = Template(s.prompt_template), Template(s.response_template)
    sample = list(rows)[:n]
    if not sample:
        return None
    t0 = time.perf_counter()
    for r in sample:
        _trainer.tokenize_with_label_masking(tok, pt.render(input=r["input"], target=r["target"]), rt.render(input=r["input"], target=r["target"]), s.max_seq_length)
    return round(1000 * (time.perf_counter() - t0) / len(sample), 3)


def stage_speed(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    """Measure which speed-only settings make the real trainer and the gate scorer faster on THIS machine (a few minutes), write the profile, and apply it to ``s``.
    Only settings that do not change what is computed can be adopted; the rest is measured and reported."""
    import torch
    t0 = time.time()
    man = _prep(work)
    hw = _hardware()
    train = P.read_jsonl(work / "data" / "streams" / "train_clean.jsonl")
    n_rows = SPEED_PROBE_STEPS * s.records_per_step
    state: Dict[str, Any] = {}

    def train_variant(overrides: Dict[str, Any], tag: str) -> Dict[str, Any]:
        sv = dataclasses.replace(s, **overrides)
        run = work / "speed" / tag
        stream = run / "stream.jsonl"
        P.write_jsonl(stream, train[:SPEED_PROBE_STEPS * sv.records_per_step])
        cfg = trainer_config(sv, work, stream, run_dir=run, seed=42)
        cfg["training"]["logging_steps"] = 1
        _release_gpu()
        cap = PR.CaptureProducer()
        _train(cfg, cap)
        res: Dict[str, Any] = {"step_times": _read_step_times(run), "peak_gb": _peak_gpu_gb(), "state": cap.last}
        if len(res["step_times"]) < int(0.8 * SPEED_PROBE_STEPS) or cap.last is None:
            res["failed"] = f"only {len(res['step_times'])} of {SPEED_PROBE_STEPS} steps were logged (the trainer stopped early, usually because the GPU ran out of memory)"
        if cap.last is not None and "adapter" not in state:
            state["adapter"] = cap.last
        _release_gpu()
        return res

    ev_holder: Dict[str, Any] = {}
    rows = P.read_jsonl(work / "data" / "eval_sets" / "monitor.jsonl")[:SPEED_GATE_ROWS]

    def gate_variant(batch_size: int) -> Dict[str, Any]:
        if "ev" not in ev_holder:
            ev_holder["ev"] = _eval_helper(s, man["labels"])
            ev_holder["ev"].load_adapter(state["adapter"])
            ev_holder["ev"].score(rows[:32], batch_size=32)                    # warm-up, not timed
        ev = ev_holder["ev"]
        _release_gpu()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        res = ev.score(rows, batch_size=batch_size)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return {"wall_s": round(time.perf_counter() - t1, 3), "logp": res.logp, "peak_gb": _peak_gpu_gb()}

    prof = SP.run_probe(work, s, train_variant=train_variant, gate_variant=gate_variant if hw["cuda"] else (lambda bs: {}), data_ms_per_record=_data_ms_per_record(s, train), hardware=hw, log=log)
    changed = SP.apply_profile(s, prof)
    log(f"[speed] adopted speed settings: {changed or 'none (unchanged)'}; probe took {(time.time() - t0) / 60:.1f} min")
    _mark(work, "speed", {"chosen": prof.get("chosen"), "wall_s": time.time() - t0})
    return prof


def _refuse_in_v2(s: Settings, stage: str) -> None:
    if s.design == "v2":
        raise SystemExit(f"the {stage} stage does not exist in the confirmation run (design v2): its drift probe, margins and R are inherited from the first pre-registration")


def stage_probe(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    _refuse_in_v2(s, "probe")
    t_probe = time.time()
    man = _prep(work)
    ev = _eval_helper(s, man["labels"])

    def train_fn(rows, tag):
        run = work / "probe" / tag
        stream = run / "stream.jsonl"
        P.write_jsonl(stream, rows)
        cap = PR.CaptureProducer()
        _train(trainer_config(s, work, stream, run_dir=run, seed=42), cap)
        if cap.last is None:
            raise RuntimeError(f"probe {tag}: the trainer produced no adapter")
        return cap.last

    def eval_fn(state, rows):
        ev.load_adapter(state)
        return ev.score(rows, batch_size=s.gate_batch_size).accuracy

    res = PR.run_probe(work / "data", work / "probe", s, train_fn=train_fn, eval_fn=eval_fn, per_year_eval=s.probe_eval_rows, log=log)
    _mark(work, "probe", {"continue": res["continue"], "wall_s": time.time() - t_probe})
    return res


def gate_block(s: Settings, work: Path, policies: List[Dict[str, Any]], out_dir: Path, **extra) -> Dict[str, Any]:
    if s.design == "v2":
        extra = {"lagged_width_days": s.lagged_width_days, **extra}
    return {"enabled": True, "every_k_steps": s.every_k_steps, "eval_sets_dir": str(work / "data" / "eval_sets"), "out_dir": str(out_dir), "n_fresh": s.n_fresh,
            "n_fresh_max": s.n_fresh_max, "n_anchor": s.n_anchor, "alpha": s.alpha, "draws": s.draws, "multiplicity": s.multiplicity, "batch_size": s.gate_batch_size,
            "max_staleness_steps": s.max_staleness_steps, "resume": True, "save_run_state": True, "policies": policies, **extra}


def _peak_gpu_gb() -> Optional[float]:
    import torch
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None


class SegmentClock:
    """How long this process has been working on a run, kept on disk every few seconds. An attempt that is killed never reports its own time; the next one reads it here
    (``lost_s``). Closed properly, the file is removed."""

    def __init__(self, path: Path, every_s: float = 20.0) -> None:
        self.path, self.every_s, self._stop = Path(path), every_s, threading.Event()
        prev = read_json(self.path) or {}
        self.lost_s = max(0.0, float(prev.get("last", 0)) - float(prev.get("start", 0)))
        self.start = time.time()

    def _tick(self) -> None:
        with contextlib.suppress(OSError):
            atomic_write_text(self.path, json.dumps({"start": self.start, "last": time.time()}))

    def __enter__(self) -> "SegmentClock":
        def loop() -> None:
            while not self._stop.wait(self.every_s):
                self._tick()
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        if exc_type is None:
            self.path.unlink(missing_ok=True)
        else:
            self._tick()


def _run_with_meta(work: Path, s: Settings, run_dir: Path, stream_name: str, seed: int, cfg: Dict[str, Any], *, transport: str, prereg_sha: str, extra: Dict[str, Any]) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if meta.get("status") == "done":
        return meta
    meta.update({"seed": seed, "transport": transport, "prereg_sha256": prereg_sha, "config": cfg, "data_fingerprint": _data_fingerprint(work, stream_name),
                 "environment": environment(), "git_commit": git_commit(), "status": "started", "segments": meta.get("segments", []), "settings": dataclasses.asdict(s), **extra})
    meta.setdefault("train_wall_s", 0.0)
    _write_meta(meta_path, meta)
    sink = AssemblingSink()
    import trainer
    prod = trainer.LoRAProducer(cfg, producer=sink)
    with SegmentClock(run_dir / "open_segment.json") as clock:
        if clock.lost_s:                                           # the time an interrupted attempt used counts too: the GPU-hours guard must see all of it
            meta["segments"].append({"wall_s": clock.lost_s, "finished": "interrupted"})
            _write_meta(meta_path, meta)
        wall = _train(cfg, prod)
    checks = A._jsonl(run_dir / "gate" / "checks.jsonl")
    gate_wall = sum(c["wall_s"] for c in checks)
    meta["segments"].append({"wall_s": wall, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
    meta["total_wall_s"] = sum(x["wall_s"] for x in meta["segments"])
    meta["train_wall_s"] = max(meta["total_wall_s"] - gate_wall, 0.0)
    meta["gate_wall_s"] = gate_wall
    meta["peak_gpu_gb"] = _peak_gpu_gb()
    meta["published_commits_to_sink"] = sink.commits
    meta["status"] = "done"
    _write_meta(meta_path, meta)
    return meta


def stage_calibrate(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    _refuse_in_v2(s, "calibrate")
    run = work / "calibration"
    gate = gate_block(s, work, [], run / "gate", record_only=True, resume=True)
    cfg = trainer_config(s, work, work / "data" / "streams" / "calib.jsonl", run_dir=run, seed=0, gate=gate)
    _run_with_meta(work, s, run, "calib", 0, cfg, transport="in_process", prereg_sha="calibration (record-only; not under the pre-registration)", extra={"record_only": True})
    side = json.loads((work / "data" / "streams" / "calib.injections.json").read_text())
    gr = A.load_run(run)
    margins = A.calibrate_margins(gr, alpha=s.alpha, draws=min(s.draws, 2000), multiplicity=s.multiplicity, min_n=s.n_fresh)
    dmg = A.injection_damage_check(gr, side, s.every_k_steps, s.records_per_step)
    r = A.recovery_checks(gr, side, s.records_per_step, s.every_k_steps)
    out = {"margins": margins, "injection_check": dmg, "R": r, "n_checks": len(gr.checks)}
    (run / "calibration_result.json").write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    log(f"[calibrate] B margin {margins['B_anchor_only']['chosen']} ({margins['B_anchor_only']['status']}), C margin {margins['C_two_set']['chosen']} "
        f"({margins['C_two_set']['status']}), R={r}, injections reach -3 points: {dmg['all_reach']}")
    _mark(work, "calibrate", {"R": r, "injections_reach_minus_3": dmg["all_reach"]})
    return out


def _same_data_as_v1(work: Path, v1_path: Path, log=print) -> Dict[str, Any]:
    """The confirmation run must use the same raw file and the same held-out sets (fresh / anchor / monitor) as the first experiment; only the training streams (new seeds) differ."""
    mp = v1_path.parent / "data" / "prep_manifest.json"
    if not mp.is_file():
        log(f"[freeze] NOTE: {mp} is not in this checkout, so the data was NOT compared with the first experiment's")
        return {"compared": False, "reason": f"{mp} missing"}
    old, new = json.loads(mp.read_text(encoding="utf-8")), _prep(work)
    keys = ["eval_sets/anchor.jsonl", "eval_sets/fresh.jsonl", "eval_sets/monitor.jsonl", "streams/train_clean.jsonl"]
    diffs = [f"{k}: first experiment {old['files'][k]['sha256'][:12]}, now {new['files'].get(k, {}).get('sha256', 'missing')[:12]}" for k in keys
             if old["files"][k]["sha256"] != new["files"].get(k, {}).get("sha256")]
    if old["raw_sha256"] != new["raw_sha256"]:
        diffs.append(f"raw file: first experiment {old['raw_sha256'][:12]}, now {new['raw_sha256'][:12]}")
    if diffs:
        raise SystemExit("the confirmation run must use the same data as the first experiment, but:\n  - " + "\n  - ".join(diffs))
    return {"compared": True, "files": keys, "raw_sha256": new["raw_sha256"]}


def stage_freeze_v2(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    """Pre-registration of the confirmation run: margins, R and the drift probe come from the FROZEN first pre-registration (verified by its hash); seeds are new; arms F and G are added."""
    v1_path = Path(s.inherit_prereg)
    if not v1_path.is_absolute():
        v1_path = repo_root() / v1_path
    v1 = A.load_prereg(v1_path)
    SP.require_same_experiment(s, v1)
    overlap = sorted(set(s.seeds) & set(V1_SEEDS) | set(s.seeds) & set(v1.get("seeds", [])))
    if overlap:
        raise SystemExit(f"the confirmation run needs NEW seeds; {overlap} were used by the first experiment")
    data_check = _same_data_as_v1(work, v1_path, log)
    static = repo_root() / STATIC_PREREG_V2
    if not static.is_file():
        raise SystemExit(f"{STATIC_PREREG_V2} is missing: the confirmation run must be written down before it runs")
    c = v1["margins"]["C_two_set"]
    body = {"experiment": EXPERIMENT_ID_V2, "design": "v2", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "static_document": STATIC_PREREG_V2, "static_document_sha256": P.file_sha256(static),
            "inherits": {"prereg": str(s.inherit_prereg), "sha256": v1["sha256"], "what": "margins, R, drift probe (79.8% in 2012 to 46.5% in 2017), calibration; none of it is re-measured"},
            "margins": {"A_no_gate": None, "C_two_set": {**c, "inherited": True},
                        "D_fresh_only": {**v1["margins"]["D_fresh_only"], "inherited": True},
                        "F_two_set_lagged": {"m_f": c["m_f"], "m_a": c["m_a"], "anchor": "lagged", "lagged_width_days": s.lagged_width_days,
                                             "note": "the SAME margins as C; only the source of the anchor set differs"},
                        "G_two_set_wide_anchor": {"m_f": c["m_f"], "m_a": s.wide_anchor_margin, "anchor": "fixed", "exploratory": True,
                                                  "note": "anchor margin chosen after the first experiment (post hoc); descriptive only, not part of any hypothesis"}},
            "R": v1["R"], "seeds": list(s.seeds), "every_k_steps": s.every_k_steps, "records_per_step": s.records_per_step, "alpha": s.alpha, "draws": s.draws,
            "n_fresh": s.n_fresh, "n_anchor": s.n_anchor, "multiplicity": s.multiplicity, "settings": dataclasses.asdict(s), "data_check_vs_v1": data_check,
            "injection_check": v1.get("injection_check"), "calibration_caveat": v1.get("calibration_caveat"),
            "prep_manifest_sha256": P.file_sha256(work / "data" / "prep_manifest.json"), "code_commit": git_commit(),
            "design_note": "designed after seeing the first experiment's seeds 42-44; the seeds here are new, the dataset and the injected-damage windows' construction are the same",
            "primary_endpoint": "mean served accuracy over the evaluation segment, paired by check, per seed"}
    pre = A.freeze_prereg(work / "prereg.json", body)
    log(f"[freeze] confirmation pre-registration {pre['sha256'][:16]} written to {work / 'prereg.json'} (inherits {v1['sha256'][:12]})")
    _mark(work, "freeze", {"sha256": pre["sha256"]})
    return pre


def clean_schedule(work: Path, s: Settings) -> Dict[str, int]:
    """The frozen and yearly arms are scheduled from the stream itself: first promotion at the first check on/after 2014-01-01 (the models have then seen all of 2012-2013), a
    yearly update every n_eval_steps / 4 steps (2014-2017 is four years), rounded to the check interval."""
    man = _prep(work)
    first = int(man["eval_start_step"])
    year = max(s.every_k_steps, int(round(man["n_eval_steps"] / 4 / s.every_k_steps)) * s.every_k_steps)
    return {"first_at": first, "yearly_every": year}


def stage_freeze_clean(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    """Pre-registration of the clean-stream test: margins come from the frozen first pre-registration (verified by its hash); seeds are new; no probe, no calibration, no injections."""
    v1_path = Path(s.inherit_prereg)
    if not v1_path.is_absolute():
        v1_path = repo_root() / v1_path
    v1 = A.load_prereg(v1_path)
    SP.require_same_experiment(s, v1)
    used = sorted(set(s.seeds) & (set(V1_SEEDS) | set(v1.get("seeds", [])) | {45, 46, 47}))
    if used:
        raise SystemExit(f"the clean-stream test needs NEW seeds; {used} were used by an earlier experiment")
    data_check = _same_data_as_v1(work, v1_path, log)
    static = repo_root() / STATIC_PREREG_CLEAN
    if not static.is_file():
        raise SystemExit(f"{STATIC_PREREG_CLEAN} is missing: the clean-stream test must be written down before it runs")
    sch = clean_schedule(work, s)
    c = v1["margins"]["C_two_set"]
    body = {"experiment": EXPERIMENT_ID_CLEAN, "design": "clean", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "static_document": STATIC_PREREG_CLEAN,
            "static_document_sha256": P.file_sha256(static),
            "inherits": {"prereg": str(s.inherit_prereg), "sha256": v1["sha256"], "what": "margins of the gated arms; nothing is re-measured"},
            "margins": {"A_no_gate": None, "C_two_set": {**c, "inherited": True}, "D_fresh_only": {**v1["margins"]["D_fresh_only"], "inherited": True},
                        "S_frozen": {"schedule": {"first_at": sch["first_at"], "every": 0}, "note": "no evidence is used; one promotion at the first check on/after 2014-01-01, never again"},
                        "Y_yearly": {"schedule": {"first_at": sch["first_at"], "every": sch["yearly_every"]}, "note": "no evidence is used; a scheduled update about once per stream year. A shadow policy over the continually trained adapter, NOT a from-scratch retrain"}},
            "R": v1["R"], "seeds": list(s.seeds), "every_k_steps": s.every_k_steps, "records_per_step": s.records_per_step, "alpha": s.alpha, "draws": s.draws,
            "n_fresh": s.n_fresh, "n_anchor": s.n_anchor, "multiplicity": s.multiplicity, "settings": dataclasses.asdict(s), "data_check_vs_v1": data_check,
            "schedule": sch, "prep_manifest_sha256": P.file_sha256(work / "data" / "prep_manifest.json"), "clean_manifest_sha256": P.file_sha256(work / "data" / "clean_manifest.json"),
            "code_commit": git_commit(), "primary_endpoint": "mean served accuracy over the evaluation segment (2014-2017), paired by check, per seed",
            "design_note": "designed after the first two experiments; the streams contain NO injected damage, so the test asks what the gated arms never showed: does continual updating beat a frozen or scheduled model on ordinary drift"}
    pre = A.freeze_prereg(work / "prereg.json", body)
    log(f"[freeze] clean-stream pre-registration {pre['sha256'][:16]} written to {work / 'prereg.json'} (schedule {sch})")
    _mark(work, "freeze", {"sha256": pre["sha256"]})
    return pre


def stage_freeze(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    if s.design == "clean":
        return stage_freeze_clean(work, s, log)
    if s.design == "v2":
        return stage_freeze_v2(work, s, log)
    cal = json.loads((work / "calibration" / "calibration_result.json").read_text())
    static = repo_root() / STATIC_PREREG
    mg = cal["margins"]
    body = {"experiment": EXPERIMENT_ID, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "static_document": STATIC_PREREG,
            "static_document_sha256": P.file_sha256(static) if static.is_file() else "missing",
            "margins": {"A_no_gate": None, "B_anchor_only": {"m_a": mg["B_anchor_only"]["chosen"]["m_a"], "status": mg["B_anchor_only"]["status"]},
                        "C_two_set": {**mg["C_two_set"]["chosen"], "status": mg["C_two_set"]["status"]},
                        "D_fresh_only": {"m_f": mg["C_two_set"]["chosen"]["m_f"], "note": "ablation; uses C's fresh margin, not separately calibrated"}},
            "R": cal["R"], "seeds": list(s.seeds), "every_k_steps": s.every_k_steps, "records_per_step": s.records_per_step, "alpha": s.alpha, "draws": s.draws,
            "n_fresh": s.n_fresh, "n_anchor": s.n_anchor, "multiplicity": s.multiplicity, "settings": dataclasses.asdict(s),
            "injection_check": cal["injection_check"], "calibration_caveat": mg["caveat"], "prep_manifest_sha256": P.file_sha256(work / "data" / "prep_manifest.json"),
            "code_commit": git_commit(), "primary_endpoint": "mean served accuracy over the evaluation segment, paired by check, per seed"}
    pre = A.freeze_prereg(work / "prereg.json", body)
    log(f"[freeze] pre-registration {pre['sha256'][:16]} written to {work / 'prereg.json'}")
    _mark(work, "freeze", {"sha256": pre["sha256"]})
    return pre


EXPLORATORY_ANCHOR_MARGINS = (0.05, 0.10)


def arm_policies(pre: Dict[str, Any], ablation_d: bool, exploratory: bool = False) -> List[Dict[str, Any]]:
    m = pre["margins"]
    if pre.get("design") == "clean":
        sc = m["S_frozen"]["schedule"], m["Y_yearly"]["schedule"]
        return [{"name": "A_no_gate", "type": "publish_all", "publish": True},
                {"name": "C_two_set", "type": "two_set", "m_f": m["C_two_set"]["m_f"], "m_a": m["C_two_set"]["m_a"]},
                {"name": "D_fresh_only", "type": "fresh_only", "m_f": m["D_fresh_only"]["m_f"], "m_a": m["D_fresh_only"]["m_f"]},
                {"name": "S_frozen", "type": "schedule", "first_at": sc[0]["first_at"], "every": sc[0]["every"]},
                {"name": "Y_yearly", "type": "schedule", "first_at": sc[1]["first_at"], "every": sc[1]["every"]}]
    if pre.get("design") == "v2":        # A, C (first experiment's rule, for reference), D, F (moving recent-past anchor: the arm under test), G (exploratory wide margin)
        pol = [{"name": "A_no_gate", "type": "publish_all", "publish": True},
               {"name": "C_two_set", "type": "two_set", "m_f": m["C_two_set"]["m_f"], "m_a": m["C_two_set"]["m_a"]}]
        if ablation_d:
            pol.append({"name": "D_fresh_only", "type": "fresh_only", "m_f": m["D_fresh_only"]["m_f"], "m_a": m["D_fresh_only"]["m_f"]})
        pol += [{"name": "F_two_set_lagged", "type": "two_set", "anchor": "lagged", "m_f": m["F_two_set_lagged"]["m_f"], "m_a": m["F_two_set_lagged"]["m_a"]},
                {"name": "G_two_set_wide_anchor", "type": "two_set", "m_f": m["G_two_set_wide_anchor"]["m_f"], "m_a": m["G_two_set_wide_anchor"]["m_a"]}]
        return pol
    pol = [{"name": "A_no_gate", "type": "publish_all", "publish": True},
           {"name": "B_anchor_only", "type": "anchor_only", "m_a": m["B_anchor_only"]["m_a"], "m_f": m["B_anchor_only"]["m_a"]},
           {"name": "C_two_set", "type": "two_set", "m_f": m["C_two_set"]["m_f"], "m_a": m["C_two_set"]["m_a"]}]
    if ablation_d:
        pol.append({"name": "D_fresh_only", "type": "fresh_only", "m_f": m["D_fresh_only"]["m_f"], "m_a": m["D_fresh_only"]["m_f"]})
    if exploratory:        # chosen AFTER the main results (post-hoc): shadow policies, never published, never part of the pre-registered comparison
        pol += [{"name": f"E{i + 1}_two_set_anchor_{ma}", "type": "two_set", "m_f": m["C_two_set"]["m_f"], "m_a": ma} for i, ma in enumerate(EXPLORATORY_ANCHOR_MARGINS)]
    return pol


def stage_main(work: Path, s: Settings, seed: int, log=print) -> Dict[str, Any]:
    pre = A.load_prereg(work / "prereg.json")
    SP.require_same_experiment(s, pre, seed=seed)
    run = work / "runs" / f"seed_{seed}"
    gate = gate_block(s, work, arm_policies(pre, s.ablation_d), run / "gate")
    cfg = trainer_config(s, work, stream_path(work, s, seed), run_dir=run, seed=seed, gate=gate)
    meta = _run_with_meta(work, s, run, stream_name(s, seed), seed, cfg, transport="in_process", prereg_sha=pre["sha256"], extra={"arms": [p["name"] for p in gate["policies"]]})
    log(f"[main] seed {seed} done: wall {meta['total_wall_s'] / 60:.1f} min, gate {meta['gate_wall_s'] / 60:.1f} min, peak GPU {meta.get('peak_gpu_gb')} GB")
    _mark(work, f"main_seed{seed}")
    return meta


def stage_kafka(work: Path, s: Settings, seed: int, ls: Any = None, log=print) -> Dict[str, Any]:
    """Arm C through a REAL broker: producer.py -> Kafka -> trainer.py (gate) -> Kafka -> inference.py, with a client asking for answers throughout.
    The other arms run as shadow policies on the same candidates. Raw files and the verdict go to ``<work>/kafka/seed_<seed>`` (see LIVE_REPORT.md)."""
    from infinitune.streaming import kafka_live as KL
    ls = ls or KL.LiveSettings()
    pre = A.load_prereg(work / "prereg.json")
    SP.require_same_experiment(s, pre, seed=seed)
    run = work / "kafka" / f"seed_{seed}"
    meta_path = run / "run_meta.json"
    if meta_path.is_file() and json.loads(meta_path.read_text()).get("status") == "done":
        log(f"[kafka] seed {seed} already finished: {meta_path}")
        return json.loads(meta_path.read_text())
    stream = stream_path(work, s, seed)
    n_rows = sum(1 for ln in stream.open(encoding="utf-8") if ln.strip())
    gate = gate_block(s, work, arm_policies(pre, s.ablation_d, exploratory=s.exploratory_arms), run / "gate")
    base = trainer_config(s, work, stream, run_dir=run, seed=seed, gate=gate)
    t_start = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        info = KL.run_live(work, run, base, stream, settings=ls, device=s.device, prompt_template=s.prompt_template, log=log)
    except KL.LiveError as exc:
        run.mkdir(parents=True, exist_ok=True)
        _write_meta(meta_path, {"status": "failed", "error": str(exc)[-4000:], "started": t_start, "seed": seed, "transport": "kafka"})
        raise
    verdict = KL.verify_live(run, publisher=ls.publisher, expected_training_records=n_rows)
    topic_ok = info["training_topic_records"] == n_rows + 2        # the rows, the producer's verification message and its end-of-stream marker
    verdict["checks"].append({"id": "V7b", "ok": topic_ok, "what": "the training topic holds every stream row plus the two control messages",
                              "records_on_topic": info["training_topic_records"], "expected": n_rows + 2})
    verdict["passed"] = all(c["ok"] for c in verdict["checks"])
    ref = work / "runs" / f"seed_{seed}"
    equivalence = KL.compare_with_in_process(run, ref) if (ref / "run_meta.json").is_file() and json.loads((ref / "run_meta.json").read_text()).get("status") == "done" else None
    c_quality: Any
    all_policies: Dict[str, Any] = {}
    try:
        side = json.loads(sidecar_path(work, s, seed).read_text())
        gr = A.load_run(run)
        n_labels = len(_prep(work)["labels"])
        c_quality = A.arm_metrics(gr, ls.publisher, side, pre["R"], s.every_k_steps, s.records_per_step, n_labels)
        for pol in sorted({d["policy"] for d in gr.decisions if d.get("policy") not in (None, "record_only")}):
            m = c_quality if pol == ls.publisher else A.arm_metrics(gr, pol, side, pre["R"], s.every_k_steps, s.records_per_step, n_labels)
            all_policies[pol] = {k: m[k] for k in ("n_checks", "mean_served_acc", "mean_served_acc_in_tainted_spans", "mean_served_acc_outside_tainted_spans", "promotions", "refusals",
                                                   "false_promotions", "false_refusals", "damage_exposure_checks", "steps_since_promotion_max")}
    except (A.AnalysisError, KeyError, ValueError, OSError) as exc:      # recorded in the report, never hidden
        c_quality = {"unavailable": f"{type(exc).__name__}: {exc}"}
    meta = {"seed": seed, "transport": "kafka", "prereg_sha256": pre["sha256"], "config": __import__("yaml").safe_load(Path(info["config_path"]).read_text()),
            "data_fingerprint": _data_fingerprint(work, stream_name(s, seed)), "environment": environment(), "git_commit": git_commit(), "status": "done",
            "segments": [{"wall_s": info["wall_s"], "finished": time.strftime("%Y-%m-%d %H:%M:%S")}], "total_wall_s": info["wall_s"], "train_wall_s": info["train_wall_s"],
            "settings": dataclasses.asdict(s), "live": info, "started": t_start, "verification_passed": verdict["passed"], "publisher": ls.publisher}
    (run / "live" / "verification.json").write_text(json.dumps({"verdict": verdict, "equivalence_with_in_process": equivalence, "publisher_quality": c_quality, "all_policies": all_policies}, indent=1, default=str), encoding="utf-8")
    (run / "LIVE_REPORT.md").write_text(render_live_report(seed, pre, meta, verdict, equivalence, c_quality, all_policies), encoding="utf-8")
    if ls.publisher != KL.PUBLISHER:         # a run made for the propagation test: time every promotion (infinitune/credibility/propagation.py)
        from infinitune.credibility import propagation as PG
        pg = PG.run(run / "live", run / "propagation", label=f"seed {seed}, publisher {ls.publisher}")
        log(f"[kafka] propagation over {pg.get('n_promotions')} promotions: {'PASS' if pg.get('passed') else 'FAIL'}; report {run / 'propagation' / 'report.md'}")
    log(f"[kafka] seed {seed}: verification {'PASSED' if verdict['passed'] else 'FAILED'} ({sum(c['ok'] for c in verdict['checks'])}/{len(verdict['checks'])} checks); report {run / 'LIVE_REPORT.md'}")
    _write_meta(meta_path, meta)                                  # last: status done means every report above is written
    _mark(work, f"kafka_seed{seed}", {"passed": verdict["passed"]})
    return meta


def _policy_table(all_policies: Dict[str, Any]) -> List[str]:
    if not all_policies:
        return ["NOT AVAILABLE."]
    L = ["| policy | served accuracy % (mean over checks) | in damaged spans | outside | promoted | refused | harmful promoted | improving refused | exposure checks | longest stale (steps) |", "|---|---|---|---|---|---|---|---|---|---|"]
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}"
    for pol, m in all_policies.items():
        fp, fr = m["false_promotions"], m["false_refusals"]
        L.append(f"| {pol}{' (exploratory, chosen after the main results; never published)' if pol.startswith('E') else ''} | {pct(m['mean_served_acc'])} | {pct(m['mean_served_acc_in_tainted_spans'])} | {pct(m['mean_served_acc_outside_tainted_spans'])} | "
                 f"{m['promotions']} | {m['refusals']} | {fp['k']}/{fp['n']} | {fr['k']}/{fr['n']} | {m['damage_exposure_checks']} | {m['steps_since_promotion_max']} |")
    return L


def render_live_report(seed: int, pre: Dict[str, Any], meta: Dict[str, Any], verdict: Dict[str, Any], eq: Optional[Dict[str, Any]], quality: Dict[str, Any], all_policies: Optional[Dict[str, Any]] = None) -> str:
    L = [f"# Live run through a real Kafka broker, seed {seed}", "", f"Transport: **kafka** (broker {meta['live']['bootstrap']}, topics `{meta['live']['topics'][0]}` and `{meta['live']['topics'][1]}`). "
         f"Publishing policy: **{meta['publisher']}** (the other policies are shadow policies over the same candidates). Pre-registration `{pre['sha256'][:16]}`, code {meta['git_commit']}.", "",
         f"Verdict: **{'PASSED' if verdict['passed'] else 'FAILED'}**. Client answers received: {verdict['answers']} ({meta['live']['client_errors']} failed requests). "
         f"Versions served, in order: {', '.join(verdict['served_versions']) or 'none'}. Approved: {len(verdict['approved'])}. Refused: {len(verdict['refused'])}.", "", "## Checks", ""]
    for c in verdict["checks"]:
        ev = {k: v for k, v in c.items() if k not in ("id", "ok", "what")}
        L.append(f"- **{c['id']}** {'PASS' if c['ok'] else 'FAIL'}: {c['what']}. `{json.dumps(ev, default=str)[:600]}`")
    L += ["", "## Agreement with the in-process run of the same seed", ""]
    if eq is None:
        L.append("NOT RUN: there is no finished in-process run of this seed in this work folder.")
    else:
        L += [f"- Gate decisions compared: {eq['decisions_compared']}; identical: {eq['decisions_identical']}; different: {len(eq['differences'])}.",
              f"- Candidate adapter digests compared: {eq['candidate_digests_compared']}; bit-identical: {eq['candidate_digests_identical']}.", f"- {eq['note']}"]
        for d in eq["differences"][:40]:
            L.append(f"  - {json.dumps(d)}")
    L += ["", "## Every policy's served accuracy in this run (monitor set; one training run, so one seed; the shadow policies only decided, only the publishing policy sent adapters)", ""] + _policy_table(all_policies or {})
    L += ["", "## Publishing policy's served accuracy in this run (monitor set; from this run's own gate files)", "", "```", json.dumps({k: v for k, v in quality.items() if k != "series"}, indent=1, default=str)[:3000], "```", "",
          f"Timing: whole run {meta['total_wall_s'] / 60:.1f} min, trainer {meta['train_wall_s'] / 60:.1f} min. Raw files: `live/client.jsonl` (every answer), `live/topic_frames.json` (every frame on the weights topic), "
          "`live/adapter_final.json`, `live/adapter_history.json`, `live/metrics_final.json`, `live/server.log`, `live/trainer.log`, `live/producer.log`, `live/live_config.yaml`."]
    return "\n".join(L)


def stage_analyze(work: Path, s: Settings, log=print) -> Dict[str, Any]:
    pre = A.load_prereg(work / "prereg.json")
    man = _prep(work)
    runs, sidecars = {}, {}
    for seed in s.seeds:
        d = work / "runs" / f"seed_{seed}"
        if (d / "run_meta.json").is_file() and json.loads((d / "run_meta.json").read_text()).get("status") == "done":
            runs[seed] = d
            sidecars[seed] = json.loads((work / "data" / "streams" / f"main_seed{seed}.injections.json").read_text())
    out = work / "results"
    out.mkdir(parents=True, exist_ok=True)
    res = A.analyze(runs, pre, sidecars, n_labels=len(man["labels"]), every_k=s.every_k_steps, rps=s.records_per_step)
    table = A.render_table(res)
    fig = A.plot_served(res, out / "served_accuracy.png", sidecars) if res["included_seeds"] else None
    sens = {seed: A.pair_sensitivity(A.load_run(runs[seed]), pre) for seed in res["included_seeds"]}
    (out / "results.json").write_text(json.dumps({**res, "pair_sensitivity": sens}, indent=1, sort_keys=True, default=str), encoding="utf-8")
    (out / "summary_table.md").write_text(table, encoding="utf-8")
    (out / "margin_sweep.md").write_text(A.render_margin_sweep(sens), encoding="utf-8")
    (out / "RESULTS.md").write_text(render_results(work, pre, res, table, sens, fig), encoding="utf-8")
    log(table)
    _mark(work, "analyze")
    return res


def render_results(work: Path, pre: Dict[str, Any], res: Dict[str, Any], table: str, sens: Dict[Any, Any], fig: Optional[str]) -> str:
    probe_p, cal_p = work / "probe" / "PROBE_REPORT.md", work / "calibration" / "calibration_result.json"
    v2 = pre.get("design") == "v2"
    L = ["# " + ("Confirmation run with a moving anchor: results" if v2 else "Promotion gate in the live stream: results"), "", "Status key: **MEASURED** = produced by a real run whose files are in this folder; **NOT RUN** = no data exists. "
         "Nothing here is estimated.", "", f"- Pre-registration `{pre['sha256']}` (frozen {pre['frozen_at']}, code {pre['code_commit']})",
         f"- Transport of the quality runs: **{', '.join(res['transport']) or 'none'}**. A number is only called \"via Kafka\" when the run's transport is `kafka`.", ""]
    if v2:
        L += ["## Drift probe, calibration and R: inherited, NOT re-measured here", "", f"- Taken from the frozen first pre-registration `{pre['inherits']['sha256']}` ({pre['inherits']['prereg']}): "
              f"margins C = {pre['margins']['C_two_set']['m_f']} / {pre['margins']['C_two_set']['m_a']}, R = {pre['R']} checks.",
              f"- Same data as the first experiment: {pre['data_check_vs_v1'].get('compared')}", ""]
    else:
        L += ["## Drift probe: " + ("MEASURED" if probe_p.is_file() else "NOT RUN"), "", probe_p.read_text() if probe_p.is_file() else "", ""]
    if cal_p.is_file() and not v2:
        cal = json.loads(cal_p.read_text())
        L += ["## Calibration (record-only, 2012-2013, seed 0): MEASURED", "", f"- B margin: {cal['margins']['B_anchor_only']['chosen']} ({cal['margins']['B_anchor_only']['status']}); "
              f"C margins: {cal['margins']['C_two_set']['chosen']} ({cal['margins']['C_two_set']['status']}); R = {cal['R']} checks.",
              f"- {cal['margins']['caveat']}", f"- Injections reach -3 points on a candidate: **{cal['injection_check']['all_reach']}** "
              f"({[(w['kind'], w['worst_delta_E']) for w in cal['injection_check']['windows']]}).", ""]
    L += ["## Main experiment: " + ("MEASURED" if res["included_seeds"] else "NOT RUN"), "", table, ""]
    if res["excluded_seeds"]:
        L += ["**Excluded seeds (no metric computed):** " + json.dumps(res["excluded_seeds"]), ""]
    if fig:
        L += ["![served accuracy over time](served_accuracy.png)", ""]
    if res["paired_diffs"]:
        L += ["### Paired differences in served accuracy (mean over evaluation checks, row-level bootstrap 95% interval; test-sample noise only)", ""]
        for seed, d in res["paired_diffs"].items():
            for k, v in d.items():
                if v["mean_diff"] is not None:
                    L.append(f"- seed {seed}, {k}: {100 * v['mean_diff']:+.2f} points [{100 * v['lo']:+.2f}, {100 * v['hi']:+.2f}] over {v['n_checks']} checks")
        L.append("")
    if sens:
        L += ["### Pair-level margin sensitivity (not a counterfactual path): promotions of harmful / improving candidate-vs-incumbent pairs", "", "```", json.dumps(sens, indent=1, default=str)[:6000], "```", ""]
    if v2:
        L += ["## Limits", "", "- The design (arm F, the margins of G) was made after seeing the first experiment's seeds 42-44; these seeds (new) test it, the dataset is the same one.",
              "- Arm G's anchor margin was chosen after the first experiment: it is descriptive only and carries no hypothesis.",
              "- Intervals cover test-sample noise only; training variance is shown by the individual seeds (three), never averaged into a confidence interval.",
              "- Arms C, D, F and G are shadow policies over the candidates of one training run per seed; only arm A's adapters were sent (to an in-process receiver). This is NOT a Kafka run.",
              "- The dataset licence sources disagree (Wild-Time README: CC0; Hugging Face mirror: cc-by-4.0)."]
        return "\n".join(L)
    L += ["## Limits", "", "- Intervals cover test-sample noise only; training variance is shown by the individual seeds (three), never averaged into a confidence interval.",
          "- Margins were chosen on a small calibration sample (stated above) by one rule for every arm.", "- Arms B, C and D are shadow policies over the candidates of one training run per seed; "
          "only the publishing policy's adapters were sent (to an in-process receiver that verified every frame).", "- The dataset licence sources disagree (Wild-Time README: CC0; Hugging Face mirror: cc-by-4.0)."]
    return "\n".join(L)


def approved_ceiling_h(s: Settings) -> float:
    """The GPU-hour ceiling in force: the settings' own, or the larger figure the requester approved in writing (env INFINITUNE_BUDGET_APPROVED_H, set by the notebook)."""
    raw = os.environ.get("INFINITUNE_BUDGET_APPROVED_H", "").strip()
    try:
        return max(s.max_gpu_hours, float(raw)) if raw else s.max_gpu_hours
    except ValueError:
        raise SystemExit(f"INFINITUNE_BUDGET_APPROVED_H={raw!r} is not a number of hours")


def estimate_hours(work: Path, s: Settings) -> Dict[str, Any]:
    """Predict the GPU time of the main runs from the measured speed of the calibration run (same model, same settings): per-step training time and per-check gate time.
    Spent so far = probe + calibration. The gate cost of the main runs is taken 30% above the calibration's (four policies keep four incumbents to score)."""
    man = _prep(work)
    cal = work / "calibration"
    meta = json.loads((cal / "run_meta.json").read_text())
    checks = A._jsonl(cal / "gate" / "checks.jsonl")
    steps_cal = max((c["step"] for c in checks), default=0)
    if steps_cal <= 0 or not checks:
        raise RuntimeError("the calibration run has no gate checks, so no speed has been measured")
    gate_per_check = meta["gate_wall_s"] / len(checks)
    train_per_step = meta["train_wall_s"] / steps_cal
    per_seed = []
    for seed in s.seeds:
        rows = man["files"][f"streams/main_seed{seed}.jsonl"]["rows"]
        steps = rows / s.records_per_step
        per_seed.append(steps * train_per_step + (steps / s.every_k_steps) * gate_per_check * 1.3)
    probe_p = work / "stages" / "probe.done"
    probe_wall = json.loads(probe_p.read_text()).get("wall_s", 0.0) if probe_p.is_file() else 0.0
    spent = probe_wall + meta["total_wall_s"]
    remaining = sum(w for seed, w in zip(s.seeds, per_seed) if not _stage_done(work, f"main_seed{seed}"))
    kafka_run = per_seed[0] * 1.1 if per_seed else 0.0           # the optional live run through a broker takes about one more seed
    total = (spent + remaining + kafka_run) / 3600.0
    campaign = (spent + remaining) / 3600.0               # what THIS campaign (probe, calibration, all main seeds) costs; the Kafka run is a separate campaign the requester starts on purpose
    ceiling = approved_ceiling_h(s)
    return {"kafka_run_allowance_h": kafka_run / 3600.0, "spent_h": spent / 3600.0, "remaining_main_h": remaining / 3600.0, "predicted_total_h": total, "predicted_this_campaign_h": campaign,
            "per_seed_h": [w / 3600.0 for w in per_seed], "train_s_per_step": train_per_step, "gate_s_per_check": gate_per_check, "ceiling_h": ceiling, "within_ceiling": campaign <= ceiling}


def v2_budget(work: Path, s: Settings) -> Dict[str, Any]:
    """Budget guard of the confirmation run, judged after the FIRST seed has run: predicted total = set-up overhead + seeds x the first seed's measured wall time.
    The ceiling is the setting ``max_gpu_hours`` (the figure the requester approved); no environment variable or flag raises it."""
    first = next((sd for sd in s.seeds if _stage_done(work, f"main_seed{sd}")), None)
    if first is None:
        raise RuntimeError("no seed has finished yet, so no speed has been measured")
    meta = json.loads((work / "runs" / f"seed_{first}" / "run_meta.json").read_text())
    per_seed_h = meta["total_wall_s"] / 3600.0
    done = [sd for sd in s.seeds if _stage_done(work, f"main_seed{sd}")]
    predicted = V2_OVERHEAD_H + len(list(s.seeds)) * per_seed_h
    return {"first_seed": first, "first_seed_h": per_seed_h, "seeds": list(s.seeds), "seeds_done": done, "overhead_h": V2_OVERHEAD_H, "predicted_total_h": predicted, "ceiling_h": s.max_gpu_hours,
            "within_ceiling": predicted <= s.max_gpu_hours}


def stage_all_v2(work: Path, raw: Optional[Path], s: Settings, log=print) -> int:
    """The confirmation run: prepare (same data, new seeds), preflight, speed probe, pre-registration inheriting the first experiment's margins, the seeds, the analysis."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "EXPERIMENT.txt").write_text("v2\n", encoding="utf-8")
    if not _stage_done(work, "prepare"):
        if raw is None:
            raise SystemExit("--raw is required for the first run (the downloaded HuffPost file)")
        stage_prepare(work, raw, s, log)
        _mark(work, "prepare")
    if not _stage_done(work, "preflight"):
        pf = stage_preflight(work, s, log)
        if not pf["ok"]:
            log("[all] STOPPED by the preflight: " + "; ".join(f"{c['check']}: {c['detail']}" for c in pf["checks"] if not c["ok"]))
            return FAILED_PREFLIGHT
    if s.speed == "auto":
        if not _stage_done(work, "speed") and not _stage_done(work, "freeze"):
            stage_speed(work, s, log)
        else:
            prof = SP.load_profile(work)
            if prof:
                SP.apply_profile(s, prof)
    if not _stage_done(work, "freeze"):
        stage_freeze_v2(work, s, log)
    for i, seed in enumerate(s.seeds):
        if not _stage_done(work, f"main_seed{seed}"):
            stage_main(work, s, seed, log)
        if i == 0:
            b = v2_budget(work, s)
            (work / "budget_estimate.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
            log(f"[all] the first seed took {b['first_seed_h']:.2f} h; predicted total for {len(b['seeds'])} seeds incl. {b['overhead_h']} h set-up: {b['predicted_total_h']:.2f} h; approved ceiling {b['ceiling_h']} h.")
            if not b["within_ceiling"]:
                log("[all] STOPPED: the predicted GPU time is above the approved ceiling. Report these numbers to the requester; nothing more was run. "
                    f"After approval set the confirmation run's GPU-hours setting in the notebook to at least {b['predicted_total_h']:.1f}.")
                (work / "STOPPED_BUDGET.txt").write_text(json.dumps(b, indent=2), encoding="utf-8")
                return STOPPED_BUDGET
    stage_analyze(work, s, log)
    return 0


def stage_all_clean(work: Path, raw: Optional[Path], s: Settings, log=print) -> int:
    """The clean-stream test: prepare (same data, new seeds), clean streams, preflight, pre-registration inheriting the margins, the seeds (with the budget guard after the first), the analysis."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "EXPERIMENT.txt").write_text("clean\n", encoding="utf-8")
    if not _stage_done(work, "prepare"):
        if raw is None:
            raise SystemExit("--raw is required for the first run (the downloaded HuffPost file)")
        stage_prepare(work, raw, s, log)
        _mark(work, "prepare")
    if not _stage_done(work, "clean_streams"):
        stage_clean_streams(work, s, log)
        _mark(work, "clean_streams")
    verify_clean_streams(work)
    if not _stage_done(work, "preflight"):
        pf = stage_preflight(work, s, log)
        if not pf["ok"]:
            log("[all] STOPPED by the preflight: " + "; ".join(f"{c['check']}: {c['detail']}" for c in pf["checks"] if not c["ok"]))
            return FAILED_PREFLIGHT
    if s.speed == "auto":
        if not _stage_done(work, "speed") and not _stage_done(work, "freeze"):
            stage_speed(work, s, log)
        else:
            prof = SP.load_profile(work)
            if prof:
                SP.apply_profile(s, prof)
    if not _stage_done(work, "freeze"):
        stage_freeze_clean(work, s, log)
    for i, seed in enumerate(s.seeds):
        if not _stage_done(work, f"main_seed{seed}"):
            stage_main(work, s, seed, log)
        if i == 0:
            b = v2_budget(work, s)
            (work / "budget_estimate.json").write_text(json.dumps(b, indent=2), encoding="utf-8")
            log(f"[all] the first seed took {b['first_seed_h']:.2f} h; predicted total for {len(b['seeds'])} seeds incl. {b['overhead_h']} h set-up: {b['predicted_total_h']:.2f} h; approved ceiling {b['ceiling_h']} h.")
            if not b["within_ceiling"]:
                log("[all] STOPPED: the predicted GPU time is above the approved ceiling. Report these numbers to the requester; nothing more was run.")
                (work / "STOPPED_BUDGET.txt").write_text(json.dumps(b, indent=2), encoding="utf-8")
                return STOPPED_BUDGET
    from infinitune.credibility import clean_stream as CS
    CS.analyze_work(work, s, log)
    return 0


def stage_all(work: Path, raw: Optional[Path], s: Settings, log=print) -> int:
    if s.design == "clean":
        return stage_all_clean(work, raw, s, log)
    if s.design == "v2":
        return stage_all_v2(work, raw, s, log)
    work.mkdir(parents=True, exist_ok=True)
    if not _stage_done(work, "prepare"):
        if raw is None:
            raise SystemExit("--raw is required for the first run (the downloaded HuffPost file)")
        stage_prepare(work, raw, s, log)
        _mark(work, "prepare")
    if not _stage_done(work, "preflight"):
        pf = stage_preflight(work, s, log)
        if not pf["ok"]:
            log("[all] STOPPED by the preflight: " + "; ".join(f"{c['check']}: {c['detail']}" for c in pf["checks"] if not c["ok"]))
            return FAILED_PREFLIGHT
    if s.speed == "auto":
        if not _stage_done(work, "speed") and not _stage_done(work, "freeze"):          # once the experiment is registered, a late probe would only cost time (the Kafka stage measures its own)
            stage_speed(work, s, log)
        else:
            prof = SP.load_profile(work)
            if prof:
                SP.apply_profile(s, prof)
    if not _stage_done(work, "probe"):
        res = stage_probe(work, s, log)
    else:
        res = json.loads((work / "probe" / "probe_summary.json").read_text())
    if not res["continue"]:
        log("[all] STOPPED by the pre-declared probe rule. " + res["decision"])
        (work / "STOPPED_AFTER_PROBE.txt").write_text(json.dumps(res, indent=2))
        return STOPPED
    if not _stage_done(work, "calibrate"):
        stage_calibrate(work, s, log)
    if not _stage_done(work, "freeze"):
        stage_freeze(work, s, log)
    est = estimate_hours(work, s)
    (work / "budget_estimate.json").write_text(json.dumps(est, indent=2), encoding="utf-8")
    log(f"[all] measured speed: {est['train_s_per_step']:.2f} s/step training, {est['gate_s_per_check']:.1f} s/gate check. Predicted total {est['predicted_total_h']:.2f} h incl. {est['kafka_run_allowance_h']:.2f} h for the live Kafka run "
        f"(spent {est['spent_h']:.2f} h, main runs {est['remaining_main_h']:.2f} h still to run). This campaign: {est['predicted_this_campaign_h']:.2f} h; the Kafka run is separate. Approved ceiling {est['ceiling_h']} h.")
    if not est["within_ceiling"] and not os.environ.get("INFINITUNE_BUDGET_APPROVED"):
        log("[all] STOPPED: the predicted GPU time of this campaign is above the approved ceiling. Report these numbers to the requester; after approval set GATE_STREAM_APPROVED_GPU_HOURS in the notebook "
            f"to at least {est['predicted_this_campaign_h']:.1f} (it is passed on as INFINITUNE_BUDGET_APPROVED_H).")
        (work / "STOPPED_BUDGET.txt").write_text(json.dumps(est, indent=2), encoding="utf-8")
        return STOPPED_BUDGET
    for seed in s.seeds:
        if not _stage_done(work, f"main_seed{seed}"):
            stage_main(work, s, seed, log)
    stage_analyze(work, s, log)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["prepare", "preflight", "speed", "probe", "calibrate", "freeze", "main", "analyze", "all", "kafka"])
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--raw")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--kafka-port", type=int, default=9092, help="kafka stage: broker port (an existing broker there is reused)")
    ap.add_argument("--kafka-home", help="kafka stage: an existing Kafka install (default: look in /content and the cache, else download Kafka 3.9.0)")
    ap.add_argument("--server-port", type=int, default=8000, help="kafka stage: inference server port")
    ap.add_argument("--client-interval", type=float, default=1.0, help="kafka stage: seconds between answers requested from the server")
    ap.add_argument("--publisher", help="kafka stage: the policy whose approved versions are published (default C_two_set; the clean-stream test uses A_no_gate)")
    ap.add_argument("--settings-json", help="JSON file overriding Settings fields (used by smoke tests)")
    a = ap.parse_args(argv)
    s = Settings()
    if a.settings_json:
        for k, v in json.loads(Path(a.settings_json).read_text()).items():
            if not hasattr(s, k):
                raise SystemExit(f"unknown setting {k!r}")
            setattr(s, k, v)
    work = Path(a.workdir)
    if s.speed == "auto" and a.stage not in ("all", "speed") and (work / "speed" / "speed_profile.json").is_file():
        applied = SP.apply_profile(s, SP.load_profile(work) or {})
        print(f"[speed] using the speed settings measured on this machine: {applied or 'none changed'}", flush=True)
    if a.stage == "all":
        return stage_all(work, Path(a.raw) if a.raw else None, s)
    if a.stage == "prepare":
        stage_prepare(work, Path(a.raw), s)
        _mark(work, "prepare")
    elif a.stage == "preflight":
        return 0 if stage_preflight(work, s)["ok"] else FAILED_PREFLIGHT
    elif a.stage == "speed":
        if s.speed != "auto":
            raise SystemExit('the speed stage needs the setting speed="auto"')
        stage_speed(work, s)
    elif a.stage == "probe":
        stage_probe(work, s)
    elif a.stage == "calibrate":
        stage_calibrate(work, s)
    elif a.stage == "freeze":
        stage_freeze(work, s)
    elif a.stage == "main":
        for seed in ([a.seed] if a.seed is not None else s.seeds):
            stage_main(work, s, seed)
    elif a.stage == "analyze":
        stage_analyze(work, s)
    elif a.stage == "kafka":
        from infinitune.streaming import kafka_live as KL
        ls = KL.LiveSettings(kafka_port=a.kafka_port, server_port=a.server_port, client_interval_s=a.client_interval, kafka_home=a.kafka_home,
                             publisher=a.publisher or ("A_no_gate" if s.design == "clean" else KL.PUBLISHER))
        try:
            for seed in ([a.seed] if a.seed is not None else [s.seeds[0]]):
                meta = stage_kafka(work, s, seed, ls)
                if not meta.get("verification_passed"):
                    return 5
        except KL.LiveError as exc:
            print(f"[kafka] FAILED: {exc}", flush=True)
            return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
