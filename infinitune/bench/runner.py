"""Run one benchmark preset end to end: data -> fit check -> train -> generate on held-out rows (tuned and base) -> score -> report."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from infinitune.bench import tasks as T
from infinitune.bench.generate import generate_texts
from infinitune.bench.presets import Preset, apply_overrides, build_config, get_preset, quick_variant
from infinitune.fsio import atomic_write_text, read_json
from infinitune.provenance import Provenance, STATUS_ERROR, STATUS_OK

RESULT_VERSION = 2          # 2: adds config, environment, data fingerprints and the few-shot base baseline; a version-1 result is not reused


def _say(msg: str) -> None:
    print(f"[bench {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _paired(base_scores: List[float], tuned_scores: List[float], higher_is_better: bool = True) -> Optional[Dict[str, Any]]:
    from infinitune.eval.stats import paired_bootstrap_diff
    r = paired_bootstrap_diff(base_scores, tuned_scores, draws=2000, seed=0)
    if r is None:
        return None
    out = {"delta_tuned_minus_base": r["delta"], "ci95": r["ci95"], "n": r["n"], "higher_is_better": higher_is_better}
    binary = set(base_scores) | set(tuned_scores) <= {0.0, 1.0}
    if binary:
        from infinitune.eval.stats import mcnemar_exact
        out.update({"tuned_only_correct": r["b_only"], "base_only_correct": r["a_only"], "mcnemar_exact_p_two_sided": mcnemar_exact(r["b_only"], r["a_only"])})
    return out


def _row_losses(net, tok, cfg, rows, device) -> List[float]:
    import torch
    from infinitune.data.templates import TemplateEngine
    from infinitune.train.objectives import get_objective
    mdl, oc = cfg["model"], cfg["objective"]
    engine = TemplateEngine(tok, max_seq_length=mdl["max_seq_length"], label_masking=oc["label_masking"], truncation_side=oc["truncation_side"])
    obj = get_objective("sft", response_only=oc["response_only_logits"])
    obj.pad_id = tok.pad_token_id
    out = []
    net.eval()
    with torch.no_grad():
        for r in rows:
            b = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in obj.collate([obj.encode(engine, r)]).items()}
            out.append(float(obj.loss(net, b)))
    return out


def _context_limit(net) -> Optional[int]:
    """The model's maximum context length, if it declares one (distilgpt2 and gpt2-medium: 1024)."""
    base = getattr(net, "base_model", None)
    for obj in (net, base, getattr(base, "model", None)):
        c = getattr(obj, "config", None)
        for k in ("max_position_embeddings", "n_positions"):
            v = getattr(c, k, None)
            if isinstance(v, int):
                return v
    return None


def _evaluate(net, tok, p: Preset, cfg, rows, device, label: str, gen_batch: int, prefix: str = "", cache_dir: Optional[Path] = None, weights_id: str = "") -> Dict[str, Any]:
    """Score ``net`` (adapter on or off, decided by the caller) on the held-out rows. ``prefix`` is the few-shot text put in front of every prompt (base baseline only)."""
    t0 = time.perf_counter()
    gen_info: Dict[str, Any] = {}
    if p.task == "alpaca":
        losses = _row_losses(net, tok, cfg, rows, device)
        primary, per_row, metrics = T.score_alpaca(losses)
        outputs = raw_outputs = None
    else:
        bodies = [r["prompt"] if "prompt" in r else (f"Review: {r['input']}\nSentiment:") for r in rows]
        budget = max(16, p.max_seq_length - p.max_new_tokens)
        if prefix:
            pre_ids = tok.encode(prefix, add_special_tokens=False)
            ctx = _context_limit(net)
            if ctx:
                budget = min(budget, max(16, ctx - len(pre_ids) - p.max_new_tokens - 8))     # the examples plus the question must fit the model's context
            prompts = [prefix + tok.decode(tok.encode(b, add_special_tokens=False)[-budget:]) for b in bodies]   # keep the END of the question, as for the other systems
            max_prompt = len(pre_ids) + budget + 8
        else:
            prompts, max_prompt = bodies, budget
        gen_info = {"max_prompt_tokens": max_prompt, "question_token_budget": budget, "max_new_tokens": p.max_new_tokens, "decoding": "greedy" if p.num_beams <= 1 else f"beam search, {p.num_beams} beams, length penalty {p.length_penalty}, no-repeat-ngram {p.no_repeat_ngram_size}", "batch_size": gen_batch,
                    "few_shot_prefix_tokens": len(pre_ids) if prefix else 0}
        _say(f"generating {len(prompts)} outputs with the {label} model")
        raw_outputs = generate_texts(net, tok, prompts, max_prompt_tokens=max_prompt, max_new_tokens=p.max_new_tokens, batch_size=gen_batch, device=device,
                                    num_beams=p.num_beams, length_penalty=p.length_penalty, no_repeat_ngram_size=p.no_repeat_ngram_size,
                                    cache_path=(cache_dir / (label.replace(" ", "_") + ".jsonl")) if cache_dir else None,
                                    cache_key=json.dumps([p.model, cfg["model"].get("revision"), cfg["model"].get("precision"), str(device), label, weights_id]))
        outputs = [T.clean_output(p.task, o) for o in raw_outputs]
        primary, per_row, metrics = T.SCORERS[p.task](rows, outputs)
    return {"primary_metric": primary, "metrics": metrics, "per_row": per_row, "outputs": outputs, "raw_outputs": raw_outputs, "seconds": time.perf_counter() - t0, "generation": gen_info}


def _samples(rows, ev_tuned, ev_base, ev_fs=None, k: int = 5) -> List[Dict[str, Any]]:
    out = []
    for i in range(min(k, len(rows))):
        row = {kk: vv for kk, vv in rows[i].items() if kk in ("prompt", "input", "label", "gold", "mr", "refs", "completion")}
        row["prompt"] = str(row.get("prompt") or row.get("input"))[:600]
        row.pop("input", None)
        if ev_tuned["outputs"] is not None:
            row["tuned_output"], row["base_output"] = ev_tuned["raw_outputs"][i][:600], ev_base["raw_outputs"][i][:600]      # raw text, before cutting
            if ev_fs is not None:
                row["base_fewshot_output"] = ev_fs["raw_outputs"][i][:600]
        out.append(row)
    return out


def run_preset(preset_id: str, *, root: Path, quick: bool = False, device: Optional[str] = None, precision: Optional[str] = None, seed: int = T.SEED,
               force: bool = False, gen_batch: Optional[int] = None, loaders: Optional[Dict[str, Callable]] = None, model_override=None, tokenizer_override=None,
               overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Returns the result dict that was written to ``<root>/bench/<variant>/result.json``. A finished result (of the current result version) is reused unless
    ``force``; an interrupted training run is resumed from its newest checkpoint. ``seed`` changes the training rows and training randomness only; the
    evaluation rows are fixed. ``overrides`` (e.g. {"lora_r": 4}) is an ablation: it is recorded in the result and in the directory name."""
    import torch
    from infinitune.config import resolve
    from infinitune.store import RunStore
    from infinitune.train.executor import _device, execute_run

    base_p = get_preset(preset_id.split(":")[0])
    overrides = dict(overrides or {})
    p = quick_variant(apply_overrides(base_p, overrides)) if quick else apply_overrides(base_p, overrides)
    variant = p.id.replace(":", "_") + ("".join(f"__{k}={v}" for k, v in sorted(overrides.items()))) + (f"__seed{seed}" if seed != T.SEED else "")
    out_dir = Path(root) / "bench" / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path, state_path = out_dir / "result.json", out_dir / "state.json"
    if res_path.is_file() and not force:
        prev = read_json(res_path) or {}                            # a file cut off by a kill counts as no result
        if prev.get("status") == STATUS_OK and prev.get("result_version") == RESULT_VERSION:
            _say(f"{variant}: finished result already at {res_path} (use --force to redo)")
            return prev
        if prev.get("status") == STATUS_OK:
            _say(f"{variant}: an older result (version {prev.get('result_version')}) exists; running again with the current protocol")
    t_all = time.time()
    dev = _device(device)
    raw = build_config(p, device=dev if device else None, precision=precision, seed=seed)
    cfg = resolve(raw=raw).data
    from infinitune.bench.env import capture_environment
    environment = capture_environment()
    config_hash = hashlib.sha256(json.dumps({"preset": dataclasses.asdict(p), "config": cfg, "seed": seed, "scorer": T.scorer_version(p.task)}, sort_keys=True, default=str).encode()).hexdigest()
    result: Dict[str, Any] = {"status": STATUS_ERROR, "result_version": RESULT_VERSION, "preset": p.id, "title": p.title, "task": p.task, "quick": quick,
                              "model": p.model, "seed": seed, "device": dev, "est_minutes_t4": p.est_minutes_t4, "notes": p.notes, "variant": variant, "overrides": overrides,
                              "provenance": Provenance.capture(seed=seed, config_hash=config_hash).to_dict(), "environment": environment,
                              "config": {"preset": dataclasses.asdict(p), "resolved": cfg, "seed": seed, "eval_seed": T.SEED, "scorer_version": T.scorer_version(p.task),
                                         "config_hash": config_hash, "overrides": overrides}, "steps": {}}

    def fail(step: str, exc: BaseException) -> Dict[str, Any]:
        import traceback
        result["reason"] = f"{step}: {type(exc).__name__}: {exc}"
        result["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-6000:]      # full trace kept in result.json
        print(result["traceback"], file=sys.stderr, flush=True)                                                      # and printed, so the Colab cell/log shows the exact line
        result["wall_seconds"] = time.time() - t_all
        atomic_write_text(res_path, json.dumps(result, indent=2, default=str))
        _say(f"FAILED at {step}: {exc}")
        return result

    try:
        _say(f"{p.id}: loading data ({p.rows_needed} train rows, {p.eval_rows} eval rows)")
        train_records, eval_rows = T.load_task(p, seed, loaders)
        prefix, fs_meta = T.fewshot_prefix(p, train_records)
        result["steps"]["data"] = {"train_rows": len(train_records), "eval_rows": len(eval_rows), "train_rows_sha": T.rows_fingerprint(train_records),
                                   "eval_rows_sha": T.rows_fingerprint(eval_rows)}
        result["config"]["few_shot"] = fs_meta
        result["provenance"].update({"dataset_sha": result["steps"]["data"]["train_rows_sha"], "eval_set_sha": result["steps"]["data"]["eval_rows_sha"], "n": len(eval_rows)})
    except Exception as exc:                                        # noqa: BLE001
        return fail("data", exc)

    try:                                                            # static estimate, recorded next to the measurement so the two can be compared
        from infinitune.fit.check import resolve_machine, run_check
        chk = run_check(raw, machine=resolve_machine(None), allow_network=model_override is None)
        adv = chk["advice"]
        result["steps"]["fit_check"] = {"verdict": adv["verdict"], "predicted_peak_gb": round(adv["peak_bytes"] / 1e9, 3), "usable_gb": round(adv["usable_bytes"] / 1e9, 3),
                                        "source": adv["source"], "headline": adv["headline"], "machine": adv["machine"]}
    except Exception as exc:                                        # noqa: BLE001 - the fit check is informative here, not a gate
        result["steps"]["fit_check"] = {"status": STATUS_ERROR, "reason": f"{type(exc).__name__}: {exc}"}

    store = RunStore(Path(root) / "runs")
    try:
        state = {} if force else (read_json(state_path) or {})
        store.reindex()                                             # run folders restored from a progress zip come without the index database
        rid, resume = state.get("run_id"), False
        if rid:
            try:
                st = store.get(rid)["state"]
                if st == "completed" and (store.path(rid) / "checkpoints" / "final").is_dir():
                    resume = None                                   # training finished earlier; go straight to evaluation
                elif any((store.path(rid) / "checkpoints").glob("step_*/trainer_state.pt")):
                    if st in ("running", "finishing"):
                        store.transition(rid, "failed", f"the process ended while {st}")
                    elif st == "paused":
                        store.transition(rid, "stopped", "bench resume")
                    if st != "queued":
                        store.transition(rid, "queued", "bench resume")
                    resume = True
                else:
                    rid = None
            except Exception:                                       # noqa: BLE001 - unknown run: train again
                rid = None
        if not rid:
            rid = store.create_run(cfg, name=p.id)
            for stt in ("validating", "fit_check", "queued"):
                store.transition(rid, stt)
            atomic_write_text(state_path, json.dumps({"run_id": rid}))
        if resume is None:
            summary = json.loads((store.path(rid) / "summary.json").read_text(encoding="utf-8"))
            _say(f"{p.id}: reusing the finished training run {rid}")
        else:
            _say(f"{p.id}: training {p.max_steps} steps on {dev}{' (resuming)' if resume else ''}")
            summary = execute_run(store, rid, records=train_records, tokenizer=tokenizer_override, model=model_override, max_dev_gen=0, resume=bool(resume))
        if summary.get("status") != STATUS_OK:
            raise RuntimeError(f"training did not complete: {summary.get('reason')}")
        result["steps"]["train"] = {k: summary.get(k) for k in ("steps", "train_rows", "first_loss", "last_loss", "mean_last10_loss", "dev_loss", "train_seconds", "tokens_per_second",
                                                                  "peak_rss_gb", "peak_gpu_gb", "precision", "device", "gradient_checkpointing", "trainable_params")}
        result["run_id"] = rid
        try:                                                        # per-step telemetry (loss, lr, step time, memory) travels with the result, so it is in the zip
            mj = store.path(rid) / "metrics.jsonl"
            if mj.is_file():
                (out_dir / "telemetry").mkdir(exist_ok=True)
                shutil.copy2(mj, out_dir / "telemetry" / "train_metrics.jsonl")
            sm = store.path(rid) / "summary.json"
            if sm.is_file():
                shutil.copy2(sm, out_dir / "telemetry" / "train_summary.json")
        except OSError as exc:                                      # telemetry is a copy; never fail a finished training run over it
            _say(f"could not copy telemetry: {exc}")
    except Exception as exc:                                        # noqa: BLE001
        store.close()
        return fail("train", exc)

    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from infinitune.train.executor import _dtype
        mdl = cfg["model"]
        dtype, prec = _dtype(mdl["precision"], dev)
        tok = tokenizer_override or AutoTokenizer.from_pretrained(mdl["name"], revision=mdl.get("revision"))
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        if model_override is not None:
            import copy
            base = copy.deepcopy(model_override)
        else:
            from infinitune.train.loading import load_base
            base = load_base(mdl["name"], mdl.get("revision"), dtype, prec, dev)
        if prec != "nf4":
            base = base.to(dev)
        net = PeftModel.from_pretrained(base, str(store.path(rid) / "checkpoints" / "final"), is_trainable=False)
        gb = gen_batch or (16 if dev == "cuda" else 8)
        cache = out_dir / "gen_cache"                               # finished batches of answers, so a killed evaluation continues where it was
        wid = f"{rid}:" + hashlib.sha256((store.path(rid) / "checkpoints" / "final" / "adapter_model.safetensors").read_bytes()).hexdigest()
        ev_tuned = _evaluate(net, tok, p, cfg, eval_rows, dev, "tuned", gb, cache_dir=cache, weights_id=wid)
        ev_fs = None
        with net.disable_adapter():
            ev_base = _evaluate(net, tok, p, cfg, eval_rows, dev, "base", gb, cache_dir=cache)
            if prefix and p.task != "alpaca":                       # the fair baseline: the same untuned model, shown k worked examples
                ev_fs = _evaluate(net, tok, p, cfg, eval_rows, dev, f"base with {fs_meta['k']} examples", gb, prefix=prefix, cache_dir=cache)
        higher = ev_tuned["primary_metric"] != "heldout_loss"
        result["config"]["generation"] = {"tuned": ev_tuned["generation"], "base": ev_base["generation"], "base_fewshot": (ev_fs or {}).get("generation")}
        result["evaluation"] = {
            "n_eval_rows": len(eval_rows), "primary_metric": ev_tuned["primary_metric"],
            "tuned": ev_tuned["metrics"], "base": ev_base["metrics"], "base_fewshot": (ev_fs or {}).get("metrics"),
            "paired_comparison": _paired(ev_base["per_row"], ev_tuned["per_row"], higher),
            "paired_comparison_vs_fewshot": _paired(ev_fs["per_row"], ev_tuned["per_row"], higher) if ev_fs else None,
            "eval_seconds": {"tuned": ev_tuned["seconds"], "base": ev_base["seconds"], "base_fewshot": (ev_fs or {}).get("seconds")},
            "samples": _samples(eval_rows, ev_tuned, ev_base, ev_fs),
        }
        try:                                                        # every row, every system: raw and cut outputs and the per-row score, so any metric can be recomputed later
            (out_dir / "telemetry").mkdir(exist_ok=True)
            with open(out_dir / "telemetry" / "predictions.jsonl", "w", encoding="utf-8", newline="\n") as fh:
                for i, row in enumerate(eval_rows):
                    rec: Dict[str, Any] = {"row": i, "reference": {k: v for k, v in row.items()}}
                    for name, ev_x in (("tuned", ev_tuned), ("base", ev_base), ("base_fewshot", ev_fs)):
                        if ev_x is None:
                            continue
                        rec[name] = {"score": ev_x["per_row"][i], **({"output_raw": ev_x["raw_outputs"][i], "output_cut": ev_x["outputs"][i]} if ev_x["outputs"] is not None else {})}
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        except OSError as exc:                                      # a copy for later analysis; never fail a finished evaluation over it
            _say(f"could not write predictions.jsonl: {exc}")
        result["status"] = STATUS_OK
    except Exception as exc:                                        # noqa: BLE001
        store.close()
        return fail("evaluation", exc)
    store.close()
    result["wall_seconds"] = time.time() - t_all
    try:
        (out_dir / "telemetry").mkdir(exist_ok=True)
        (out_dir / "telemetry" / "environment.json").write_text(json.dumps(result["environment"], indent=2, default=str), encoding="utf-8")   # full pip freeze lives here
    except OSError as exc:
        _say(f"could not write environment.json: {exc}")
    result["environment"] = {k: v for k, v in result["environment"].items() if k != "pip_freeze"}                                       # result.json keeps its hash
    atomic_write_text(out_dir / "report.md", render_report(result))
    atomic_write_text(res_path, json.dumps(result, indent=2, default=str))                     # last: a result file means everything else is there
    shutil.rmtree(out_dir / "gen_cache", ignore_errors=True)
    _say(f"{variant}: done in {result['wall_seconds'] / 60:.1f} min -> {res_path}")
    return result


def _fmt(m: Dict[str, Any]) -> str:
    if not m or m.get("status") != "ok":
        return f"not run ({(m or {}).get('reason')})"
    v, ci = m["value"], m.get("ci95")
    s = f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}"
    return s + (f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")


def render_report(r: Dict[str, Any]) -> str:
    ev, tr = r["evaluation"], r["steps"]["train"]
    cfgp = (r.get("config") or {}).get("preset") or {}
    env = r.get("environment") or {}
    g, pk = env.get("gpu") or {}, env.get("packages") or {}
    hw = (r.get("provenance") or {}).get("hardware", {})
    fs = ev.get("base_fewshot")
    k = ((r.get("config") or {}).get("few_shot") or {}).get("k", 0)
    head = "| metric | tuned | base (no adapter, no examples) |" + (f" base with {k} examples |" if fs else "")
    lines = [f"# {r['title']}", "",
             f"Variant `{r.get('variant', r['preset'])}`{' (QUICK smoke run: not a result)' if r.get('quick') else ''} - model `{r['model']}` - {ev['n_eval_rows']} held-out rows - seed {r['seed']}"
             + (f" - overrides {r['overrides']}" if r.get("overrides") else ""), "", head, "|---|---|---|" + ("---|" if fs else "")]
    for key in ev["tuned"]:
        lines.append(f"| {key} | {_fmt(ev['tuned'][key])} | {_fmt(ev['base'].get(key))} |" + (f" {_fmt(fs.get(key))} |" if fs else ""))
    for label, pc in (("base", ev.get("paired_comparison")), (f"base with {k} examples", ev.get("paired_comparison_vs_fewshot"))):
        if pc:
            lines += ["", f"Paired difference on `{ev['primary_metric']}` (tuned - {label}): {pc['delta_tuned_minus_base']:+.4f}, 95% CI [{pc['ci95'][0]:+.4f}, {pc['ci95'][1]:+.4f}], n={pc['n']}"
                      + (f", exact McNemar p={pc['mcnemar_exact_p_two_sided']:.3g}" if "mcnemar_exact_p_two_sided" in pc else "")]
    lines += ["", f"Training: {tr['steps']} steps, loss {tr['first_loss']:.3f} -> {tr['last_loss']:.3f}, {tr['tokens_per_second']:.0f} tokens/s, {tr['train_seconds'] / 60:.1f} min, "
              f"precision {tr['precision']}, peak GPU {tr.get('peak_gpu_gb')} GB, peak RSS {tr.get('peak_rss_gb')} GB.",
              f"Config: LoRA r={cfgp.get('lora_r')} alpha={cfgp.get('lora_alpha')} dropout={cfgp.get('lora_dropout')}, lr {cfgp.get('learning_rate')}, batch {cfgp.get('batch_size')} x accumulation {cfgp.get('grad_accum')}, "
              f"max length {cfgp.get('max_seq_length')}, loss on response only: {cfgp.get('label_masking')}, config hash `{str((r.get('config') or {}).get('config_hash'))[:12]}`, scorer v{(r.get('config') or {}).get('scorer_version')}.",
              f"Data: train rows `{(r['steps'].get('data') or {}).get('train_rows_sha')}`, eval rows `{(r['steps'].get('data') or {}).get('eval_rows_sha')}` (hashes of the exact rows).",
              f"Hardware: {g.get('name') or hw.get('gpu') or 'CPU'} (compute capability {g.get('compute_capability')}, driver {g.get('smi_driver')}, CUDA {g.get('torch_cuda')}), torch {pk.get('torch')}, "
              f"transformers {pk.get('transformers')}, peft {pk.get('peft')}, datasets {pk.get('datasets')}, Python {env.get('python')}, Colab: {env.get('colab')}. Code {(r.get('provenance') or {}).get('code_sha')}.", "",
              "Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance (see the seed summary in RESULTS.md when several seeds were run). "
              "Interval values are 95%; numbers are produced by this run only."]
    return "\n".join(lines) + "\n"
