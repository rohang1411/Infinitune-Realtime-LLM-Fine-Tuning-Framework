"""Run one benchmark preset end to end: data -> fit check -> train -> generate on held-out rows (tuned and base) -> score -> report."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from infinitune.bench import tasks as T
from infinitune.bench.generate import generate_texts
from infinitune.bench.presets import Preset, build_config, get_preset, quick_variant
from infinitune.provenance import Provenance, STATUS_ERROR, STATUS_OK

RESULT_VERSION = 1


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


def _evaluate(net, tok, p: Preset, cfg, rows, device, label: str, gen_batch: int) -> Dict[str, Any]:
    """Score ``net`` (adapter on or off, decided by the caller) on the held-out rows."""
    t0 = time.perf_counter()
    if p.task == "alpaca":
        losses = _row_losses(net, tok, cfg, rows, device)
        primary, per_row, metrics = T.score_alpaca(losses)
        outputs = None
    else:
        prompts = [r["prompt"] if "prompt" in r else (f"Review: {r['input']}\nSentiment:") for r in rows]
        _say(f"generating {len(prompts)} outputs with the {label} model")
        outputs = generate_texts(net, tok, prompts, max_prompt_tokens=max(16, p.max_seq_length - p.max_new_tokens), max_new_tokens=p.max_new_tokens,
                                 batch_size=gen_batch, device=device)
        primary, per_row, metrics = T.SCORERS[p.task](rows, outputs)
    return {"primary_metric": primary, "metrics": metrics, "per_row": per_row, "outputs": outputs, "seconds": time.perf_counter() - t0}


def _samples(rows, ev_tuned, ev_base, k: int = 5) -> List[Dict[str, Any]]:
    out = []
    for i in range(min(k, len(rows))):
        row = {kk: vv for kk, vv in rows[i].items() if kk in ("prompt", "input", "label", "gold", "mr", "refs", "completion")}
        row["prompt"] = str(row.get("prompt") or row.get("input"))[:600]
        row.pop("input", None)
        if ev_tuned["outputs"] is not None:
            row["tuned_output"], row["base_output"] = ev_tuned["outputs"][i][:600], ev_base["outputs"][i][:600]
        out.append(row)
    return out


def run_preset(preset_id: str, *, root: Path, quick: bool = False, device: Optional[str] = None, precision: Optional[str] = None, seed: int = T.SEED,
               force: bool = False, gen_batch: Optional[int] = None, loaders: Optional[Dict[str, Callable]] = None, model_override=None, tokenizer_override=None) -> Dict[str, Any]:
    """Returns the result dict that was written to ``<root>/bench/<preset>/result.json``. A finished result is reused unless ``force``;
    an interrupted training run is resumed from its newest checkpoint."""
    import torch
    from infinitune.config import resolve
    from infinitune.store import RunStore
    from infinitune.train.executor import _device, execute_run

    base_p = get_preset(preset_id.split(":")[0])
    p = quick_variant(base_p) if quick else base_p
    out_dir = Path(root) / "bench" / p.id.replace(":", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path, state_path = out_dir / "result.json", out_dir / "state.json"
    if res_path.is_file() and not force:
        prev = json.loads(res_path.read_text(encoding="utf-8"))
        if prev.get("status") == STATUS_OK:
            _say(f"{p.id}: finished result already at {res_path} (use --force to redo)")
            return prev
    t_all = time.time()
    dev = _device(device)
    raw = build_config(p, device=dev if device else None, precision=precision)
    cfg = resolve(raw=raw).data
    result: Dict[str, Any] = {"status": STATUS_ERROR, "result_version": RESULT_VERSION, "preset": p.id, "title": p.title, "task": p.task, "quick": quick,
                              "model": p.model, "seed": seed, "device": dev, "est_minutes_t4": p.est_minutes_t4, "notes": p.notes,
                              "provenance": Provenance.capture(seed=seed).to_dict(), "steps": {}}

    def fail(step: str, exc: BaseException) -> Dict[str, Any]:
        import traceback
        result["reason"] = f"{step}: {type(exc).__name__}: {exc}"
        result["traceback"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-6000:]      # full trace kept in result.json
        print(result["traceback"], file=sys.stderr, flush=True)                                                      # and printed, so the Colab cell/log shows the exact line
        result["wall_seconds"] = time.time() - t_all
        res_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        _say(f"FAILED at {step}: {exc}")
        return result

    try:
        _say(f"{p.id}: loading data ({p.rows_needed} train rows, {p.eval_rows} eval rows)")
        train_records, eval_rows = T.load_task(p, seed, loaders)
        result["steps"]["data"] = {"train_rows": len(train_records), "eval_rows": len(eval_rows)}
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
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() and not force else {}
        rid, resume = state.get("run_id"), False
        if rid:
            try:
                st = store.get(rid)["state"]
                if st == "completed" and (store.path(rid) / "checkpoints" / "final").is_dir():
                    resume = None                                   # training finished earlier; go straight to evaluation
                elif any((store.path(rid) / "checkpoints").glob("step_*/trainer_state.pt")):
                    if st == "running":
                        store.transition(rid, "failed", "the process ended while running")
                    if st in ("failed", "stopped", "paused", "running"):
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
            state_path.write_text(json.dumps({"run_id": rid}), encoding="utf-8")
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
            base = AutoModelForCausalLM.from_pretrained(mdl["name"], revision=mdl.get("revision"), torch_dtype=dtype)
        base = base.to(dev)
        net = PeftModel.from_pretrained(base, str(store.path(rid) / "checkpoints" / "final"), is_trainable=False)
        gb = gen_batch or (16 if dev == "cuda" else 8)
        ev_tuned = _evaluate(net, tok, p, cfg, eval_rows, dev, "tuned", gb)
        with net.disable_adapter():
            ev_base = _evaluate(net, tok, p, cfg, eval_rows, dev, "base", gb)
        higher = ev_tuned["primary_metric"] != "heldout_loss"
        result["evaluation"] = {
            "n_eval_rows": len(eval_rows), "primary_metric": ev_tuned["primary_metric"],
            "tuned": ev_tuned["metrics"], "base": ev_base["metrics"],
            "paired_comparison": _paired(ev_base["per_row"], ev_tuned["per_row"], higher),
            "eval_seconds": {"tuned": ev_tuned["seconds"], "base": ev_base["seconds"]},
            "samples": _samples(eval_rows, ev_tuned, ev_base),
        }
        result["status"] = STATUS_OK
    except Exception as exc:                                        # noqa: BLE001
        store.close()
        return fail("evaluation", exc)
    store.close()
    result["wall_seconds"] = time.time() - t_all
    res_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(result), encoding="utf-8")
    _say(f"{p.id}: done in {result['wall_seconds'] / 60:.1f} min -> {res_path}")
    return result


def _fmt(m: Dict[str, Any]) -> str:
    if not m or m.get("status") != "ok":
        return f"not run ({(m or {}).get('reason')})"
    v, ci = m["value"], m.get("ci95")
    s = f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}"
    return s + (f" [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else "")


def render_report(r: Dict[str, Any]) -> str:
    ev, tr = r["evaluation"], r["steps"]["train"]
    hw = (r.get("provenance") or {}).get("hardware", {})
    lines = [f"# {r['title']}", "",
             f"Preset `{r['preset']}`{' (QUICK smoke run: not a result)' if r.get('quick') else ''} - model `{r['model']}` - {ev['n_eval_rows']} held-out rows - seed {r['seed']}", "",
             "| metric | tuned | base (no adapter) |", "|---|---|---|"]
    for k in ev["tuned"]:
        lines.append(f"| {k} | {_fmt(ev['tuned'][k])} | {_fmt(ev['base'].get(k))} |")
    pc = ev.get("paired_comparison")
    if pc:
        lines += ["", f"Paired difference on `{ev['primary_metric']}` (tuned - base): {pc['delta_tuned_minus_base']:+.4f}, 95% CI [{pc['ci95'][0]:+.4f}, {pc['ci95'][1]:+.4f}], n={pc['n']}"
                  + (f", exact McNemar p={pc['mcnemar_exact_p_two_sided']:.3g}" if "mcnemar_exact_p_two_sided" in pc else "")]
    lines += ["", f"Training: {tr['steps']} steps, loss {tr['first_loss']:.3f} -> {tr['last_loss']:.3f}, {tr['tokens_per_second']:.0f} tokens/s, {tr['train_seconds'] / 60:.1f} min, "
              f"precision {tr['precision']}, peak GPU {tr.get('peak_gpu_gb')} GB, peak RSS {tr.get('peak_rss_gb')} GB.",
              f"Hardware: {json.dumps(hw)}. Code {(r.get('provenance') or {}).get('code_sha')}.", "",
              "Caveats: one seed, one run; confidence intervals cover evaluation-sample noise only, not training variance. "
              "Interval values are 95%; numbers are produced by this run only."]
    return "\n".join(lines) + "\n"
