"""Test 2b: does the project's GSM8K scorer agree with the standard harness?

The ledger's 4-shot Qwen2.5-0.5B base scores 0.340 [0.289, 0.395] on 300 problems; the Qwen2.5 technical report gives 41.6 for the same model, 4-shot, on all 1,319. The whole interval is
below the published figure, so something in the prompt, the answer extraction or the output length may cost points, and every tuned-versus-base GSM8K comparison inherits that.

This module (1) generates 4-shot greedy outputs for the base model on the FULL test split with the project's own generation code and prompt, (2) scores those outputs four ways
(the project's extractor; a re-implementation of the harness's strict and flexible rules; and an oracle that counts the gold number appearing anywhere before the model starts a new question,
which bounds how much an extraction rule could be losing), (3) optionally runs ``lm_eval`` (lm-evaluation-harness) itself for the authoritative harness number, and (4) compares.

Pass rule, written before running: the project's scorer is within 3 points of the harness's flexible-extract number on the full test split. If it is not, the diagnosis table says which
of extraction, output length or prompt format is the cause, and no GSM8K number is quoted again until that is fixed.

    python -m infinitune.credibility.gsm8k_calibration --out reports/credibility/gsm8k --model Qwen/Qwen2.5-0.5B --k 4          # Colab T4: about 20 minutes with the harness
    python -m infinitune.credibility.gsm8k_calibration --out DIR --skip-harness --limit 200                                  # quick look
"""
from __future__ import annotations

import argparse
import functools
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from infinitune.bench import guards as GD, tasks as T
from infinitune.credibility.common import fmt, md_table, new_result, wilson, write_result

KIND = "gsm8k_calibration"
FILENAME = "gsm8k_calibration_result.json"
PASS_POINTS = 3.0
PUBLISHED = {"value": 41.6, "source": "Qwen2.5 Technical Report (arXiv 2412.15115), Table 5, GSM8K, base model, 4-shot", "model": "Qwen2.5-0.5B"}

# lm-evaluation-harness gsm8k task: filters and answer normalisation (regexes copied from its task definition, used here for DIAGNOSIS only)
STRICT_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
FLEX_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def _norm(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip()
    return s[:-1] if s.endswith(".") else s


def harness_strict(text: str) -> str:
    m = STRICT_RE.search(text)
    return _norm(m.group(1)) if m else ""


def harness_flexible(text: str) -> str:
    ms = FLEX_RE.findall(text)
    if not ms:
        return ""
    last = ms[-1]
    return _norm(last[0] or last[1])


def project_extract(text: str) -> str:
    """The project's scorer: cut at the next invented question, then the '####' number, a stated answer ("The answer is 52"), or the last number."""
    return _norm(T.gsm8k_extract(T.clean_output("gsm8k", text)))


def oracle_contains(text: str, gold: str) -> bool:
    """True when the gold number appears as a number anywhere in the answer before the model starts a new question or example (an upper bound for any extraction rule)."""
    cut = T.clean_output("gsm8k", text)
    return gold in {_norm(n) for n in re.findall(r"-?\d[\d,]*(?:\.\d+)?", cut)}


def _stop_text(text: str) -> str:
    """What the harness sees: generation is stopped at 'Question:' (its ``until`` list)."""
    return text.split("Question:")[0]


def score_outputs(outputs: Sequence[str], golds: Sequence[str], *, subset: Optional[Sequence[int]] = None, max_new_tokens: int = 256, tok_len: Optional[Callable[[str], int]] = None) -> Dict[str, Any]:
    rows = []
    for o, g in zip(outputs, golds):
        stopped = _stop_text(o)
        rows.append({"project": project_extract(o) == _norm(g), "strict": harness_strict(stopped) == _norm(g), "flexible": harness_flexible(stopped) == _norm(g),
                     "oracle": oracle_contains(o, _norm(g)), "has_answer_marker": "####" in stopped,
                     "hit_length_limit": bool(tok_len and tok_len(o) >= max_new_tokens - 1), "empty": not o.strip()})

    def acc(key: str, idx: Optional[Sequence[int]] = None) -> Dict[str, Any]:
        sel = [rows[i] for i in idx] if idx is not None else rows
        k, n = sum(r[key] for r in sel), len(sel)
        return {"accuracy": k / n if n else None, "k": k, "n": n, "ci95": wilson(k, n)}

    out = {"all": {m: acc(m) for m in ("project", "strict", "flexible", "oracle")}, "rates": {k: sum(r[k] for r in rows) / len(rows) for k in ("has_answer_marker", "hit_length_limit", "empty")} if rows else {}}
    if subset is not None:
        out["subset"] = {m: acc(m, subset) for m in ("project", "strict", "flexible", "oracle")}
    out["disagreements"] = {"project_right_flexible_wrong": sum(r["project"] and not r["flexible"] for r in rows), "flexible_right_project_wrong": sum(r["flexible"] and not r["project"] for r in rows),
                            "oracle_right_but_project_wrong": sum(r["oracle"] and not r["project"] for r in rows)}
    return out


def parse_harness_results(path: Path) -> Dict[str, Any]:
    """Read an lm-evaluation-harness results file (``results_*.json``): the strict-match and flexible-extract exact match with their standard errors."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    r = d["results"]["gsm8k"]
    pick = lambda k: {"accuracy": r.get(f"exact_match,{k}"), "stderr": r.get(f"exact_match_stderr,{k}")}           # noqa: E731
    cfg = d.get("config", {})
    return {"strict": pick("strict-match"), "flexible": pick("flexible-extract"), "n_samples": (d.get("n-samples") or {}).get("gsm8k", {}).get("effective"), "num_fewshot": (d.get("configs") or {}).get("gsm8k", {}).get("num_fewshot"),
            "lm_eval_version": d.get("lm_eval_version"), "model_args": cfg.get("model_args"), "file": str(path)}


def run_harness(model: str, k: int, out_dir: Path, *, limit: Optional[int] = None, batch_size: str = "16", dtype: str = "float16", runner: Callable[..., Any] = subprocess.run,
                python: Optional[str] = None) -> Dict[str, Any]:
    """``python``: the interpreter that has lm_eval installed (a separate virtual environment, so installing the harness cannot change the pinned training stack); default is this one."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [python or sys.executable, "-m", "lm_eval", "--model", "hf", "--model_args", f"pretrained={model},dtype={dtype}", "--tasks", "gsm8k", "--num_fewshot", str(k), "--batch_size", batch_size,
           "--output_path", str(out_dir), "--seed", "1234", "--use_cache", str(out_dir / "answers_cache")] + (["--limit", str(limit)] if limit else [])
    t0 = time.time()
    p = runner(cmd, capture_output=True, text=True)
    (out_dir / "lm_eval.log").write_text((p.stdout or "") + "\n" + (p.stderr or ""), encoding="utf-8")
    if p.returncode != 0:
        raise RuntimeError(f"lm_eval exited {p.returncode}; see {out_dir / 'lm_eval.log'}: {(p.stderr or '')[-400:]}")
    files = sorted(out_dir.rglob("results_*.json"), key=lambda f: f.stat().st_mtime)
    if not files:
        raise RuntimeError(f"lm_eval finished but wrote no results_*.json under {out_dir}")
    res = parse_harness_results(files[-1])
    res.update({"command": cmd, "wall_s": time.time() - t0, "limit": limit})
    return res


def generate_project_outputs(model_id: str, rows: Sequence[Dict[str, Any]], train_rows: Sequence[Dict[str, Any]], k: int, *, max_new_tokens: int = 256, batch_size: int = 16,
                             device: Optional[str] = None, cache_path: Optional[Path] = None) -> Dict[str, Any]:
    """The project's own path: the gsm8k preset's prompt ('Question: ...\\nAnswer:'), k worked examples from the TRAINING rows, greedy decoding, the prompt tail kept."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infinitune.bench.generate import generate_texts
    from infinitune.bench.presets import get_preset
    from dataclasses import replace
    dev = device or ("cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    net = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    p = replace(get_preset("gsm8k-qwen0.5b"), few_shot_k=k, max_new_tokens=max_new_tokens)
    prefix, finfo = T.fewshot_prefix(p, train_rows[:k] if k else [])
    pre_ids = tok.encode(prefix, add_special_tokens=False) if prefix else []
    budget = max(16, p.max_seq_length - max_new_tokens)
    prompts = [prefix + tok.decode(tok.encode(r["prompt"], add_special_tokens=False)[-budget:]) for r in rows]
    outs = generate_texts(net, tok, prompts, max_prompt_tokens=len(pre_ids) + budget + 8, max_new_tokens=max_new_tokens, batch_size=batch_size, device=dev,
                          cache_path=cache_path, cache_key=f"{model_id}:{dev}")
    return {"outputs": outs, "few_shot": finfo, "prefix_tokens": len(pre_ids), "device": dev, "tok_len": lambda s: len(tok.encode(s, add_special_tokens=False))}


def _load_gsm8k(loaders: Optional[Dict[str, Callable]] = None):
    if loaders and "gsm8k_full" in loaders:
        return loaders["gsm8k_full"]()
    tr, te = list(T._hf(T.GSM8K_IDS, "train", "main")), list(T._hf(T.GSM8K_IDS, "test", "main"))
    train = [{"prompt": f"Question: {r['question']}\nAnswer:", "completion": " " + r["answer"]} for r in T._take(tr, 64, 42)]
    rows = [{"prompt": f"Question: {r['question']}\nAnswer:", "gold": T.gsm8k_gold(r["answer"])} for r in te]
    return train, rows


def render(res: Dict[str, Any]) -> str:
    L = [f"# GSM8K scorer against the standard harness ({res['status']})", ""]
    c = res.get("config", {})
    L += [f"Model {c.get('model')}, {c.get('k')}-shot, greedy, up to {c.get('max_new_tokens')} new tokens, {res.get('n_problems')} test problems.", ""]
    if res.get("project_side"):
        s = res["project_side"]["scores"]["all"]
        names = {"project": "the project's scorer", "strict": "harness rule: strict-match (re-implemented)", "flexible": "harness rule: flexible-extract (re-implemented)", "oracle": "oracle: gold number appears anywhere"}
        rows = [[names[m], fmt(s[m]["accuracy"]), f"[{fmt(s[m]['ci95'][0])}, {fmt(s[m]['ci95'][1])}]" if s[m]["ci95"] else "-"] for m in names]
        L += ["## The project's outputs, scored four ways (all test problems)", "", md_table(["scoring rule", "accuracy", "95% CI"], rows), ""]
        r = res["project_side"]["scores"]["rates"]
        L += [f"Outputs with a '####' answer marker: {100 * r['has_answer_marker']:.1f}%. Hit the token limit: {100 * r.get('hit_length_limit', 0):.1f}%. Empty: {100 * r['empty']:.1f}%.", ""]
        sub = res["project_side"]["scores"].get("subset")
        if sub:
            L += [f"On the 300-problem subset the earlier runs used: project scorer {fmt(sub['project']['accuracy'])} (the ledger's 4-shot base: see reports/RESULTS.md).", ""]
    h = res.get("harness")
    if h:
        L += ["## lm-evaluation-harness", "", md_table(["rule", "accuracy", "stderr"], [["strict-match", fmt(h['strict']['accuracy']), fmt(h['strict']['stderr'])], ["flexible-extract", fmt(h['flexible']['accuracy']), fmt(h['flexible']['stderr'])]]),
              "", f"n = {h.get('n_samples')}, num_fewshot = {h.get('num_fewshot')}, lm_eval {h.get('lm_eval_version')}.", ""]
    cmp_ = res.get("comparison")
    if cmp_:
        L += ["## Verdict", "", f"Project scorer {100 * cmp_['project']:.1f}% against {cmp_['against']} {100 * cmp_['reference']:.1f}%: gap {cmp_['gap_points']:+.1f} points; pass rule (within {PASS_POINTS} points): **{'PASS' if cmp_['passes'] else 'FAIL'}**.", ""]
    L += [f"Published figure for context: {PUBLISHED['value']} ({PUBLISHED['source']}).", ""]
    if res.get("not_run"):
        L += ["## Not run", ""] + [f"- {k}: {v}" for k, v in res["not_run"].items()] + [""]
    return "\n".join(L)


def run(out_dir: Path, *, model: str = "Qwen/Qwen2.5-0.5B", k: int = 4, limit: Optional[int] = None, skip_harness: bool = False, max_new_tokens: int = 256, batch_size: int = 16,
        device: Optional[str] = None, loaders: Optional[Dict[str, Callable]] = None, generate: Optional[Callable[..., Dict[str, Any]]] = None, harness: Optional[Callable[..., Dict[str, Any]]] = None,
        harness_python: Optional[str] = None) -> Dict[str, Any]:
    t0 = time.time()
    if harness is None and harness_python:
        harness = functools.partial(run_harness, python=harness_python)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = new_result(KIND, "gsm8k_calibration", config={"model": model, "k": k, "limit": limit, "max_new_tokens": max_new_tokens, "pass_rule_points": PASS_POINTS, "published": PUBLISHED}, seed=42, device=device)
    res["not_run"] = {}
    try:
        train, rows = _load_gsm8k(loaders)
        if limit:
            rows = rows[:limit]
        res["n_problems"] = len(rows)
        cached = {} if generate else {"cache_path": out_dir / "gen_cache.jsonl"}
        gen = (generate or generate_project_outputs)(model, rows, train, k, max_new_tokens=max_new_tokens, batch_size=batch_size, device=device, **cached)
        golds = [r["gold"] for r in rows]
        subset = None
        if not limit or limit >= 300:
            subset = [i for i in T._take(list(range(len(rows))), 300, T.SEED) if i < len(rows)] if len(rows) >= 300 else None
        scores = score_outputs(gen["outputs"], golds, subset=subset, max_new_tokens=max_new_tokens, tok_len=gen.get("tok_len"))
        res["project_side"] = {"scores": scores, "few_shot": gen.get("few_shot"), "prefix_tokens": gen.get("prefix_tokens"), "device": gen.get("device"), "samples": [{"gold": g, "output": o[:400]} for g, o in list(zip(golds, gen["outputs"]))[:8]]}
        (out_dir / "project_outputs.jsonl").write_text("".join(json.dumps({"i": i, "gold": g, "output": o}) + "\n" for i, (g, o) in enumerate(zip(golds, gen["outputs"]))), encoding="utf-8")
        GD.write_samples(out_dir / GD.SAMPLES, f"{model}, untuned with {k} examples", rows, {f"untuned with {k} examples": {"raw_outputs": gen["outputs"], "per_row": [float(project_extract(o) == _norm(g)) for o, g in zip(gen["outputs"], golds)]}})
        if skip_harness:
            res["not_run"]["lm_eval"] = "skipped (--skip-harness): the comparison below is against the published figure only, which is context and not a pass or fail"
        else:
            try:
                res["harness"] = (harness or run_harness)(model, k, out_dir / "lm_eval", limit=limit, batch_size="16")
            except Exception as exc:                                    # noqa: BLE001 - reported, and the project-side numbers are kept
                res["not_run"]["lm_eval"] = f"{type(exc).__name__}: {exc}"
        if res.get("harness") and res["harness"]["flexible"]["accuracy"] is not None:
            ref = res["harness"]["flexible"]["accuracy"]
            proj = scores["all"]["project"]["accuracy"]
            gap = 100 * (proj - ref)
            res["comparison"] = {"project": proj, "reference": ref, "against": "lm-evaluation-harness flexible-extract", "gap_points": gap, "passes": abs(gap) <= PASS_POINTS, "n_problems": len(rows)}
        res["summary_table"] = {"columns": ["scoring", "accuracy", "n"], "rows": [[m, fmt(scores["all"][m]["accuracy"]), scores["all"][m]["n"]] for m in ("project", "strict", "flexible", "oracle")] +
                                ([["lm_eval strict-match", fmt(res["harness"]["strict"]["accuracy"]), res["harness"].get("n_samples")], ["lm_eval flexible-extract", fmt(res["harness"]["flexible"]["accuracy"]), res["harness"].get("n_samples")]] if res.get("harness") else [])}
        status = "ok"
    except Exception as exc:                                            # noqa: BLE001
        res["error"] = f"{type(exc).__name__}: {exc}"
        status = "error"
    res["status"] = status                                          # before rendering: the report's title names it
    write_result(out_dir, FILENAME, res, render(res), status=status, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--skip-harness", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device")
    ap.add_argument("--harness-python", help="interpreter that has lm_eval installed (default: this one)")
    a = ap.parse_args(argv)
    res = run(Path(a.out), model=a.model, k=a.k, limit=a.limit, skip_harness=a.skip_harness, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size, device=a.device, harness_python=a.harness_python)
    print(render(res))
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
