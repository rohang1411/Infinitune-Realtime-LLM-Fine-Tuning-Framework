"""Test 10: is the Alpaca-tuned model actually better at following instructions, or only better at predicting Alpaca's own wording?

The recorded Alpaca result is a held-out LOSS (perplexity) of the tuned model against the base model. A lower loss on reference answers says the model has learnt
the dataset's style; it does not say the answers are more helpful. This test asks a strong judge model to compare the two models' actual answers.

Two stages, so that the GPU part and the judge part can run on different machines:

  generate (GPU, about 10-15 min on a T4/L4)   reuse or run the ``alpaca-qwen0.5b`` benchmark preset, then greedy-generate an answer from the tuned model and
                                               from the same base model with the adapter off, for the first ``n`` of the preset's held-out prompts (never trained on).
                                               Writes ``generations.jsonl``.
  judge (any machine with Anthropic API access) for every prompt, ask the judge twice, once with the tuned answer shown first and once with it shown second.
                                               Only a verdict that survives the swap counts as a win; anything else is a tie. Writes ``alpaca_judge_result.json``.

Rules, written before any run (docs/ImplementationPlan/07_Credibility_Tests.md, test 10):
  J1  TUNED BETTER   tuned wins / (tuned wins + base wins) > 0.5 and the 95% Wilson lower bound of that share is above 0.5
      BASE BETTER    the 95% Wilson upper bound is below 0.5
      NO CLEAR DIFFERENCE otherwise
  J2  the judge is trusted only if at least 70% of prompts get the same verdict in both orders (position consistency); below that the verdict is reported with
      the flag JUDGE UNRELIABLE and must not be quoted.
  If the judge cannot be reached (no credentials, or the SDK is missing) the result is NOT RUN. Nothing is ever filled in by hand.

Two judge backends, chosen before any run (the rules are the same for both):
  hf (default, no key, free)  ``microsoft/phi-4`` (14B, MIT licence, not gated), loaded in 4-bit on the Colab GPU, greedy decoding. A different model family from the Qwen
                              models being compared, so it has no reason to prefer either one's style. Batched; about 20-30 min for 400 judgments on a T4 or L4 (estimate).
  anthropic (optional)        ``claude-opus-5-5`` through the official ``anthropic`` Python SDK, with the server-side refusal fallback on (beta
                              ``server-side-fallback-2026-07-01``, ``fallbacks="default"``). Needs Console API credentials (``ant auth login`` or ``ANTHROPIC_API_KEY``); a
                              claude.ai Pro plan does not include API access. Roughly 4 US dollars for 200 prompts (estimate).
Refusals and unparseable answers are counted, never treated as a verdict.

    python -m infinitune.credibility.alpaca_judge generate --root /content/infinitune_bench/credibility/alpaca_root --out DIR [--n 200]
    python -m infinitune.credibility.alpaca_judge judge --generations DIR/generations.jsonl --out DIR [--backend hf|anthropic] [--model ID] [--limit 20]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from infinitune.credibility import common as K
from infinitune.fsio import atomic_write_text

KIND = "alpaca_judge"
FILENAME = "alpaca_judge_result.json"
GENERATIONS = "generations.jsonl"
PRESET = "alpaca-qwen0.5b"
JUDGE_MODEL = "claude-opus-5-5"
HF_JUDGE_MODEL = "microsoft/phi-4"
BACKENDS = {"hf": HF_JUDGE_MODEL, "anthropic": JUDGE_MODEL}
MIN_CONSISTENCY = 0.70
MAX_NEW_TOKENS = 256

JUDGE_SYSTEM = ("You compare two answers to the same instruction. Judge which answer better follows the instruction: correct, helpful, complete, and without "
                "invented facts. Length is not a merit by itself. If the two are about equally good or equally bad, say TIE.")


def judge_prompt(instruction: str, first: str, second: str) -> str:
    return (f"<instruction>\n{instruction}\n</instruction>\n\n<answer_a>\n{first}\n</answer_a>\n\n<answer_b>\n{second}\n</answer_b>\n\n"
            "Which answer is better? Give one short sentence of reason, then on the last line write exactly one of: A, B, TIE.")


def parse_verdict(text: str) -> Optional[str]:
    """The verdict on the last non-empty line: 'A', 'B' or 'TIE'; None if the judge did not follow the format."""
    lines = [ln.strip() for ln in (text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return None
    last = re.sub(r"[^A-Za-z]", " ", lines[-1]).split()
    return last[-1].upper() if last and last[-1].upper() in ("A", "B", "TIE") else None


# ------------------------------------------------------------------ the judge

def anthropic_judge(model: str = JUDGE_MODEL, effort: str = "medium") -> Callable[[str, str, str], Dict[str, Any]]:
    """A judge function backed by the Anthropic API. Raises RuntimeError("no judge: ...") if the SDK is missing; credentials are checked by the first call."""
    try:
        import anthropic
    except ImportError as exc:                                      # pragma: no cover - depends on the machine
        raise RuntimeError(f"no judge: the anthropic package is not installed ({exc}); pip install anthropic") from exc
    client = anthropic.Anthropic()

    def call(instruction: str, first: str, second: str) -> Dict[str, Any]:
        resp = client.beta.messages.create(
            model=model, max_tokens=2048, system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": judge_prompt(instruction, first, second)}],
            output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        if resp.stop_reason == "refusal":
            return {"verdict": None, "refusal": True, "text": "", "model": getattr(resp, "model", model)}
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        usage = getattr(resp, "usage", None)
        return {"verdict": parse_verdict(text), "refusal": False, "text": text[-400:], "model": getattr(resp, "model", model),
                "input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None)}
    return call


def hf_judge(model: str = HF_JUDGE_MODEL, *, device: Optional[str] = None, four_bit: Optional[bool] = None, batch_size: int = 8, max_new_tokens: int = 96,
             model_override=None, tokenizer_override=None, cache_path: Optional[Path] = None) -> Callable[[str, str, str], Dict[str, Any]]:
    """A judge function backed by an open-weight chat model run locally with transformers (greedy decoding). On CUDA the model is loaded in 4-bit NormalFloat unless
    ``four_bit`` is False. The returned function also has ``.batch(list of (instruction, first, second))`` so the judge stage can run many prompts per forward pass."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from infinitune.bench.generate import generate_texts
    from infinitune.train.executor import _device
    dev = _device(device)
    if model_override is not None:
        net, tok = model_override, tokenizer_override
    else:
        tok = AutoTokenizer.from_pretrained(model)
        if dev == "cuda" and four_bit is not False:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            net = AutoModelForCausalLM.from_pretrained(model, quantization_config=q, device_map={"": 0}, torch_dtype=torch.float16)
        else:
            net = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    net.eval()

    def render(ins: str, first: str, second: str) -> str:
        msgs = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": judge_prompt(ins, first, second)}]
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return JUDGE_SYSTEM + "\n\n" + judge_prompt(ins, first, second) + "\n"

    def batch(items: Sequence[Sequence[str]]) -> List[Dict[str, Any]]:
        prompts = [render(*it) for it in items]
        ctx = getattr(getattr(net, "config", None), "max_position_embeddings", None) or getattr(getattr(net, "config", None), "n_positions", None) or 4096
        new = min(max_new_tokens, max(8, ctx // 4))
        with torch.no_grad():
            outs = generate_texts(net, tok, prompts, max_prompt_tokens=max(16, min(4096, ctx) - new - 8), max_new_tokens=new, batch_size=batch_size, device=dev,
                                  cache_path=cache_path, cache_key=f"judge:{model}:{dev}:{four_bit}")
        return [{"verdict": parse_verdict(o), "refusal": False, "text": o[-400:], "model": model} for o in outs]

    def call(instruction: str, first: str, second: str) -> Dict[str, Any]:
        return batch([(instruction, first, second)])[0]
    call.batch = batch                                              # type: ignore[attr-defined]
    return call


def _is_auth_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name in ("AuthenticationError", "PermissionDeniedError") or "api_key" in str(exc).lower() or "credential" in str(exc).lower()


# ------------------------------------------------------------------ statistics

def sign_test_p(k: int, n: int) -> Optional[float]:
    """Exact two-sided binomial test of k successes in n against p = 0.5."""
    if n <= 0:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def combine(first_tuned: Optional[str], first_base: Optional[str]) -> str:
    """Verdicts of the two orders -> 'tuned', 'base', 'tie' or 'inconsistent'. ``first_tuned`` is the verdict with the tuned answer shown as A, ``first_base``
    with the base answer shown as A. Missing verdicts count as inconsistent."""
    if first_tuned is None or first_base is None:
        return "inconsistent"
    a = {"A": "tuned", "B": "base", "TIE": "tie"}[first_tuned]
    b = {"A": "base", "B": "tuned", "TIE": "tie"}[first_base]
    return a if a == b else "inconsistent"


def summarise(pairs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    outcomes = [p["outcome"] for p in pairs]
    n = len(outcomes)
    w, l, t, inc = (outcomes.count(x) for x in ("tuned", "base", "tie", "inconsistent"))
    decisive = w + l
    share = w / decisive if decisive else None
    ci = K.wilson(w, decisive) if decisive else None
    consistency = (n - inc) / n if n else None
    refusals = sum(int(bool(p.get("refusals"))) for p in pairs)
    if not decisive:
        label = "NO CLEAR DIFFERENCE"
    elif ci and ci[0] > 0.5:
        label = "TUNED BETTER"
    elif ci and ci[1] < 0.5:
        label = "BASE BETTER"
    else:
        label = "NO CLEAR DIFFERENCE"
    reliable = consistency is not None and consistency >= MIN_CONSISTENCY
    return {"n_prompts": n, "tuned_wins": w, "base_wins": l, "ties": t, "inconsistent": inc, "decisive": decisive, "tuned_share_of_decisive": share,
            "tuned_share_ci95": ci, "sign_test_p_two_sided": sign_test_p(w, decisive), "position_consistency": consistency, "prompts_with_refusal": refusals,
            "verdict": label if reliable else f"{label} (JUDGE UNRELIABLE: position consistency {consistency if consistency is None else round(consistency, 3)} < {MIN_CONSISTENCY})",
            "judge_reliable": reliable}


# ------------------------------------------------------------------ stage 1: generate (GPU)

def generate(root: Path, out_dir: Path, *, n: int = 200, seed: int = 42, quick: bool = False, device: Optional[str] = None, loaders: Optional[Dict[str, Any]] = None,
             model_override=None, tokenizer_override=None, gen_batch: Optional[int] = None) -> Path:
    """Train (or reuse) the Alpaca preset and write tuned and base answers for the first ``n`` held-out prompts to ``<out_dir>/generations.jsonl``."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from infinitune.bench import runner as BR
    from infinitune.bench import tasks as T
    from infinitune.bench.generate import generate_texts
    from infinitune.bench.presets import get_preset, quick_variant
    from infinitune.store import RunStore
    from infinitune.train.executor import _device, _dtype

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench = BR.run_preset(PRESET, root=root, quick=quick, device=device, seed=seed, loaders=loaders, model_override=model_override, tokenizer_override=tokenizer_override)
    if bench.get("status") != K.STATUS_OK or not bench.get("run_id"):
        raise RuntimeError(f"the Alpaca benchmark run did not finish: {bench.get('reason')}")
    p = quick_variant(get_preset(PRESET)) if quick else get_preset(PRESET)
    _, eval_rows = T.load_task(p, seed, loaders)
    rows = eval_rows[:n]
    dev = _device(device)
    cfg = bench["config"]["resolved"]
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
    store = RunStore(Path(root) / "runs")
    try:
        net = PeftModel.from_pretrained(base, str(store.path(bench["run_id"]) / "checkpoints" / "final"), is_trainable=False)
    finally:
        store.close()
    prompts = [r["prompt"] for r in rows]
    gb = gen_batch or (16 if dev == "cuda" else 4)
    max_new = MAX_NEW_TOKENS
    max_prompt = max(16, p.max_seq_length - max_new)
    ctx = BR._context_limit(net)
    if ctx and max_prompt + max_new + 8 > ctx:                     # only tiny test models have a context this short; Qwen2.5 has 32k
        max_new = min(max_new, ctx // 2)
        max_prompt = max(16, ctx - max_new - 8)
    t0 = time.time()
    wid = hashlib.sha256((Path(root) / "runs" / "runs" / bench["run_id"] / "checkpoints" / "final" / "adapter_model.safetensors").read_bytes()).hexdigest()
    cache = out_dir / "gen_cache.jsonl"                             # finished batches, so a killed stage continues where it was
    with torch.no_grad():
        tuned = generate_texts(net, tok, prompts, max_prompt_tokens=max_prompt, max_new_tokens=max_new, batch_size=gb, device=dev, cache_path=cache, cache_key=f"{mdl['name']}:{dev}:{prec}:{wid}")
        with net.disable_adapter():
            base_out = generate_texts(net, tok, prompts, max_prompt_tokens=max_prompt, max_new_tokens=max_new, batch_size=gb, device=dev, cache_path=cache, cache_key=f"{mdl['name']}:{dev}:{prec}:base")
    path = out_dir / GENERATIONS
    atomic_write_text(path, "".join(json.dumps({"row": i, "prompt": r["prompt"], "reference": r.get("completion", "").strip(), "tuned": T.clean_output("alpaca", a).strip(),
                                                "base": T.clean_output("alpaca", b).strip()}, ensure_ascii=False) + "\n" for i, (r, a, b) in enumerate(zip(rows, tuned, base_out))))
    meta = {"preset": PRESET, "seed": seed, "quick": quick, "n": len(rows), "decoding": "greedy", "max_new_tokens": max_new, "run_id": bench["run_id"],
            "eval_rows_sha": ((bench.get("steps") or {}).get("data") or {}).get("eval_rows_sha"), "generation_seconds": round(time.time() - t0, 1), "device": dev,
            "base_answer": "the same base model with the adapter switched off, no examples (the Alpaca preset has no few-shot baseline)"}
    (out_dir / "generations_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


# ------------------------------------------------------------------ stage 2: judge

def _instruction(prompt: str) -> str:
    """The generation prompt ends with 'Response:'; the judge sees the instruction and input only."""
    return re.sub(r"\s*Response:\s*$", "", prompt).strip()


def judge(generations: Path, out_dir: Path, *, judge_fn: Optional[Callable[[str, str, str], Dict[str, Any]]] = None, limit: Optional[int] = None,
          backend: str = "hf", model: Optional[str] = None, device: Optional[str] = None) -> Dict[str, Any]:
    t0 = time.time()
    gen_path = Path(generations)
    rows = [json.loads(x) for x in gen_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if limit:
        rows = rows[:limit]
    meta_p = gen_path.parent / "generations_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    if backend not in BACKENDS:
        raise ValueError(f"unknown judge backend {backend!r}; known: {sorted(BACKENDS)}")
    model = model or BACKENDS[backend]
    res = K.new_result(KIND, "alpaca_pairwise_judge", config={"preset": PRESET, "judge_backend": backend if judge_fn is None else "injected", "judge_model": model if judge_fn is None else "injected judge (test)", "limit": limit,
                                                               "rules": {"J1": "Wilson 95% of tuned share of decisive pairs above / below 0.5", "J2_min_position_consistency": MIN_CONSISTENCY},
                                                               "generation": meta, "quick": bool(meta.get("quick"))}, seed=meta.get("seed"), n=len(rows))
    try:
        fn = judge_fn or (anthropic_judge(model) if backend == "anthropic" else hf_judge(model, device=device, cache_path=Path(out_dir) / "judge_cache.jsonl"))
    except (RuntimeError, OSError, ImportError, ValueError) as exc:
        res["reason"] = str(exc)
        res["verdict"] = "NOT RUN"
        K.write_result(out_dir, FILENAME, res, f"# Alpaca pairwise judge\n\nNOT RUN: {exc}\n", status=K.STATUS_NOT_RUN, t0=t0)
        return res
    pairs: List[Dict[str, Any]] = []
    tokens = {"input": 0, "output": 0}
    if hasattr(fn, "batch"):                                        # local model: both orders of every prompt in batched forward passes
        items = [x for r in rows for x in ((_instruction(r["prompt"]), r["tuned"], r["base"]), (_instruction(r["prompt"]), r["base"], r["tuned"]))]
        try:
            outs = fn.batch(items)
        except Exception as exc:                                    # noqa: BLE001
            res.update({"verdict": "NOT RUN", "reason": f"the local judge failed: {type(exc).__name__}: {exc}"})
            K.write_result(out_dir, FILENAME, res, f"# Alpaca pairwise judge\n\nNOT RUN: {res['reason']}\n", status=K.STATUS_ERROR, t0=t0)
            return res
        for i, r in enumerate(rows):
            v1, v2 = outs[2 * i], outs[2 * i + 1]
            pairs.append({"row": r["row"], "tuned_first": v1.get("verdict"), "base_first": v2.get("verdict"), "outcome": combine(v1.get("verdict"), v2.get("verdict")),
                          "refusals": 0, "judge_models": [str(v1.get("model"))], "reasons": [v1.get("text", "")[-200:], v2.get("text", "")[-200:]]})
        rows = []
    for r in rows:
        ins = _instruction(r["prompt"])
        try:
            v1 = fn(ins, r["tuned"], r["base"])
            v2 = fn(ins, r["base"], r["tuned"])
        except Exception as exc:                                    # noqa: BLE001
            if not pairs:                                           # the very first call failed: no credentials, no network or no SDK access. Nothing is judged.
                hint = " Run `ant auth login` or set ANTHROPIC_API_KEY, or use --backend hf (no key)." if _is_auth_error(exc) else ""
                res["reason"] = f"the judge could not be reached: {type(exc).__name__}: {exc}.{hint}"
                res["verdict"] = "NOT RUN"
                K.write_result(out_dir, FILENAME, res, f"# Alpaca pairwise judge\n\nNOT RUN: {res['reason']}\n", status=K.STATUS_NOT_RUN, t0=t0)
                return res
            pairs.append({"row": r["row"], "outcome": "inconsistent", "error": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        for v in (v1, v2):
            tokens["input"] += int(v.get("input_tokens") or 0)
            tokens["output"] += int(v.get("output_tokens") or 0)
        pairs.append({"row": r["row"], "tuned_first": v1.get("verdict"), "base_first": v2.get("verdict"), "outcome": combine(v1.get("verdict"), v2.get("verdict")),
                      "refusals": int(bool(v1.get("refusal"))) + int(bool(v2.get("refusal"))), "judge_models": sorted({str(v1.get("model")), str(v2.get("model"))}),
                      "reasons": [v1.get("text", "")[-200:], v2.get("text", "")[-200:]]})
    errors = sum(1 for p in pairs if p.get("error"))
    if pairs and errors > 0.1 * len(pairs):
        res.update({"pairs": pairs, "verdict": "NOT RUN", "reason": f"{errors} of {len(pairs)} prompts failed at the judge (more than 10%); see pairs[].error"})
        K.write_result(out_dir, FILENAME, res, f"# Alpaca pairwise judge\n\nNOT RUN: {res['reason']}\n", status=K.STATUS_ERROR, t0=t0)
        return res
    s = summarise(pairs)
    res.update({"pairs": pairs, "summary": s, "verdict": s["verdict"], "judge_tokens": tokens,
                "summary_table": {"columns": ["prompts", "tuned wins", "base wins", "ties", "inconsistent", "tuned share of decisive [95% CI]", "position consistency", "verdict"],
                                  "rows": [[s["n_prompts"], s["tuned_wins"], s["base_wins"], s["ties"], s["inconsistent"],
                                            "-" if s["tuned_share_of_decisive"] is None else f"{s['tuned_share_of_decisive']:.3f} [{s['tuned_share_ci95'][0]:.3f}, {s['tuned_share_ci95'][1]:.3f}]",
                                            "-" if s["position_consistency"] is None else f"{s['position_consistency']:.2f}", s["verdict"]]]}})
    K.write_result(out_dir, FILENAME, res, render_report(res), status=K.STATUS_OK, t0=t0)
    return res


def render_report(res: Dict[str, Any]) -> str:
    s = res.get("summary") or {}
    g = (res.get("config") or {}).get("generation") or {}
    tab = res.get("summary_table") or {"columns": [], "rows": []}
    L = ["# Alpaca: tuned vs base, judged pairwise", "",
         f"Judge `{(res.get('config') or {}).get('judge_model')}`, each prompt judged twice with the answer order swapped; only a verdict that survives the swap is a win.",
         f"Answers: preset `{g.get('preset')}`, seed {g.get('seed')}, {g.get('n')} held-out prompts, greedy decoding, at most {g.get('max_new_tokens')} new tokens."
         + (" QUICK smoke run: not a result." if g.get("quick") else ""), "",
         K.md_table(tab["columns"], tab["rows"]), "",
         f"Sign test (tuned vs base wins, ties and inconsistent pairs left out): p = {K.fmt(s.get('sign_test_p_two_sided'), 4)}. Prompts with a judge refusal: {s.get('prompts_with_refusal')}.",
         f"Judge tokens: {res.get('judge_tokens')}.", "",
         f"Rules, written in advance: TUNED BETTER if the 95% Wilson interval of the tuned share is above 0.5, BASE BETTER if below, otherwise NO CLEAR DIFFERENCE; "
         f"the verdict is quotable only if position consistency is at least {MIN_CONSISTENCY:.0%}.",
         "Caveats: one judge model, one seed, one base model size (0.5B). The base answers have no examples in the prompt, so they are the weakest fair baseline; "
         "the judge sees the instruction and the two answers, not the dataset's reference answer."]
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Alpaca tuned vs base, pairwise LLM judge (test 10)")
    sub = ap.add_subparsers(dest="stage", required=True)
    g = sub.add_parser("generate", help="GPU stage: train or reuse the Alpaca preset, write generations.jsonl")
    g.add_argument("--root", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--n", type=int, default=200)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--quick", action="store_true")
    g.add_argument("--device")
    j = sub.add_parser("judge", help="judge stage: --backend hf (default, open-weight microsoft/phi-4 on the local GPU, no key) or anthropic (needs Console API credentials)")
    j.add_argument("--generations", required=True)
    j.add_argument("--out", required=True)
    j.add_argument("--limit", type=int)
    j.add_argument("--backend", default="hf", choices=sorted(BACKENDS))
    j.add_argument("--model", help=f"judge model (default: {BACKENDS})")
    j.add_argument("--device")
    a = ap.parse_args(argv)
    if a.stage == "generate":
        print("generations written to", generate(Path(a.root), Path(a.out), n=a.n, seed=a.seed, quick=a.quick, device=a.device))
        return 0
    res = judge(Path(a.generations), Path(a.out), limit=a.limit, backend=a.backend, model=a.model, device=a.device)
    print(render_report(res) if res.get("summary") else f"NOT RUN: {res.get('reason')}")
    return 0 if res.get("status") == K.STATUS_OK else 1


if __name__ == "__main__":
    sys.exit(main())
