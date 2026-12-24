"""Test 3: does the framework's LoRA pipeline reproduce a published number? The LoRA paper (Hu et al., 2021, Table 3) reports for GPT-2 Medium on the E2E NLG test set,
with r=4: BLEU 70.4, NIST 8.85, METEOR 46.8, ROUGE-L 71.8, CIDEr 2.53.

This module runs the preset ``e2e-lora-paper`` (the paper's recipe as far as the framework allows) through the normal benchmark runner and compares BLEU and ROUGE-L with the
paper. Rules, written before any run (docs/ImplementationPlan/07_Credibility_Tests.md):
    REPRODUCED   multi-reference BLEU >= 68.4 (within 2.0 points of 70.4)
    CLOSE        68.4 > BLEU >= 65.4 (within 5.0 points)
    NOT REPRODUCED otherwise; the report then says by how much and lists the deviations that could explain it. Nothing is tuned to reach the number.
Differences from the paper that are NOT removed (each could move the score by about a point or more): batch 16 instead of 8; the fused ``c_attn`` projection is adapted instead of
Wq and Wv only; no label smoothing and no weight decay; 2% of the training pairs are held out by the runner as a dev set; sacreBLEU (13a tokenisation) replaces the official
multi-bleu script; ROUGE-L is the project's implementation, not pycocoevalcap's; NIST, METEOR and CIDEr are not computed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from infinitune.credibility import common as K

KIND = "e2e_repro"
FILENAME = "e2e_repro_result.json"
PRESET = "e2e-lora-paper"
PAPER = {"bleu": 70.4, "rouge_l": 71.8, "nist": 8.85, "meteor": 46.8, "cider": 2.53, "source": "Hu et al., LoRA: Low-Rank Adaptation of Large Language Models, 2021, Table 3 (GPT-2 Medium, LoRA r=4)"}
REPRODUCED_WITHIN, CLOSE_WITHIN = 2.0, 5.0
DEVIATIONS = ["batch size 16 instead of 8 (the same 5 epochs, so half the optimizer steps)",
              "the fused c_attn projection is adapted (query, key and value) instead of Wq and Wv only",
              "no label smoothing (paper: 0.1) and no weight decay (paper: 0.01)",
              "the runner holds out 2% of the training pairs as a dev set",
              "sacreBLEU (13a tokenisation) instead of the official multi-bleu script; project ROUGE-L instead of pycocoevalcap's; NIST, METEOR and CIDEr not computed",
              "our own input format ('Meaning representation: ... Description:') instead of the paper code's"]
DATA = ("Trained and scored on the original E2E challenge files (42,061 training pairs, 630 test inputs), checked by hash. The first run (2026-12-24) used the cleaned corpus (GEM/e2e_nlg) by mistake and scored BLEU "
        "40.2; that number is not comparable with the paper. The recipe and the rules below did not change between the two runs. For context, the cleaned corpus paper (Dusek et al. 2019, arXiv 1911.03905, Table 3) reports 40.7 for its TGen system there.")


def verdict(bleu: Optional[float]) -> Dict[str, Any]:
    if bleu is None:
        return {"label": "NOT RUN", "gap": None}
    gap = PAPER["bleu"] - bleu
    label = "REPRODUCED" if gap <= REPRODUCED_WITHIN else "CLOSE" if gap <= CLOSE_WITHIN else "NOT REPRODUCED"
    return {"label": label, "gap": gap, "reproduced_within": REPRODUCED_WITHIN, "close_within": CLOSE_WITHIN}


def summarise(bench: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the comparison out of a finished benchmark result (pure function of that dict)."""
    ev = bench.get("evaluation") or {}
    tuned, base = ev.get("tuned") or {}, ev.get("base") or {}
    val = lambda m, k: (m.get(k) or {}).get("value")
    out = {"status": bench.get("status"), "seed": bench.get("seed"), "n_eval_mrs": ev.get("n_eval_rows"), "decoding": ((bench.get("config") or {}).get("generation") or {}).get("tuned", {}).get("decoding"),
           "tuned": {"bleu_multi_ref": val(tuned, "bleu_multi_ref_sacrebleu"), "bleu_single_ref": val(tuned, "bleu_single_ref"), "rouge_l_best_of_refs": val(tuned, "rouge_l_best_of_refs"),
                     "rouge_l_single_ref": val(tuned, "rouge_l"), "chrf": val(tuned, "chrf"), "slot_value_present_rate": val(tuned, "slot_value_present_rate")},
           "base": {"bleu_multi_ref": val(base, "bleu_multi_ref_sacrebleu"), "rouge_l_best_of_refs": val(base, "rouge_l_best_of_refs")},
           "train": (bench.get("steps") or {}).get("train")}
    out["verdict"] = verdict(out["tuned"]["bleu_multi_ref"]) if out["status"] == "ok" else {"label": "NOT RUN", "gap": None, "reason": bench.get("reason")}
    return out


def render_report(runs: Sequence[Dict[str, Any]]) -> str:
    L = ["# Reproducing the LoRA paper's E2E result (GPT-2 Medium, r=4)", "", f"Paper figures: BLEU {PAPER['bleu']}, ROUGE-L {PAPER['rouge_l']} ({PAPER['source']}).", ""]
    if not runs or all(r["status"] != "ok" for r in runs):
        return "\n".join(L + ["NOT RUN: no finished benchmark result" + (f" ({runs[0]['verdict'].get('reason')})" if runs else "") + "."])
    f = lambda x: "-" if x is None else f"{x:.1f}"
    rows = [[r["seed"], f(r["tuned"]["bleu_multi_ref"]), f(None if r["tuned"]["rouge_l_best_of_refs"] is None else 100 * r["tuned"]["rouge_l_best_of_refs"]), f(r["tuned"]["bleu_single_ref"]), f(r["base"]["bleu_multi_ref"]), r["verdict"]["label"],
             "-" if r["verdict"]["gap"] is None else f"{r['verdict']['gap']:+.1f}"] for r in runs if r["status"] == "ok"]
    L += [K.md_table(["seed", "BLEU (multi-ref)", "ROUGE-L (best of refs, x100)", "BLEU (single ref)", "untuned base BLEU", "verdict", "paper minus ours (BLEU)"],
                     rows), "",
          f"Rules, written in advance: REPRODUCED = within {REPRODUCED_WITHIN} BLEU points of {PAPER['bleu']}; CLOSE = within {CLOSE_WITHIN}; otherwise NOT REPRODUCED, reported as such.", "",
          DATA, "", "## Differences from the paper that were not removed", ""] + [f"- {d}" for d in DEVIATIONS]
    L += ["", f"Decoding: {runs[0].get('decoding')}. Scored on {runs[0].get('n_eval_mrs')} distinct meaning representations of the test split, each against all of its references."]
    if len([r for r in runs if r["status"] == "ok"]) < 3:
        L += ["", "Fewer than three seeds finished: this is a single-seed result and the seed-to-seed spread is unknown."]
    return "\n".join(L)


def run(root: Path, out_dir: Path, *, seeds: Sequence[int] = (42,), quick: bool = False, device: Optional[str] = None, loaders: Optional[Dict[str, Any]] = None, force: bool = False,
        model_override=None, tokenizer_override=None) -> Dict[str, Any]:
    from infinitune.bench import runner as BR
    t0 = time.time()
    runs = []
    for seed in seeds:
        bench = BR.run_preset(PRESET, root=root, quick=quick, device=device, seed=seed, force=force, loaders=loaders, model_override=model_override, tokenizer_override=tokenizer_override)
        runs.append(summarise(bench))
    res = K.new_result(KIND, "e2e_lora_paper", config={"preset": PRESET, "seeds": list(seeds), "quick": quick, "paper": PAPER, "deviations": DEVIATIONS, "rules": {"reproduced_within": REPRODUCED_WITHIN,
                                                                                                                                                              "close_within": CLOSE_WITHIN}}, seed=seeds[0] if seeds else None)
    res["runs"] = runs
    ok = [r for r in runs if r["status"] == "ok"]
    res["verdict"] = ok[0]["verdict"]["label"] if len(ok) == 1 else (("REPRODUCED" if all(r["verdict"]["label"] == "REPRODUCED" for r in ok) else "MIXED") if ok else "NOT RUN")
    res["summary_table"] = {"columns": ["seed", "BLEU (multi-ref)", "paper BLEU", "verdict"], "rows": [[r["seed"], "-" if r["tuned"]["bleu_multi_ref"] is None else f"{r['tuned']['bleu_multi_ref']:.1f}", PAPER["bleu"], r["verdict"]["label"]] for r in runs]}
    K.write_result(out_dir, FILENAME, res, render_report(runs), status=K.STATUS_OK if ok else K.STATUS_ERROR, t0=t0)
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="E2E reproduction of the LoRA paper's GPT-2 Medium result")
    ap.add_argument("--root", required=True, help="benchmark root (checkpoints and bench results go under it)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    res = run(Path(a.root), Path(a.out), seeds=a.seeds, quick=a.quick, device=a.device, force=a.force)
    print(render_report(res["runs"]))
    return 0 if res["verdict"] != "NOT RUN" else 1


if __name__ == "__main__":
    sys.exit(main())
