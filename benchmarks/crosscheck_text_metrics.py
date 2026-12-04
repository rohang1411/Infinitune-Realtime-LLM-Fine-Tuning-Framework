"""Cross-check this repository's BLEU, chrF and BERTScore against the reference packages (sacrebleu, bert-score).

Pairs are real IMDb review sentences (reference) and perturbed copies (hypotheses: random word drops, adjacent swaps, substitutions from
other reviews), at several perturbation strengths. For each level: corpus BLEU and chrF over the whole level, plus the worst absolute
difference over single-pair corpora. BERTScore (F1, no idf, no rescaling, layer fixed) is compared on a smaller set because the
reference package loads the encoder itself. Writes reports/measured/text_metric_crosscheck.json. Needs sacrebleu and bert-score.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infinitune.eval._metrics_extra import configure_bertscore, corpus_bleu, corpus_chrf, hf_token_encoder  # noqa: E402


def sentences(n: int, seed: int):
    from datasets import load_dataset
    ds = load_dataset("imdb", split="test").shuffle(seed=seed)
    out = []
    for r in ds:
        for s in re.split(r"(?<=[.!?])\s+", r["text"].replace("<br />", " ")):
            if 8 <= len(s.split()) <= 40:
                out.append(s.strip())
        if len(out) >= n * 3:
            break
    random.Random(seed).shuffle(out)
    return out[:n]


def perturb(s: str, level: float, pool, rng: random.Random) -> str:
    w = s.split()
    out = []
    for tok in w:
        r = rng.random()
        if r < level / 3:
            continue                                                  # drop
        if r < 2 * level / 3:
            out.append(rng.choice(rng.choice(pool).split()))          # substitute
        else:
            out.append(tok)
    for i in range(len(out) - 1):
        if rng.random() < level / 3:
            out[i], out[i + 1] = out[i + 1], out[i]                   # swap
    return " ".join(out) if out else "."


def main() -> int:
    import sacrebleu
    refs = sentences(400, 7)
    pool = sentences(400, 11)
    rng = random.Random(0)
    levels = {}
    for level in (0.0, 0.1, 0.3, 0.6, 0.9):
        hyps = [perturb(r, level, pool, rng) for r in refs]
        mine_b, ref_b = corpus_bleu(hyps, refs)["bleu"], sacrebleu.corpus_bleu(hyps, [refs]).score
        mine_c, ref_c = corpus_chrf(hyps, refs), sacrebleu.corpus_chrf(hyps, [refs]).score
        sb = [abs(corpus_bleu([h], [r])["bleu"] - sacrebleu.corpus_bleu([h], [[r]]).score) for h, r in zip(hyps, refs)]
        sc = [abs(corpus_chrf([h], [r]) - sacrebleu.corpus_chrf([h], [[r]]).score) for h, r in zip(hyps, refs)]
        levels[str(level)] = {"bleu_mine": mine_b, "bleu_sacrebleu": ref_b, "chrf_mine": mine_c, "chrf_sacrebleu": ref_c,
                              "bleu_max_abs_diff_single_pair": float(max(sb)), "chrf_max_abs_diff_single_pair": float(max(sc))}
        print(level, levels[str(level)], flush=True)
    # BERTScore: same encoder and layer on both sides
    model, layer = "distilbert-base-uncased", 5
    from bert_score import BERTScorer
    scorer = BERTScorer(model_type=model, num_layers=layer, idf=False, rescale_with_baseline=False, lang="en")
    enc = hf_token_encoder(model, layer=layer)
    configure_bertscore(enc)
    from infinitune.eval.metrics import compute_metric
    bs = {}
    for level in (0.1, 0.5):
        h = [perturb(r, level, pool, rng) for r in refs[:60]]
        rr = refs[:60]
        ref_f = float(scorer.score(h, rr)[2].mean())
        mine = compute_metric("bertscore", [{"label": a, "prediction": b} for a, b in zip(rr, h)]).value
        bs[str(level)] = {"mine": mine, "bert_score_package": ref_f, "abs_diff": abs(mine - ref_f)}
        print("bertscore", level, bs[str(level)], flush=True)
    configure_bertscore(None)
    out = {"status": "ok", "suite": "text_metric_crosscheck", "n_per_level": len(refs), "sacrebleu": sacrebleu.__version__,
           "bertscore_encoder": f"{model} layer {layer}", "levels": levels, "bertscore": bs}
    (ROOT / "reports/measured/text_metric_crosscheck.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
