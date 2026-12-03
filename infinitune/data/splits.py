"""Splits and contamination (WP-D.6): train / dev / test, deterministic, frozen, hashed.

* The split of a row depends only on ``(seed, content_hash)``, so re-running, re-ordering or appending rows never
  moves an existing row between splits, and identical rows can never straddle splits.
* Dev drives canaries, checkpoint selection, early stopping and the gate. Test is read through ``TestAccess`` so every
  peek is counted and shows up in provenance.
* Stratified when labels exist, temporal when a timestamp exists, random otherwise.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from infinitune.provenance import stable_hash

SPLITS = ("train", "dev", "test")


def _score(seed: int, content_hash: str) -> float:
    h = hashlib.sha256(f"{seed}|{content_hash}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


@dataclass
class SplitResult:
    assignment: List[str]                       # split name per input row, same order as the input
    sizes: Dict[str, int]
    split_sha: Dict[str, str]                   # per-split hash of its sorted content hashes
    method: str
    seed: int
    warnings: List[str] = field(default_factory=list)

    def indices(self, split: str) -> List[int]:
        return [i for i, s in enumerate(self.assignment) if s == split]

    @property
    def frozen_sha(self) -> str:
        return stable_hash({"seed": self.seed, "method": self.method, "split_sha": self.split_sha})

    def to_dict(self) -> Dict[str, Any]:
        return {"sizes": self.sizes, "split_sha": self.split_sha, "method": self.method, "seed": self.seed,
                "warnings": self.warnings, "frozen_sha": self.frozen_sha}


def _target_sizes(n: int, dev_frac: float, test_frac: float, min_eval: int, max_eval: int, warnings: List[str]) -> Tuple[int, int]:
    def one(frac: float) -> int:
        return int(min(max(round(n * frac), min_eval), max_eval))
    n_dev, n_test = (one(dev_frac) if dev_frac else 0), (one(test_frac) if test_frac else 0)
    cap = int(n * 0.4)                           # never let eval eat the training set
    if n_dev + n_test > cap:
        scale = cap / max(n_dev + n_test, 1)
        n_dev, n_test = int(n_dev * scale), int(n_test * scale)
        warnings.append(f"only {n} rows: dev/test shrunk to {n_dev}/{n_test} (confidence intervals will be wide)")
    if n < 200:
        warnings.append("fewer than 200 rows: results will have wide confidence intervals; consider k-fold evaluation")
    return n_dev, n_test


def make_splits(content_hashes: Sequence[str], *, seed: int = 42, labels: Optional[Sequence[Any]] = None,
                times: Optional[Sequence[Any]] = None, dev_frac: float = 0.05, test_frac: float = 0.05,
                min_eval: int = 200, max_eval: int = 5000, force_train: Optional[Iterable[int]] = None) -> SplitResult:
    n = len(content_hashes)
    warnings: List[str] = []
    n_dev, n_test = _target_sizes(n, dev_frac, test_frac, min_eval, max_eval, warnings)
    # one decision per distinct content hash, so duplicates always share a split
    first_idx: Dict[str, int] = {}
    for i, h in enumerate(content_hashes):
        first_idx.setdefault(h, i)
    uniq = list(first_idx)
    uniq_label = {h: (labels[first_idx[h]] if labels is not None else None) for h in uniq}
    assign_u: Dict[str, str] = {}
    pinned = {content_hashes[i] for i in (force_train or [])}

    if times is not None:
        method = "temporal"
        cand = [h for h in uniq if h not in pinned]
        try:
            order = sorted(cand, key=lambda h: (times[first_idx[h]], h))
        except TypeError:                         # mixed types (numbers and strings): compare as text
            order = sorted(cand, key=lambda h: (str(times[first_idx[h]]), h))
        total = len(order)
        eval_total = min(n_dev + n_test, int(total * 0.4))
        dev_k = round(eval_total * (n_dev / max(n_dev + n_test, 1)))
        test_k = eval_total - dev_k
        for h in order[:total - eval_total]:
            assign_u[h] = "train"
        for h in order[total - eval_total:total - test_k]:
            assign_u[h] = "dev"
        for h in order[total - test_k:]:
            assign_u[h] = "test"
    else:
        method = "stratified" if labels is not None else "random"
        groups: Dict[Any, List[str]] = defaultdict(list)
        for h in uniq:
            if h not in pinned:
                groups[uniq_label[h] if labels is not None else None].append(h)
        total = sum(len(g) for g in groups.values())
        for g in groups.values():
            g.sort(key=lambda h: _score(seed, h))
        for key, g in groups.items():
            share = len(g) / max(total, 1)
            kd, kt = int(round(n_dev * share)), int(round(n_test * share))
            if labels is not None and len(g) >= 3:
                kd, kt = max(kd, 1 if n_dev else 0), max(kt, 1 if n_test else 0)
            kd, kt = min(kd, len(g)), min(kt, max(len(g) - kd, 0))
            for h in g[:kd]:
                assign_u[h] = "dev"
            for h in g[kd:kd + kt]:
                assign_u[h] = "test"
            for h in g[kd + kt:]:
                assign_u[h] = "train"
    for h in pinned:
        assign_u[h] = "train"
    assignment = [assign_u[h] for h in content_hashes]
    sizes = {s: assignment.count(s) for s in SPLITS}
    split_sha = {s: stable_hash(sorted(h for h, a in zip(content_hashes, assignment) if a == s)) for s in SPLITS}
    if sizes["train"] == 0:
        warnings.append("training split is empty")
    if labels is not None:
        for s in ("dev", "test"):
            seen = {l for l, a in zip(labels, assignment) if a == s}
            missing = {l for l in set(labels) if l not in seen} if sizes[s] else set()
            if missing:
                warnings.append(f"{s} split is missing label(s) {sorted(map(str, missing))[:5]}")
    return SplitResult(assignment, sizes, split_sha, method, seed, warnings)


class TestAccess:
    """Counts reads of the test split so repeated peeking is visible in provenance."""
    __test__ = False                              # not a pytest class

    def __init__(self) -> None:
        self.reads: List[Dict[str, Any]] = []

    def read(self, purpose: str, run_id: Optional[str] = None) -> None:
        self.reads.append({"purpose": purpose, "run_id": run_id})

    @property
    def count(self) -> int:
        return len(self.reads)

    def to_dict(self) -> Dict[str, Any]:
        return {"test_reads": self.count, "reads": self.reads[-20:]}


# ------------------------------------------------------------------ near-duplicates and contamination

_WORD = re.compile(r"\w+", re.UNICODE)
_P = (1 << 61) - 1


def _shingles(text: str, k: int = 5) -> set:
    words = _WORD.findall(text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def minhash(text: str, num_perm: int = 64, seed: int = 1) -> Tuple[int, ...]:
    sh = _shingles(text)
    if not sh:
        return tuple()
    hs = [int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big") for s in sh]
    sig = []
    for p in range(num_perm):
        a = (hashlib.blake2b(f"a{seed}-{p}".encode(), digest_size=8).digest())
        b = (hashlib.blake2b(f"b{seed}-{p}".encode(), digest_size=8).digest())
        ai, bi = int.from_bytes(a, "big") | 1, int.from_bytes(b, "big")
        sig.append(min((ai * h + bi) % _P for h in hs))
    return tuple(sig)


def jaccard_estimate(a: Tuple[int, ...], b: Tuple[int, ...]) -> float:
    if not a or not b:
        return 0.0
    return sum(x == y for x, y in zip(a, b)) / len(a)


def near_duplicate_pairs(texts: Sequence[str], *, threshold: float = 0.8, num_perm: int = 64, bands: int = 16,
                         limit: int = 20000) -> List[Tuple[int, int, float]]:
    """MinHash + LSH banding. Returns (i, j, estimated_jaccard) for pairs at or above the threshold."""
    if len(texts) > limit:
        raise ValueError(f"near-duplicate search is capped at {limit} texts; sample first")
    sigs = [minhash(t, num_perm) for t in texts]
    rows = num_perm // bands
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
    for i, s in enumerate(sigs):
        if not s:
            continue
        for b in range(bands):
            buckets[(b, s[b * rows:(b + 1) * rows])].append(i)
    seen, out = set(), []
    for members in buckets.values():
        if len(members) < 2 or len(members) > 200:
            continue
        for x in range(len(members)):
            for y in range(x + 1, len(members)):
                pair = (members[x], members[y])
                if pair in seen:
                    continue
                seen.add(pair)
                j = jaccard_estimate(sigs[pair[0]], sigs[pair[1]])
                if j >= threshold:
                    out.append((pair[0], pair[1], j))
    return sorted(out)


def contamination_report(train_texts: Sequence[str], eval_texts: Sequence[str], *, threshold: float = 0.8) -> Dict[str, Any]:
    """Exact and near-duplicate overlap between training and evaluation text. Returns the eval indices to drop."""
    norm = lambda t: " ".join(_WORD.findall(t.lower()))
    train_set = {norm(t) for t in train_texts}
    exact = [i for i, t in enumerate(eval_texts) if norm(t) in train_set]
    exact_set = set(exact)
    near: List[int] = []
    if train_texts and eval_texts:
        try:
            pairs = near_duplicate_pairs(list(train_texts) + list(eval_texts), threshold=threshold)
            n_train = len(train_texts)
            near = sorted({j - n_train for i, j, _ in pairs if i < n_train <= j and (j - n_train) not in exact_set})
        except ValueError as exc:
            return {"status": "error", "reason": str(exc)}
    return {"status": "ok", "exact": len(exact), "near": len(near), "drop_eval_indices": sorted(exact_set | set(near)),
            "n_eval": len(eval_texts), "threshold": threshold}
