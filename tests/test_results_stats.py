"""The comparisons computed in the page (results-stats.js), run in Node against the documented numbers for the repository's saved answers."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from infinitune.results import build_bundle
from infinitune.results.rows import RowStore

REPO = Path(__file__).resolve().parents[1]
STATS = REPO / "infinitune" / "service" / "static" / "results-stats.js"
# docs/ImplementationPlan/09_Results_Dashboard/03_metrics_and_data_spec.md, section 6: difference from the default, interval, better, worse, Holm p
TABLE = {
    "imdb": {"learning_rate=0.0001": (-.0140, -.0247, -.0033, 19, 32, .041), "learning_rate=0.001": (.0120, .0017, .0223, 32, 17, .067),
             "lora_r=4": (-.0100, -.0198, -.0002, 18, 28, .091), "lora_r=64": (.0050, -.0046, .0146, 26, 19, .307), "max_steps=300": (-.0230, -.0345, -.0115, 14, 42, .0)},
    "e2e": {"label_masking=False": (-.0062, -.0132, .0009, 63, 73, .339), "learning_rate=0.0001": (-.0243, -.0345, -.0140, 68, 125, .0),
            "learning_rate=0.001": (-.0023, -.0088, .0043, 58, 58, .983), "lora_r=4": (-.0093, -.0164, -.0022, 51, 77, .051),
            "lora_r=64": (-.0011, -.0073, .0051, 45, 45, .983), "max_steps=1200": (-.0031, -.0089, .0028, 40, 46, .897), "max_steps=300": (-.0147, -.0238, -.0057, 60, 91, .009)},
}

def _holm_from_rows(entry, configs):
    by_key = {c["key"]: c["runs"] for c in entry["configs"]}
    seeds, scored = entry["seeds"], entry["scores"]["runs"]

    def means(run_ids, wanted):
        columns = [scored[r]["tuned"] for r in run_ids if r in scored and seeds[r] in wanted]
        return [sum(values) / len(values) for values in zip(*columns)]  # wanted: the shared seeds

    ps = []
    for config in configs:
        shared = {seeds[r] for r in by_key[config] if r in scored} & {seeds[r] for r in by_key["default"] if r in scored}
        everyone = set(seeds.values())  # no shared seed: each side uses all its runs with saved answers
        d = [a - b for a, b in zip(means(by_key[config], shared or everyone), means(by_key["default"], shared or everyone))]
        mean = sum(d) / len(d)
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1) / len(d))
        ps.append(math.erfc(abs(mean) / se / math.sqrt(2)))
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


NODE = r"""
require(process.argv[2]);
const S = globalThis.ITR.stats, input = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));
const out = { cdf: [S.normCdf(0), S.normCdf(1.959963984540054), S.normCdf(-3), S.normCdf(8)], holm: S.holm([0.04, 0.01, 0.03, 0.5]), tests: {} };
for (const [id, t] of Object.entries(input)) {
  const base = t.configs.find(c => c.key === 'default').runs, others = t.configs.filter(c => c.key !== 'default');
  const got = others.map(c => S.compare(t.scores, t.seeds, c.runs, base)), adj = S.holm(got.map(g => g.p));
  out.tests[id] = Object.fromEntries(others.map((c, i) => [c.key, [got[i].diff, got[i].lo, got[i].hi, got[i].better, got[i].worse, adj[i]]]));
}
const a = id => input.imdb.configs.find(c => c.key === id).runs;
out.fromRounded = Object.fromEntries(Object.entries(input).map(([id, t]) => {
  const rows = Object.entries(t.documented), ps = rows.map(([, v]) => 2 * (1 - S.normCdf(Math.abs(v[0]) / ((v[2] - v[1]) / (2 * 1.959963984540054)))));
  const adj = S.holm(ps);
  return [id, Object.fromEntries(rows.map(([k], i) => [k, adj[i]]))];
}));
const r = S.compare(input.imdb.scores, input.imdb.seeds, a('lora_r=64'), a('lora_r=4'));
out.rank = [r.diff, r.lo, r.hi];
out.none = S.compare(input.imdb.scores, input.imdb.seeds, ['not-a-run'], a('default'));
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_comparisons_match_the_documented_table(tmp_path):
    files: dict = {}
    bundle = build_bundle([str(REPO / "reports")], row_files=files)
    store = RowStore(bundle["tests"], files)
    data = {t["id"]: {"scores": store.scores(t["id"]), "configs": t["configs"], "seeds": {k: r["seed"] for k, r in t["runs"].items()},
                      "documented": TABLE[t["id"]]}
            for t in bundle["tests"] if t["id"] in TABLE}
    (tmp_path / "in.json").write_text(json.dumps(data), encoding="utf-8")
    (tmp_path / "run.js").write_text(NODE, encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(tmp_path / "run.js"), str(STATS), str(tmp_path / "in.json")], check=True, capture_output=True, text=True).stdout)

    assert out["cdf"] == pytest.approx([.5, .975, .0013498980316301, 1 - 6.66e-16], abs=1e-7)
    assert out["holm"] == pytest.approx([.09, .04, .09, .5])
    for test, rows in TABLE.items():
        assert set(out["tests"][test]) == set(rows)
        for config, (diff, lo, hi, better, worse, holm) in rows.items():
            got = out["tests"][test][config]
            assert got[:3] == pytest.approx([diff, lo, hi], abs=.0005), (test, config, got)
            slack = 2 if test == "e2e" else 0
            assert abs(got[3] - better) <= slack and abs(got[4] - worse) <= slack, (test, config, got)
            # The documented Holm values were worked out from the rounded differences and intervals (spec section 6), so they are
            # reproduced the same way. From the unrounded rows one of them (e2e, label_masking=False) is 0.344, not 0.339.
            from_rounded = out["fromRounded"][test][config]
            assert from_rounded < .001 if holm == 0 else from_rounded == pytest.approx(holm, abs=.005), (test, config, from_rounded)
            assert (got[5] < .05) == (holm < .05), (test, config, got)  # the page says "clear" for the same configurations
        # the page's own values, against the same calculation done here with the standard library
        assert [out["tests"][test][c][5] for c in rows] == pytest.approx(_holm_from_rows(data[test], list(rows)), abs=1e-6)
    assert out["rank"] == pytest.approx([.0150, .0038, .0262], abs=.0005)
    assert out["none"] is None


NODE_GROUPS = r"""
require(process.argv[2]);
const S = globalThis.ITR.stats, input = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8')), out = {};
for (const [id, t] of Object.entries(input)) {
  out[id] = { groups: {}, smallest: {}, length: {} };
  for (const run of Object.keys(t.scores.runs)) {
    out[id].groups[run] = Object.fromEntries(S.groups(t.scores, run, 'prompted').map(g => [g.name, g.n]));
    if (id === 'gsm8k') out[id].smallest[run] = S.smallest(t.scores, run);
    if (id === 'imdb') out[id].length[run] = S.byTag(t.scores, [run], 'length', 'tuned');
  }
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_the_pages_counts_agree_with_the_row_store(tmp_path):
    files: dict = {}
    bundle = build_bundle([str(REPO / "reports")], row_files=files)
    store = RowStore(bundle["tests"], files)
    tests = {t["id"]: t for t in bundle["tests"] if t["id"] in ("imdb", "e2e", "gsm8k", "alpaca")}
    (tmp_path / "in.json").write_text(json.dumps({k: {"scores": store.scores(k)} for k in tests}), encoding="utf-8")
    (tmp_path / "run.js").write_text(NODE_GROUPS, encoding="utf-8")
    out = json.loads(subprocess.run(["node", str(tmp_path / "run.js"), str(STATS), str(tmp_path / "in.json")], check=True, capture_output=True, text=True).stdout)

    for test in tests:
        for run, counts in out[test]["groups"].items():
            assert counts == store.groups(test, run), (test, run)
    seed = {t: {r: v["seed"] for r, v in tests[t]["runs"].items()} for t in tests}
    default = {t: next(c["runs"] for c in tests[t]["configs"] if c["key"] == "default") for t in tests}
    smallest = {seed["gsm8k"][r]: v for r, v in out["gsm8k"]["smallest"].items() if r in default["gsm8k"]}
    assert {k: round(v * 100, 1) for k, v in smallest.items()} == {43: 7.7, 44: 7.7}
    run43 = next(r for r in default["imdb"] if seed["imdb"][r] == 43)
    assert [(g["n"], round(g["mean"] * 100, 1)) for g in out["imdb"]["length"][run43]] == [(428, 90.2), (363, 93.7), (209, 91.9)]
